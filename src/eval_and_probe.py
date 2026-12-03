import argparse
import gc
import json
import sys
import time
from pathlib import Path

import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_baselines import compute_slot_metrics, get_peak_rss_mb  # noqa: E402
from src.extract_targets import extract_syn_targets  # noqa: E402
from src.subspace_heads import OrthogonalSubspaceModule, OrthoprojectorSwapHook  # noqa: E402
from src.train_ablation import get_decoder_layer, get_device  # noqa: E402

MODEL_ID = "facebook/nllb-200-distilled-600M"

MINIMAL_PAIRS = [
    {
        "id": "tma_neg_swap_1",
        "en_A": "The doctors treat the patients at the hospital.",
        "en_B": "The teachers were not helping the students at the school.",
        "target_feature": "Injects [NEG:pa] [TMA:te] [TMA:ap] while keeping doctor/patient/hospital lexicon",
    },
    {
        "id": "tma_neg_swap_2",
        "en_A": "The driver repairs the car on the road.",
        "en_B": "The workers will not build the bridge in the city.",
        "target_feature": "Injects [NEG:pa] [TMA:pral] while keeping driver/repair/car lexicon",
    },
    {
        "id": "plural_det_swap_1",
        "en_A": "A nurse brought a medicine to the clinic.",
        "en_B": "The soldiers carried the supplies to the villages.",
        "target_feature": "Swaps prenominal [DET:yon] -> post-nominal plural [DET:yo]",
    },
    {
        "id": "past_tma_swap_1",
        "en_A": "The government announces a new law today.",
        "en_B": "The committee had signed the agreement yesterday.",
        "target_feature": "Injects anterior marker [TMA:te] into present-tense clause",
    },
    {
        "id": "neg_past_swap_2",
        "en_A": "The plane landed safely at the airport.",
        "en_B": "The boat did not arrive early at the port.",
        "target_feature": "Injects [NEG:pa] [TMA:te] (pat) onto plane/airport content stems",
    },
    {
        "id": "prog_aspect_swap_1",
        "en_A": "The farmers plant corn in the field.",
        "en_B": "The children are reading books in the library.",
        "target_feature": "Injects progressive [TMA:ap] onto farmer/corn/field content stems",
    },
]


def generate_on_device(
    model,
    tokenizer,
    texts: list[str],
    src_lang: str,
    tgt_lang: str,
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 128,
) -> tuple[list[str], int, float]:
    tokenizer.src_lang = src_lang
    forced_bos_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    outputs = []
    total_tokens = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        total_batches = (len(texts) + batch_size - 1) // batch_size
        for b_idx, start in enumerate(range(0, len(texts), batch_size), start=1):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)
            gen_ids = model.generate(
                **enc,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False, use_cache=(device.type == "cpu"),
            )
            total_tokens += int((gen_ids != tokenizer.pad_token_id).sum().item())
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            outputs.extend([s.strip() for s in decoded])
            if len(texts) >= 256 and (b_idx % 25 == 0 or b_idx == total_batches):
                el = time.perf_counter() - t0
                eta = (el / b_idx) * (total_batches - b_idx)
                print(f"    [{tgt_lang}] batch {b_idx}/{total_batches} ({el:.0f}s elapsed, ETA {eta:.0f}s)", flush=True)

    return outputs, total_tokens, time.perf_counter() - t0


def load_merged_model(variant: str, ckpt_root: Path):
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, attn_implementation="eager")
    if variant in {"1_zero_shot", "2_french_pivot"}:
        base.eval()
        return base
    adapter_path = ckpt_root / variant / "lora_adapter"
    peft_model = PeftModel.from_pretrained(base, adapter_path)
    merged = peft_model.merge_and_unload()
    merged.eval()
    return merged


def run_qr_minimal_pair_probing(
    model,
    tokenizer,
    head_ckpt_path: Path,
    device: torch.device,
    layer_idx: int = 5,
) -> dict:
    subspace_head = OrthogonalSubspaceModule(d_model=1024, rank=128)
    state = torch.load(head_ckpt_path, map_location="cpu", weights_only=True)
    subspace_head.load_state_dict(state)

    U_syn = subspace_head.compute_syntactic_basis().to(device)
    target_layer = get_decoder_layer(model, layer_idx)

    with torch.no_grad():
        A_l = torch.nn.functional.normalize(subspace_head.A_lex, dim=1)
        A_s = torch.nn.functional.normalize(subspace_head.A_syn, dim=1)
        B_l = torch.nn.functional.normalize(subspace_head.B_lex, dim=0)
        B_s = torch.nn.functional.normalize(subspace_head.B_syn, dim=0)
        orth_frob_A = float(torch.sum((A_l @ A_s.T) ** 2).item())
        orth_frob_B = float(torch.sum((B_l.T @ B_s) ** 2).item())

    results = []
    swaps_transferred = 0

    for pair in MINIMAL_PAIRS:
        ht_A, _, _ = generate_on_device(
            model, tokenizer, [pair["en_A"]], "eng_Latn", "hat_Latn", device, batch_size=1
        )
        ht_B, _, _ = generate_on_device(
            model, tokenizer, [pair["en_B"]], "eng_Latn", "hat_Latn", device, batch_size=1
        )
        ht_A_str, ht_B_str = ht_A[0], ht_B[0]

        donor_cache = {}

        def capture_donor(mod, inp, out):
            donor_cache["H"] = (out[0] if isinstance(out, tuple) else out).detach()

        h_cap = target_layer.register_forward_hook(capture_donor)
        tokenizer.src_lang = "eng_Latn"
        enc_B = tokenizer([pair["en_B"]], return_tensors="pt").to(device)
        tokenizer.tgt_lang = "hat_Latn"
        tgt_B = tokenizer(text_target=[ht_B_str], return_tensors="pt").input_ids.to(device)
        dec_in_B = tgt_B.new_zeros(tgt_B.shape)
        dec_in_B[:, 1:] = tgt_B[:, :-1].clone()
        dec_in_B[:, 0] = model.config.decoder_start_token_id
        dec_in_B.masked_fill_(dec_in_B == -100, model.config.pad_token_id)

        with torch.no_grad():
            model(**enc_B, decoder_input_ids=dec_in_B)
        h_cap.remove()
        donor_H = donor_cache["H"].squeeze(0)

        expected_len_A = len(tokenizer(text_target=[ht_A_str]).input_ids)
        swap_hook = OrthoprojectorSwapHook(
            U_syn=U_syn, donor_H=donor_H, expected_len_A=expected_len_A, alpha=1.0
        )
        h_swap = target_layer.register_forward_hook(swap_hook)
        ht_swapped, _, _ = generate_on_device(
            model, tokenizer, [pair["en_A"]], "eng_Latn", "hat_Latn", device, batch_size=1
        )
        h_swap.remove()
        ht_swap_str = ht_swapped[0]

        tags_A = set(extract_syn_targets(ht_A_str)["syn_tags"])
        tags_B = set(extract_syn_targets(ht_B_str)["syn_tags"])
        tags_swap = set(extract_syn_targets(ht_swap_str)["syn_tags"])

        b_only_tags = tags_B - tags_A
        transferred = bool(b_only_tags & tags_swap)
        if transferred:
            swaps_transferred += 1

        results.append(
            {
                "id": pair["id"],
                "target_feature": pair["target_feature"],
                "en_A": pair["en_A"],
                "en_B": pair["en_B"],
                "ht_A_orig": ht_A_str,
                "ht_B_donor": ht_B_str,
                "ht_A_swapped": ht_swap_str,
                "tags_A": sorted(tags_A),
                "tags_B": sorted(tags_B),
                "tags_swapped": sorted(tags_swap),
                "transferred_donor_syntax": transferred,
            }
        )

    return {
        "bilateral_orthogonality_frob_A": round(orth_frob_A, 6),
        "bilateral_orthogonality_frob_B": round(orth_frob_B, 6),
        "swap_transfer_rate": f"{swaps_transferred}/{len(MINIMAL_PAIRS)}",
        "pairs": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/flores200_devtest.jsonl"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-bench-n", type=int, default=64)
    parser.add_argument("--layer-idx", type=int, default=5)
    parser.add_argument("--device", type=str, default="cpu", choices=["dml", "cpu"])
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    device = get_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    rows = [json.loads(line) for line in args.data.open(encoding="utf-8")]
    ens = [r["en"] for r in rows]
    refs = [r["ht"] for r in rows]

    variants = [
        "1_zero_shot",
        "2_french_pivot",
        "variant3_lora",
        "variant4_unified",
        "variant5_orthogonal",
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = args.out_dir / "partial_eval_state.json"
    if partial_path.exists():
        pstate = json.loads(partial_path.read_text(encoding="utf-8"))
        table_rows = pstate.get("table_rows", [])
        all_hyps: dict[str, list[str]] = pstate.get("all_hyps", {})
        qr_report = pstate.get("qr_report", None)
    else:
        table_rows = []
        all_hyps = {}
        qr_report = None

    done_variants = {r["variant"] for r in table_rows}

    for v in variants:
        if v in done_variants and v in all_hyps and (v != "variant5_orthogonal" or qr_report is not None):
            print(f"\n[SKIP] {v} already evaluated in {partial_path}", flush=True)
            continue

        print(f"\n=== Evaluating {v} on {device} ===", flush=True)
        model = load_merged_model(v, args.ckpt_dir).to(device)

        if v == "2_french_pivot":
            fr_hyps, tok1, sec1 = generate_on_device(
                model, tokenizer, ens, "eng_Latn", "fra_Latn", device, args.batch_size
            )
            hyps, tok2, sec2 = generate_on_device(
                model, tokenizer, fr_hyps, "fra_Latn", "hat_Latn", device, args.batch_size
            )
            tot_tok, tot_sec = tok1 + tok2, sec1 + sec2
        else:
            hyps, tot_tok, tot_sec = generate_on_device(
                model, tokenizer, ens, "eng_Latn", "hat_Latn", device, args.batch_size
            )

        del model
        gc.collect()

        all_hyps[v] = hyps
        bleu = round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2)
        chrf = round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2)
        slots = compute_slot_metrics(hyps, refs)

        model_cpu = load_merged_model(v, args.ckpt_dir)
        bench_texts = ens[: args.cpu_bench_n]
        if v == "2_french_pivot":
            fr_b, t1, s1 = generate_on_device(
                model_cpu, tokenizer, bench_texts, "eng_Latn", "fra_Latn", torch.device("cpu"), batch_size=8
            )
            _, t2, s2 = generate_on_device(
                model_cpu, tokenizer, fr_b, "fra_Latn", "hat_Latn", torch.device("cpu"), batch_size=8
            )
            cpu_toks, cpu_sec = t1 + t2, s1 + s2
        else:
            _, cpu_toks, cpu_sec = generate_on_device(
                model_cpu, tokenizer, bench_texts, "eng_Latn", "hat_Latn", torch.device("cpu"), batch_size=8
            )

        del model_cpu
        gc.collect()

        table_rows = [r for r in table_rows if r["variant"] != v]
        table_rows.append(
            {
                "variant": v,
                "bleu": bleu,
                "chrf++": chrf,
                "slot_f1_overall": slots["overall"]["f1"],
                "slot_f1_tma": slots["tma"]["f1"],
                "slot_f1_neg": slots["neg"]["f1"],
                "slot_f1_post_det": slots["post_det"]["f1"],
                "slot_f1_prenom_det": slots["prenom_det"]["f1"],
                "cpu_tokens_per_sec": round(cpu_toks / max(cpu_sec, 1e-6), 2),
                "cpu_sec_per_sent": round(cpu_sec / args.cpu_bench_n, 4),
                "peak_rss_mb": round(get_peak_rss_mb(), 1),
            }
        )
        print(table_rows[-1], flush=True)
        partial_path.write_text(
            json.dumps({"table_rows": table_rows, "all_hyps": all_hyps, "qr_report": qr_report}, ensure_ascii=False),
            encoding="utf-8",
        )

        if v == "variant5_orthogonal":
            model_probe = load_merged_model(v, args.ckpt_dir).to(device)
            qr_report = run_qr_minimal_pair_probing(
                model_probe,
                tokenizer,
                args.ckpt_dir / v / "subspace_head.pt",
                device=device,
                layer_idx=args.layer_idx,
            )
            del model_probe
            gc.collect()
            partial_path.write_text(
                json.dumps({"table_rows": table_rows, "all_hyps": all_hyps, "qr_report": qr_report}, ensure_ascii=False),
                encoding="utf-8",
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "final_ablation_table.json").write_text(
        json.dumps(table_rows, indent=2), encoding="utf-8"
    )
    if qr_report is not None:
        (args.out_dir / "qr_minimal_pairs.json").write_text(
            json.dumps(qr_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    audit_path = args.out_dir / "manual_audit_50.jsonl"
    with audit_path.open("w", encoding="utf-8") as f:
        for i in range(min(50, len(rows))):
            rec = {"id": i, "en": ens[i], "fr_ref": rows[i]["fr"], "ht_ref": refs[i]}
            for v in variants:
                rec[v] = all_hyps[v][i]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\nSaved final ablation table, QR minimal-pair report, and 50-sentence audit sample ->", args.out_dir)


if __name__ == "__main__":
    main()