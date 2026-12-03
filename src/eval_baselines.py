import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import psutil
import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Ensure project root is on sys.path when invoked as `python src/eval_baselines.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract_targets import extract_syn_targets  # noqa: E402

MODEL_ID = "facebook/nllb-200-distilled-600M"
TMA_TAGS = {"[TMA:te]", "[TMA:ap]", "[TMA:pral]"}
NEG_TAGS = {"[NEG:pa]"}
POST_DET_TAGS = {"[DET:yo]", "[DET:la]", "[DET:a]", "[DET:an]", "[DET:nan]", "[DET:lan]"}
PRENOM_DET_TAGS = {"[DET:yon]"}
ALL_SLOT_TAGS = TMA_TAGS | NEG_TAGS | POST_DET_TAGS | PRENOM_DET_TAGS


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def get_peak_rss_mb() -> float:
    try:
        import resource

        # Linux / WSL2 ru_maxrss is reported in KiB
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except ImportError:
        return get_rss_mb()


def translate_batch(
    model,
    tokenizer,
    texts: list[str],
    src_lang: str,
    tgt_lang: str,
    batch_size: int = 16,
    max_new_tokens: int = 128,
    num_beams: int = 1,
) -> tuple[list[str], int, float]:
    tokenizer.src_lang = src_lang
    forced_bos_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    outputs = []
    total_gen_tokens = 0

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            gen_ids = model.generate(
                **enc,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
            )
            pad_id = tokenizer.pad_token_id
            total_gen_tokens += int((gen_ids != pad_id).sum().item())
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            outputs.extend([s.strip() for s in decoded])
    elapsed = time.perf_counter() - t0
    return outputs, total_gen_tokens, elapsed


def compute_slot_metrics(hyps: list[str], refs: list[str]) -> dict:
    groups = {
        "tma": TMA_TAGS,
        "neg": NEG_TAGS,
        "post_det": POST_DET_TAGS,
        "prenom_det": PRENOM_DET_TAGS,
        "overall": ALL_SLOT_TAGS,
    }
    counts = {k: {"tp": 0, "fp": 0, "fn": 0} for k in groups}

    for hyp, ref in zip(hyps, refs):
        h_tags = Counter(extract_syn_targets(hyp)["syn_tags"])
        r_tags = Counter(extract_syn_targets(ref)["syn_tags"])
        for name, tag_set in groups.items():
            h_sub = Counter({t: c for t, c in h_tags.items() if t in tag_set})
            r_sub = Counter({t: c for t, c in r_tags.items() if t in tag_set})
            tp = sum((h_sub & r_sub).values())
            fp = sum(h_sub.values()) - tp
            fn = sum(r_sub.values()) - tp
            counts[name]["tp"] += tp
            counts[name]["fp"] += fp
            counts[name]["fn"] += fn

    metrics = {}
    for name, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        metrics[name] = {
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1 * 100, 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return metrics


def score_variant(
    name: str,
    hyps: list[str],
    refs: list[str],
    elapsed_sec: float,
    total_gen_tokens: int,
    peak_rss_mb: float,
) -> dict:
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    slots = compute_slot_metrics(hyps, refs)
    return {
        "variant": name,
        "num_sentences": len(refs),
        "bleu": round(bleu, 2),
        "chrf++": round(chrf, 2),
        "comet": None,
        "slot_f1": slots,
        "systems": {
            "wall_clock_sec": round(elapsed_sec, 2),
            "total_generated_tokens": total_gen_tokens,
            "tokens_per_sec": round(total_gen_tokens / max(elapsed_sec, 1e-6), 2),
            "sec_per_sentence": round(elapsed_sec / max(len(refs), 1), 4),
            "peak_rss_mb": round(peak_rss_mb, 1),
        },
    }


def evaluate_dataset(
    dataset_name: str,
    data_path: Path,
    model,
    tokenizer,
    args,
) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in data_path.open(encoding="utf-8")]
    if args.limit > 0:
        rows = rows[: args.limit]

    ens = [r["en"] for r in rows]
    refs = [r["ht"] for r in rows]
    print(f"\n[{dataset_name}] Loaded {len(rows)} evaluation records from {data_path}")

    # Variant 1: Direct Zero-Shot (eng_Latn -> hat_Latn)
    print(f"[{dataset_name}] Running Variant 1: Direct Zero-Shot (eng_Latn -> hat_Latn)...")
    zs_hyps, zs_toks, zs_sec = translate_batch(
        model,
        tokenizer,
        ens,
        "eng_Latn",
        "hat_Latn",
        batch_size=args.batch_size,
        num_beams=args.num_beams,
    )
    zs_peak_rss = get_peak_rss_mb()
    v1_res = score_variant(
        "1_zero_shot_en_ht", zs_hyps, refs, zs_sec, zs_toks, zs_peak_rss
    )

    # Variant 2: Two-Step French Pivot (eng_Latn -> fra_Latn -> hat_Latn)
    # Note: Does not require gold X_fr; works on both tri-parallel and (en, ht) crisis test sets.
    print(f"[{dataset_name}] Running Variant 2: French Pivot (eng_Latn -> fra_Latn -> hat_Latn)...")
    fr_hyps, fr_toks, fr_sec = translate_batch(
        model,
        tokenizer,
        ens,
        "eng_Latn",
        "fra_Latn",
        batch_size=args.batch_size,
        num_beams=args.num_beams,
    )
    piv_hyps, ht_toks, ht_sec = translate_batch(
        model,
        tokenizer,
        fr_hyps,
        "fra_Latn",
        "hat_Latn",
        batch_size=args.batch_size,
        num_beams=args.num_beams,
    )
    piv_peak_rss = get_peak_rss_mb()
    v2_res = score_variant(
        "2_french_pivot_en_fr_ht",
        piv_hyps,
        refs,
        fr_sec + ht_sec,
        fr_toks + ht_toks,
        piv_peak_rss,
    )
    v2_res["systems"]["step1_en_fr_sec"] = round(fr_sec, 2)
    v2_res["systems"]["step2_fr_ht_sec"] = round(ht_sec, 2)

    pred_rows = []
    for en, ref, zs, fr_p, piv in zip(ens, refs, zs_hyps, fr_hyps, piv_hyps):
        ref_syn = extract_syn_targets(ref)
        zs_syn = extract_syn_targets(zs)
        piv_syn = extract_syn_targets(piv)
        pred_rows.append(
            {
                "dataset": dataset_name,
                "en": en,
                "ht_ref": ref,
                "ht_zero_shot": zs,
                "fr_pivot_mid": fr_p,
                "ht_french_pivot": piv,
                "z_syn_ref": ref_syn["z_syn"],
                "syn_tags_ref": ref_syn["syn_tags"],
                "z_syn_zero_shot": zs_syn["z_syn"],
                "syn_tags_zero_shot": zs_syn["syn_tags"],
                "z_syn_french_pivot": piv_syn["z_syn"],
                "syn_tags_french_pivot": piv_syn["syn_tags"],
            }
        )

    return {
        "dataset": dataset_name,
        "results": [v1_res, v2_res],
        "_cache": (ens, refs, zs_hyps, piv_hyps),
    }, pred_rows


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Zero-Shot and French-Pivot NLLB-200 baselines on held-out sets."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/flores200_devtest.jsonl"),
        help="Primary held-out tri-parallel evaluation JSONL.",
    )
    parser.add_argument(
        "--crisis-data",
        type=Path,
        default=None,
        help="Optional held-out bilingual (en, ht) CMU Crisis Corpus JSONL.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate first N examples per dataset for quick verification.",
    )
    parser.add_argument(
        "--skip-comet",
        action="store_true",
        help="Skip COMET scoring for fast smoke tests.",
    )
    args = parser.parse_args()

    eval_targets = [("flores200_devtest", args.data)]
    if args.crisis_data is not None and args.crisis_data.exists():
        eval_targets.append(("cmu_crisis_test", args.crisis_data))

    print(f"Loading {MODEL_ID} on CPU (initial RSS: {get_rss_mb():.1f} MB)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model.eval()
    print(f"Model loaded (RSS: {get_rss_mb():.1f} MB)")

    bundles = []
    all_preds = []
    for ds_name, ds_path in eval_targets:
        bundle, pred_rows = evaluate_dataset(ds_name, ds_path, model, tokenizer, args)
        bundles.append(bundle)
        all_preds.extend(pred_rows)

    # Free NLLB-200 before loading COMET so peak RAM stays well below 16 GB
    del model, tokenizer
    gc.collect()

    if not args.skip_comet:
        print("\nLoading Unbabel/wmt22-comet-da on CPU...")
        from comet import download_model, load_from_checkpoint

        comet_ckpt = download_model("Unbabel/wmt22-comet-da")
        comet_model = load_from_checkpoint(comet_ckpt)
        for bundle in bundles:
            ens, refs, zs_hyps, piv_hyps = bundle["_cache"]
            for res, hyps in [(bundle["results"][0], zs_hyps), (bundle["results"][1], piv_hyps)]:
                comet_inputs = [
                    {"src": s, "mt": m, "ref": r} for s, m, r in zip(ens, hyps, refs)
                ]
                pred = comet_model.predict(
                    comet_inputs, batch_size=32, gpus=0, progress_bar=True
                )
                res["comet"] = round(float(pred.system_score) * 100, 2)
        del comet_model
        gc.collect()

    for bundle in bundles:
        bundle.pop("_cache", None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "baselines_summary.json"
    preds_path = args.out_dir / "baselines_predictions.jsonl"

    summary = {
        "model_id": MODEL_ID,
        "num_beams": args.num_beams,
        "evaluations": bundles,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with preds_path.open("w", encoding="utf-8") as f:
        for row in all_preds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n=== Baseline Evaluation Summary ===")
    for bundle in bundles:
        print(f"\nDataset: {bundle['dataset']}")
        for r in bundle["results"]:
            s = r["slot_f1"]
            sys_m = r["systems"]
            print(
                f"  {r['variant']} | BLEU: {r['bleu']:.2f} | chrF++: {r['chrf++']:.2f} | "
                f"COMET: {r['comet']} | Slot F1 (All/TMA/NEG/PostDET/PrenomDET): "
                f"{s['overall']['f1']:.2f} / {s['tma']['f1']:.2f} / {s['neg']['f1']:.2f} / "
                f"{s['post_det']['f1']:.2f} / {s['prenom_det']['f1']:.2f} | "
                f"Time: {sys_m['wall_clock_sec']:.1f}s ({sys_m['tokens_per_sec']:.1f} tok/s) | "
                f"Peak RSS: {sys_m['peak_rss_mb']:.1f} MB"
            )
    print(f"\nSaved metrics -> {summary_path}")
    print(f"Saved predictions -> {preds_path}")


if __name__ == "__main__":
    main()