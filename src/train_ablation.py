import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract_targets import (  # noqa: E402
    CLOSED_CLASS_SURFACE_FORMS,
    CONTENT_CLASS_ID,
    SYN_TAG_VOCAB,
    align_subword_syn_targets,
)
from src.subspace_heads import OrthogonalSubspaceModule  # noqa: E402

MODEL_ID = "facebook/nllb-200-distilled-600M"


def get_device(device_arg: str = "cpu") -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "dml":
        import torch_directml
        return torch_directml.device(0)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def get_decoder_layer(model: nn.Module, layer_idx: int) -> nn.Module:
    m = model
    while not hasattr(m, "decoder") and not (hasattr(m, "model") and hasattr(m.model, "decoder")):
        if hasattr(m, "base_model"):
            m = m.base_model
        else:
            raise AttributeError(f"Cannot locate decoder.layers on {type(model).__name__}")
    if hasattr(m, "model") and hasattr(m.model, "decoder"):
        return m.model.decoder.layers[layer_idx]
    return m.decoder.layers[layer_idx]


def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class UnifiedSubspaceModule(nn.Module):
    def __init__(
        self,
        d_model: int = 1024,
        rank: int = 256,
        num_syn_classes: int = len(SYN_TAG_VOCAB),
        temperature: float = 0.07,
        content_weight: float = 0.2,
    ):
        super().__init__()
        self.num_syn_classes = num_syn_classes
        self.temperature = temperature
        self.A_uni = nn.Parameter(torch.empty(rank, d_model))
        self.B_uni = nn.Parameter(torch.empty(d_model, rank))
        nn.init.orthogonal_(self.A_uni)
        nn.init.normal_(self.B_uni, std=0.02)

        self.W_syn = nn.Parameter(torch.randn(num_syn_classes, d_model) * 0.02)
        class_weights = torch.ones(num_syn_classes, dtype=torch.float32)
        class_weights[CONTENT_CLASS_ID] = content_weight
        self.register_buffer("syn_class_weights", class_weights)

    def project(self, H: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(H, self.A_uni), self.B_uni)

    def symmetric_infonce_loss(
        self, z_bar: torch.Tensor, e_target: torch.Tensor
    ) -> torch.Tensor:
        z_norm = F.normalize(z_bar, p=2, dim=-1)
        e_norm = F.normalize(e_target, p=2, dim=-1)
        logits_lex = (z_norm @ e_norm.transpose(0, 1)) / self.temperature
        lbls = torch.arange(z_norm.size(0), device=z_norm.device)
        return 0.5 * (
            F.cross_entropy(logits_lex, lbls)
            + F.cross_entropy(logits_lex.transpose(0, 1), lbls)
        )

    def forward(
        self,
        H: torch.Tensor,
        attention_mask: torch.Tensor,
        e_lex: torch.Tensor,
        syn_labels: torch.Tensor,
        has_fr: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_uni = self.project(H)

        mask_f = attention_mask.unsqueeze(-1).to(z_uni.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        z_bar = (z_uni * mask_f).sum(dim=1) / denom

        if has_fr is not None:
            valid_fr = has_fr > 0
            if int(valid_fr.sum().item()) >= 2:
                loss_lex = self.symmetric_infonce_loss(z_bar[valid_fr], e_lex[valid_fr])
            else:
                loss_lex = z_bar.sum() * 0.0
        else:
            loss_lex = self.symmetric_infonce_loss(z_bar, e_lex)

        zs_norm = F.normalize(z_uni, p=2, dim=-1)
        w_norm = F.normalize(self.W_syn, p=2, dim=-1)
        logits_syn = torch.matmul(zs_norm, w_norm.transpose(0, 1)) / self.temperature
        loss_syn = F.cross_entropy(
            logits_syn.reshape(-1, self.num_syn_classes),
            syn_labels.reshape(-1),
            weight=self.syn_class_weights,
            ignore_index=-100,
        )

        return {
            "loss_lex": loss_lex,
            "loss_syn": loss_syn,
            "loss_orth": torch.tensor(0.0, device=H.device),
        }


def build_or_load_cache(
    train_jsonl: Path,
    cache_path: Path,
    tokenizer,
    device: torch.device,
    max_len: int = 160,
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    if cache_path.exists():
        print(f"Loading precomputed training tensors from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    print(f"Precomputing aligned targets & frozen fra_Latn embeddings -> {cache_path}...", flush=True)
    rows = [json.loads(line) for line in train_jsonl.open(encoding="utf-8")]
    N = len(rows)

    tokenizer.src_lang = "eng_Latn"
    src_enc = tokenizer(
        [r["en"] for r in rows],
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )

    pad_id = tokenizer.pad_token_id
    labels = torch.full((N, max_len), -100, dtype=torch.long)
    syn_labels = torch.full((N, max_len), -100, dtype=torch.long)

    for i, r in enumerate(rows):
        tok_ids, slot_ids = align_subword_syn_targets(
            r["ht"], tokenizer, max_length=max_len, ignore_index=-100
        )
        L = len(tok_ids)
        labels[i, :L] = torch.tensor(tok_ids, dtype=torch.long)
        syn_labels[i, :L] = torch.tensor(slot_ids, dtype=torch.long)

    has_fr_list = [
        1 if int(r.get("has_fr", 1 if r.get("fr", "").strip() else 0)) == 1 and bool(r.get("fr", "").strip() or r.get("z_lex", "").strip())
        else 0
        for r in rows
    ]
    has_fr_tensor = torch.tensor(has_fr_list, dtype=torch.long)
    fr_indices = [idx for idx, flag in enumerate(has_fr_list) if flag == 1]

    e_lex = torch.zeros((N, 1024), dtype=torch.float32)
    if fr_indices:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, attn_implementation="eager")
        encoder = base_model.get_encoder().to(device)
        encoder.eval()
        del base_model
        gc.collect()
        tokenizer.src_lang = "fra_Latn"

        z_lex_texts = [
            rows[idx]["z_lex"] if rows[idx].get("z_lex", "").strip() else extract_z_lex(rows[idx]["fr"])
            for idx in fr_indices
        ]
        with torch.no_grad():
            for start in range(0, len(fr_indices), batch_size):
                batch_idxs = fr_indices[start : start + batch_size]
                batch_z = z_lex_texts[start : start + batch_size]
                fr_enc = tokenizer(
                    batch_z,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                ).to(device)
                enc_out = encoder(
                    input_ids=fr_enc["input_ids"],
                    attention_mask=fr_enc["attention_mask"],
                ).last_hidden_state
                mask_f = fr_enc["attention_mask"].unsqueeze(-1).float()
                pooled = (enc_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                e_lex[batch_idxs] = pooled.cpu()

        del encoder
        gc.collect()

    clean_labels = labels.clone()
    clean_labels[clean_labels == -100] = pad_id
    decoder_input_ids = torch.full_like(clean_labels, pad_id)
    decoder_input_ids[:, 1:] = clean_labels[:, :-1]
    decoder_input_ids[:, 0] = 2

    payload = {
        "input_ids": src_enc["input_ids"],
        "attention_mask": src_enc["attention_mask"],
        "decoder_input_ids": decoder_input_ids,
        "labels": labels,
        "syn_labels": syn_labels,
        "e_lex": e_lex,
        "has_fr": has_fr_tensor,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"Cached {N} training examples ({e_lex.shape}) -> {cache_path}", flush=True)
    return payload


def apply_prefix_dropout_fast(
    decoder_input_ids: torch.Tensor,
    closed_id_mask_lookup: torch.Tensor,
    unk_id: int,
    drop_prob: float,
) -> torch.Tensor:
    if drop_prob <= 0.0:
        return decoder_input_ids
    masked = decoder_input_ids.clone()
    is_closed = closed_id_mask_lookup[masked]
    is_closed[:, :2] = False
    rand_mask = (torch.rand_like(masked, dtype=torch.float32) < drop_prob) & is_closed
    masked[rand_mask] = unk_id
    return masked


def save_rolling_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    subspace_head: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    history: list[dict],
    elapsed_sec: float,
    accum: dict | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir / "lora_adapter")
    if subspace_head is not None:
        atomic_torch_save(subspace_head.state_dict(), ckpt_dir / "subspace_head.pt")
    state = {
        "epoch": epoch,
        "step": step,
        "optimizer": optimizer.state_dict(),
        "history": history,
        "elapsed_sec": elapsed_sec,
        "accum": accum,
    }
    atomic_torch_save(state, ckpt_dir / "resume_state.pt")


def train_variant(
    variant: str,
    data: dict[str, torch.Tensor],
    tokenizer,
    device: torch.device,
    out_dir: Path,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 2e-4,
    drop_prob: float = 0.4,
    drop_prob_end: float = 0.15,
    layer_idx: int = 5,
    lambda_lex: float = 0.5,
    lambda_syn: float = 0.25,
    lambda_orth: float = 1.0,
    save_every: int = 40,
    log_every: int = 20,
    seed: int = 42,
) -> dict:
    ckpt_dir = out_dir / variant
    meta_path = ckpt_dir / "train_meta.json"
    if meta_path.exists():
        print(f"\n[SKIP] {variant} already complete -> {meta_path}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    set_seed(seed)
    print(f"\n==================== Training {variant} ====================", flush=True)

    resume_path = ckpt_dir / "resume_state.pt"
    adapter_dir = ckpt_dir / "lora_adapter"
    head_path = ckpt_dir / "subspace_head.pt"
    is_resuming = resume_path.exists() and adapter_dir.exists()

    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, attn_implementation="eager")
    base_model.config.use_cache = False
    if is_resuming:
        model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=True).to(device)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        model = get_peft_model(base_model, lora_cfg).to(device)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    subspace_head: nn.Module | None = None
    if variant == "variant4_unified":
        subspace_head = UnifiedSubspaceModule(d_model=1024, rank=256).to(device)
    elif variant == "variant5_orthogonal":
        subspace_head = OrthogonalSubspaceModule(d_model=1024, rank=128).to(device)

    if is_resuming and subspace_head is not None and head_path.exists():
        subspace_head.load_state_dict(torch.load(head_path, map_location=device, weights_only=True))

    params = [p for p in model.parameters() if p.requires_grad]
    if subspace_head is not None:
        params += list(subspace_head.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    start_epoch = 1
    start_step = 0
    history: list[dict] = []
    prior_elapsed = 0.0
    resumed_accum: dict | None = None

    if is_resuming:
        rstate = torch.load(resume_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(rstate["optimizer"])
        start_epoch = int(rstate["epoch"])
        start_step = int(rstate["step"])
        history = list(rstate["history"])
        prior_elapsed = float(rstate["elapsed_sec"])
        resumed_accum = rstate.get("accum")
        print(
            f"[RESUME] {variant} from Epoch {start_epoch}, Step {start_step} "
            f"(prior elapsed: {prior_elapsed / 60:.1f} min)",
            flush=True,
        )

    vocab_lookup = torch.zeros(len(tokenizer), dtype=torch.bool)
    special_ids = set(tokenizer.all_special_ids)
    for tok_id in range(len(tokenizer)):
        if tok_id in special_ids:
            continue
        piece = tokenizer.convert_ids_to_tokens(tok_id).replace("?", "").strip().lower()
        if piece in CLOSED_CLASS_SURFACE_FORMS:
            vocab_lookup[tok_id] = True

    has_fr_col = data.get("has_fr", torch.ones(data["input_ids"].size(0), dtype=torch.long))
    dataset = TensorDataset(
        data["input_ids"],
        data["attention_mask"],
        data["decoder_input_ids"],
        data["labels"],
        data["syn_labels"],
        data["e_lex"],
        has_fr_col,
    )

    captured: dict[str, torch.Tensor] = {}

    def hook_fn(module, inputs, output):
        captured["H"] = output[0] if isinstance(output, tuple) else output

    hook_handle = None
    if subspace_head is not None:
        target_layer = get_decoder_layer(model, layer_idx)
        hook_handle = target_layer.register_forward_hook(hook_fn)

    t0 = time.perf_counter()
    model.train()
    if subspace_head is not None:
        subspace_head.train()

    for epoch in range(start_epoch, epochs + 1):
        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)
        total_steps = len(loader)

        if epoch == start_epoch and resumed_accum is not None:
            ep_ce = float(resumed_accum["ep_ce"])
            ep_lex = float(resumed_accum["ep_lex"])
            ep_syn = float(resumed_accum["ep_syn"])
            ep_orth = float(resumed_accum["ep_orth"])
            steps = int(resumed_accum["steps"])
            resumed_accum = None
        else:
            ep_ce, ep_lex, ep_syn, ep_orth, steps = 0.0, 0.0, 0.0, 0.0, 0

        optimizer.zero_grad()
        fr_z_bank: list[torch.Tensor] = []
        fr_e_bank: list[torch.Tensor] = []

        for step, batch in enumerate(loader, start=1):
            if epoch == start_epoch and step <= start_step:
                continue

            step_t0 = time.perf_counter()
            in_ids, in_mask, dec_in, lbls, syn_lbls, e_lex, has_fr_b = batch
            src_len = max(1, int(in_mask.sum(dim=1).max().item()))
            tgt_len = max(1, min(int((lbls != -100).sum(dim=1).max().item()), lbls.size(1)))
            in_ids = in_ids[:, :src_len].contiguous().to(device)
            in_mask = in_mask[:, :src_len].contiguous().to(device)
            dec_in = dec_in[:, :tgt_len].contiguous()
            lbls = lbls[:, :tgt_len].contiguous().to(device)
            syn_lbls = syn_lbls[:, :tgt_len].contiguous().to(device)
            e_lex = e_lex.to(device)
            has_fr_b = has_fr_b.to(device)

            global_step = (epoch - 1) * total_steps + step
            total_train_steps = max(1, epochs * total_steps)
            progress = min(1.0, global_step / total_train_steps)
            cur_drop = drop_prob + (drop_prob_end - drop_prob) * progress

            dec_in_masked = apply_prefix_dropout_fast(
                dec_in, vocab_lookup, tokenizer.unk_token_id, cur_drop
            ).to(device)

            out = model(
                input_ids=in_ids,
                attention_mask=in_mask,
                decoder_input_ids=dec_in_masked,
                labels=lbls,
            )
            loss_ce = out.loss
            loss = loss_ce

            l_lex_val, l_syn_val, l_orth_val = 0.0, 0.0, 0.0
            if subspace_head is not None:
                dec_valid_mask = (lbls != -100).long()
                aux = subspace_head(captured["H"], dec_valid_mask, e_lex, syn_lbls, has_fr=has_fr_b)
                loss_lex_term = aux["loss_lex"]

                # Accumulate French lexical vectors across grad_accum so batch_size=4 retains macro-batch InfoNCE
                valid_fr = has_fr_b > 0
                if int(valid_fr.sum().item()) >= 1:
                    H_cur = captured["H"]
                    if hasattr(subspace_head, "project_tokens"):
                        z_lex_cur, _ = subspace_head.project_tokens(H_cur)
                    else:
                        z_lex_cur = subspace_head.project(H_cur)
                    mf = dec_valid_mask.unsqueeze(-1).to(z_lex_cur.dtype)
                    zbar_cur = ((z_lex_cur * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0))[valid_fr]
                    ebar_cur = e_lex[valid_fr]
                    if fr_z_bank:
                        all_z = torch.cat(fr_z_bank + [zbar_cur], dim=0)
                        all_e = torch.cat(fr_e_bank + [ebar_cur], dim=0)
                        loss_lex_term = subspace_head.symmetric_infonce_loss(all_z, all_e)
                    fr_z_bank.append(zbar_cur.detach())
                    fr_e_bank.append(ebar_cur.detach())

                loss = (
                    loss_ce
                    + lambda_lex * loss_lex_term
                    + lambda_syn * aux["loss_syn"]
                    + lambda_orth * aux["loss_orth"]
                )
                l_lex_val = float(loss_lex_term.item())
                l_syn_val = float(aux["loss_syn"].item())
                l_orth_val = float(aux["loss_orth"].item())

            (loss / grad_accum).backward()
            captured.clear()
            opt_stepped = False
            if step % grad_accum == 0 or step == total_steps:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                fr_z_bank.clear()
                fr_e_bank.clear()
                opt_stepped = True

            ep_ce += float(loss_ce.item())
            ep_lex += l_lex_val
            ep_syn += l_syn_val
            ep_orth += l_orth_val
            steps += 1
            step_dt = time.perf_counter() - step_t0

            del out, loss, loss_ce
            if step % log_every == 0 or step == total_steps:
                rem_steps = (epochs - epoch) * total_steps + (total_steps - step)
                eta_min = (rem_steps * step_dt) / 60.0
                print(
                    f"  [{variant}] Ep {epoch}/{epochs} | Step {step}/{total_steps} | "
                    f"CE: {ep_ce / steps:.4f} | Orth: {ep_orth / steps:.4f} | "
                    f"{step_dt:.1f}s/step | Variant ETA: {eta_min:.0f}m",
                    flush=True,
                )

            if opt_stepped and save_every > 0 and (step % save_every == 0) and step < total_steps:
                total_elapsed = prior_elapsed + (time.perf_counter() - t0)
                save_rolling_checkpoint(
                    ckpt_dir=ckpt_dir,
                    model=model,
                    subspace_head=subspace_head,
                    optimizer=optimizer,
                    epoch=epoch,
                    step=step,
                    history=history,
                    elapsed_sec=total_elapsed,
                    accum={
                        "ep_ce": ep_ce,
                        "ep_lex": ep_lex,
                        "ep_syn": ep_syn,
                        "ep_orth": ep_orth,
                        "steps": steps,
                    },
                )
                print(f"  [CKPT] Saved mid-epoch checkpoint -> Ep {epoch}, Step {step}", flush=True)

        rec = {
            "epoch": epoch,
            "loss_ce": round(ep_ce / steps, 4),
            "loss_lex": round(ep_lex / steps, 4),
            "loss_syn": round(ep_syn / steps, 4),
            "loss_orth": round(ep_orth / steps, 4),
        }
        history.append(rec)
        total_elapsed = prior_elapsed + (time.perf_counter() - t0)
        save_rolling_checkpoint(
            ckpt_dir=ckpt_dir,
            model=model,
            subspace_head=subspace_head,
            optimizer=optimizer,
            epoch=epoch + 1,
            step=0,
            history=history,
            elapsed_sec=total_elapsed,
            accum=None,
        )
        print(
            f"[{variant}] Epoch {epoch}/{epochs} COMPLETE | CE: {rec['loss_ce']:.4f} | "
            f"Lex: {rec['loss_lex']:.4f} | Syn: {rec['loss_syn']:.4f} | Orth: {rec['loss_orth']:.4f} | "
            f"Saved epoch checkpoint",
            flush=True,
        )

    if hook_handle is not None:
        hook_handle.remove()

    elapsed = prior_elapsed + (time.perf_counter() - t0)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(ckpt_dir / "lora_adapter")
    if subspace_head is not None:
        atomic_torch_save(subspace_head.cpu().state_dict(), ckpt_dir / "subspace_head.pt")

    meta = {
        "variant": variant,
        "layer_idx": layer_idx,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "drop_prob": drop_prob,
        "lambdas": {"lex": lambda_lex, "syn": lambda_syn, "orth": lambda_orth},
        "train_time_sec": round(elapsed, 2),
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if resume_path.exists():
        resume_path.unlink()
    print(f"Saved FINAL {variant} checkpoint ({elapsed / 60:.1f} min) -> {ckpt_dir}", flush=True)
    del model, subspace_head, optimizer
    gc.collect()
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", type=Path, default=Path("data/triparallel_train.jsonl"))
    parser.add_argument("--cache-path", type=Path, default=Path("data/cached_train.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--drop-prob", type=float, default=0.4)
    parser.add_argument("--drop-prob-end", type=float, default=0.15)
    parser.add_argument("--layer-idx", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "auto", "dml"])
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["variant3_lora", "variant4_unified", "variant5_orthogonal"],
    )
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    device = get_device(args.device)
    print(f"Using training device: {device} | CPU threads: {torch.get_num_threads()}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    cached = build_or_load_cache(
        args.train_data, args.cache_path, tokenizer, device=torch.device("cpu")
    )

    summaries = []
    for v in args.variants:
        meta = train_variant(
            variant=v,
            data=cached,
            tokenizer=tokenizer,
            device=device,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            drop_prob=args.drop_prob,
            drop_prob_end=args.drop_prob_end,
            layer_idx=args.layer_idx,
            save_every=args.save_every,
            log_every=args.log_every,
        )
        summaries.append(meta)

    (args.out_dir / "ablation_train_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print("\nALL VARIANTS COMPLETE -> checkpoints/ablation_train_summary.json", flush=True)


if __name__ == "__main__":
    main()
