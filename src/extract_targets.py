import argparse
import json
import random
import re
import tarfile
import urllib.request
from pathlib import Path

_NLP_FR = None

def get_nlp_fr():
    global _NLP_FR
    if _NLP_FR is None:
        import spacy
        _NLP_FR = spacy.load("fr_core_news_sm")
    return _NLP_FR

LEX_POS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM"}

TMA_MARKERS = {"te", "ap", "pral", "ta", "fèk", "fin", "konn", "sòt"}
NEG_MARKERS = {"pa", "poko", "janm"}
COPULA_MARKERS = {"se", "ye"}
PRENOM_DETS = {"yon"}
POST_DETS = {"la", "a", "an", "nan", "lan"}
HOMOGRAPH_DETS = {"nan", "a", "an"}
CLAUSE_PUNCTS = {".", "!", "?", ";", ":", ",", "…"}

PHRASE_BOUNDARY_WORDS = {
    "pou", "sou", "ak", "avèk", "san", "epi", "men", "oswa",
    "ke", "ki", "si", "pandan", "depi", "jis", "tankou", "nan", "an",
}

PRONOUNS = {
    "mwen": "PRON_1SG", "m": "PRON_1SG",
    "ou": "PRON_2SG", "w": "PRON_2SG",
    "li": "PRON_3SG", "l": "PRON_3SG",
    "nou": "PRON_1PL", "n": "PRON_1PL",
    "yo": "PRON_3PL",
}

AGGLUTINATED_NOUNS = {
    "dlo", "lajan", "lekòl", "legliz", "lalin", "lapli", "lanmè",
    "lavi", "lanmò", "lannwit", "lè", "zòrèy", "zye", "zanmi", "zwazo",
}

# Surface forms eligible for closed-class prefix dropout on shifted decoder input Y_{<t}
CLOSED_CLASS_SURFACE_FORMS = (
    TMA_MARKERS
    | NEG_MARKERS
    | COPULA_MARKERS
    | PRENOM_DETS
    | POST_DETS
    | set(PRONOUNS.keys())
    | {"t", "pat"}
)

# 32-class token-level syntactic slot vocabulary:
# Class 0 = CONTENT (open-class stem), Classes 1..31 = closed-class grammatical markers
CONTENT_TAG = "CONTENT"
CONTENT_CLASS_ID = 0

SYN_TAG_LIST = (
    [CONTENT_TAG]
    + [f"[TMA:{m}]" for m in sorted(TMA_MARKERS)]
    + [f"[NEG:{m}]" for m in sorted(NEG_MARKERS)]
    + [f"[COP:{m}]" for m in sorted(COPULA_MARKERS)]
    + [f"[DET:{m}]" for m in sorted(PRENOM_DETS | POST_DETS | {"yo", "DEF"})]
    + sorted({f"[{v}]" for v in PRONOUNS.values()})
    + ["[AGGL_NOUN]", "[FUNC]"]
)
SYN_TAG_VOCAB = {tag: idx for idx, tag in enumerate(SYN_TAG_LIST)}

FLORES_URLS = [
    "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
    "https://tinyurl.com/flores200dataset",
]

NTREX_BASE_URL = (
    "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128"
)
NTREX_FILES = {
    "eng_Latn": "newstest2019-src.eng.txt",
    "fra_Latn": "newstest2019-ref.fra.txt",
    "hat_Latn": "newstest2019-ref.hat.txt",
}


def tokenize_ht_with_spans(text: str) -> list[tuple[str, int, int]]:
    """
    Tokenizes Haitian Creole text into (normalized_token, start_char, end_char) tuples,
    splitting clitic contractions (e.g., t'ap -> t + ap, p'ap/pap -> pa + ap, pat -> pa + te)
    while preserving character offsets in the source string for subword alignment.
    """
    lowered = text.lower()
    tokens: list[tuple[str, int, int]] = []
    for i, match in enumerate(re.finditer(r"[A-Za-z\u00c0-\u00ff0-9']+|[.,;?!:]", lowered)):
        tok = match.group(0)
        start, end = match.span()
        if tok in CLAUSE_PUNCTS:
            tokens.append((tok, start, end))
            continue
        m = re.match(r"^([mwlnyt])'([a-z\u00e0-\u00ff]+)$", tok)
        if tok in {"p'ap", "pap"}:
            # Fused negator + progressive marker (pa + ap)
            split_idx = start + 1
            ap_start = start + 2 if "'" in tok else start + 1
            tokens.append(("pa", start, split_idx))
            tokens.append(("ap", ap_start, end))
        elif m:
            split_idx = start + 1
            tokens.append((m.group(1), start, split_idx))
            tokens.append((m.group(2), split_idx + 1, end))
        elif tok == "pat" and i > 0:
            # Fused negator + anterior marker (pa + te)
            tokens.append(("pa", start, start + 2))
            tokens.append(("te", start + 2, end))
        else:
            cleaned = tok.strip("'")
            if cleaned:
                left_trim = len(tok) - len(tok.lstrip("'"))
                right_trim = len(tok) - len(tok.rstrip("'"))
                tokens.append((cleaned, start + left_trim, end - right_trim))
    return tokens


def tokenize_ht(text: str) -> list[str]:
    return [tok for tok, _, _ in tokenize_ht_with_spans(text)]


def extract_z_lex(fr_text: str) -> str:
    doc = get_nlp_fr()(fr_text)
    lemmas = [
        tok.lemma_.lower()
        for tok in doc
        if tok.pos_ in LEX_POS
        and not tok.is_stop
        and (tok.is_alpha or tok.like_num)
    ]
    return " ".join(lemmas) if lemmas else fr_text.lower()


def _is_np_right_edge(
    tok: str, skeleton: list[str], can_merge_content: bool, next_tok: str
) -> bool:
    has_left_np = (
        can_merge_content
        and bool(skeleton)
        and skeleton[-1] in {CONTENT_TAG, "[AGGL_NOUN]"}
    )
    if not has_left_np:
        return False
    if tok not in HOMOGRAPH_DETS:
        return True  # unambiguous "la" / "lan" after an NP

    # For homographs ("nan", "an", "a"), require a non-content right boundary
    if not next_tok or next_tok in CLAUSE_PUNCTS:
        return True
    if (
        next_tok in TMA_MARKERS
        or next_tok in NEG_MARKERS
        or next_tok in COPULA_MARKERS
        or next_tok in PRONOUNS
        or next_tok in PHRASE_BOUNDARY_WORDS
        or next_tok == "t"
    ):
        return True
    return False


def extract_syn_targets(ht_text: str, collapse_def_det: bool = False) -> dict:
    """
    Deterministically parses Haitian Creole text into:
      - z_syn: collapsed morphosyntactic skeleton string
      - word_spans: list of (start_char, end_char, tag_str, tag_id) per word unit
      - syn_tags: ordered closed-class grammatical slot tags (excluding CONTENT)
      - syn_tag_ids: integer IDs in SYN_TAG_VOCAB for closed-class slots
    """
    token_spans = tokenize_ht_with_spans(ht_text)
    skeleton: list[str] = []
    word_spans: list[tuple[int, int, str, int]] = []
    can_merge_content = False

    for i, (tok, start, end) in enumerate(token_spans):
        prev_tok = token_spans[i - 1][0] if i > 0 else ""
        next_tok = token_spans[i + 1][0] if i + 1 < len(token_spans) else ""

        if tok in CLAUSE_PUNCTS:
            can_merge_content = False
            continue

        if tok in NEG_MARKERS:
            tag = f"[NEG:{tok}]"
            skeleton.append(tag)
            can_merge_content = False
        elif tok == "t" and (next_tok in {"ap", "a", "al"} or prev_tok in NEG_MARKERS or prev_tok in PRONOUNS):
            tag = "[TMA:te]"
            skeleton.append(tag)
            can_merge_content = False
        elif tok in TMA_MARKERS:
            tag = f"[TMA:{tok}]"
            skeleton.append(tag)
            can_merge_content = False
        elif tok in COPULA_MARKERS:
            tag = f"[COP:{tok}]"
            skeleton.append(tag)
            can_merge_content = False
        elif tok in PRENOM_DETS:
            tag = f"[DET:{tok}]"
            skeleton.append(tag)
            can_merge_content = False
        elif tok == "yo":
            if (
                can_merge_content
                and skeleton
                and skeleton[-1].startswith((CONTENT_TAG, "[DET:", "[AGGL_NOUN]"))
            ):
                tag = "[DET:yo]"
            else:
                tag = "[PRON_3PL]"
            skeleton.append(tag)
            can_merge_content = False
        elif tok in POST_DETS and _is_np_right_edge(
            tok, skeleton, can_merge_content, next_tok
        ):
            tag = "[DET:DEF]" if collapse_def_det else f"[DET:{tok}]"
            skeleton.append(tag)
            # Keep can_merge_content=True so stacked determiners (e.g., "... la yo") attach
        elif tok in PRONOUNS and not (tok == "li" and prev_tok in (TMA_MARKERS | {"pou", "pa"})):
            tag = f"[{PRONOUNS[tok]}]"
            skeleton.append(tag)
            can_merge_content = False
        elif tok in AGGLUTINATED_NOUNS:
            tag = "[AGGL_NOUN]"
            skeleton.append(tag)
            can_merge_content = True
        elif tok in PHRASE_BOUNDARY_WORDS:
            tag = "[FUNC]"
            skeleton.append(tag)
            can_merge_content = False
        else:
            tag = CONTENT_TAG
            if not can_merge_content or not skeleton or skeleton[-1] != CONTENT_TAG:
                skeleton.append(CONTENT_TAG)
            can_merge_content = True

        word_spans.append((start, end, tag, SYN_TAG_VOCAB[tag]))

    syn_tags = [t for t in skeleton if t != CONTENT_TAG]
    syn_tag_ids = [SYN_TAG_VOCAB[t] for t in syn_tags]

    return {
        "z_syn": " ".join(skeleton),
        "word_spans": word_spans,
        "syn_tags": syn_tags,
        "syn_tag_ids": syn_tag_ids,
    }


def extract_z_syn(ht_text: str) -> str:
    return extract_syn_targets(ht_text)["z_syn"]


def align_subword_syn_targets(
    ht_text: str,
    tokenizer,
    max_length: int = 256,
    ignore_index: int = -100,
    collapse_def_det: bool = True,
) -> tuple[list[int], list[int]]:
    """
    Tokenizes `ht_text` under NLLB's target language (`hat_Latn`) and maps every
    SentencePiece subword position t to its deterministic slot ID in SYN_TAG_VOCAB.
    """
    word_spans = extract_syn_targets(ht_text, collapse_def_det=collapse_def_det)["word_spans"]
    tokenizer.tgt_lang = "hat_Latn"
    enc = tokenizer(
        text_target=ht_text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    input_ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]
    special_ids = set(tokenizer.all_special_ids)

    subword_labels: list[int] = []
    for tok_id, (s_start, s_end) in zip(input_ids, offsets):
        if tok_id in special_ids or s_end <= s_start:
            subword_labels.append(ignore_index)
            continue

        matched_id = ignore_index
        best_overlap = 0
        for w_start, w_end, _, tag_id in word_spans:
            overlap = min(s_end, w_end) - max(s_start, w_start)
            if overlap > best_overlap:
                best_overlap = overlap
                matched_id = tag_id
        subword_labels.append(matched_id)

    return input_ids, subword_labels


def mask_closed_class_prefix_tokens(
    decoder_input_ids,
    tokenizer,
    drop_prob: float = 0.4,
    rng: random.Random | None = None,
):
    """
    Applies closed-class prefix dropout to teacher-forced decoder_input_ids (B, T),
    replacing closed-class Haitian Creole tokens with tokenizer.unk_token_id so
    intermediate decoder layers cannot trivially copy gold syntax from Y_{<t}.
    """
    if drop_prob <= 0.0:
        return decoder_input_ids

    unk_id = tokenizer.unk_token_id
    special_ids = set(tokenizer.all_special_ids)
    masked = decoder_input_ids.clone()
    generator = rng if rng is not None else random

    B, T = masked.shape
    for b in range(B):
        for t in range(1, T):  # preserve forced BOS at t=0
            tok_id = int(masked[b, t].item())
            if tok_id in special_ids:
                continue
            piece = (
                tokenizer.convert_ids_to_tokens(tok_id)
                .replace("▁", "")
                .strip()
                .lower()
            )
            if piece in CLOSED_CLASS_SURFACE_FORMS and generator.random() < drop_prob:
                masked[b, t] = unk_id
    return masked


def download_and_read_flores(cache_dir: Path) -> dict[str, dict[str, list[str]]]:
    tar_path = cache_dir / "flores200_dataset.tar.gz"
    if not tar_path.exists():
        print("Downloading official FLORES-200 archive (~25 MB)...")
        for url in FLORES_URLS:
            try:
                urllib.request.urlretrieve(url, tar_path)
                break
            except Exception as e:
                print(f"Mirror {url} failed ({e}), trying next...")
        if not tar_path.exists():
            raise RuntimeError("Failed to download FLORES-200 archive.")

    langs = ("eng_Latn", "fra_Latn", "hat_Latn")
    data: dict[str, dict[str, list[str]]] = {sp: {} for sp in ("dev", "devtest")}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            for sp in ("dev", "devtest"):
                for lang in langs:
                    if member.name.endswith(f"/{sp}/{lang}.{sp}"):
                        raw = tf.extractfile(member).read().decode("utf-8")
                        data[sp][lang] = [ln.strip() for ln in raw.splitlines()]
    return data


def download_and_read_ntrex(cache_dir: Path) -> dict[str, list[str]]:
    ntrex_dir = cache_dir / "ntrex128"
    ntrex_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, list[str]] = {}
    for lang, fname in NTREX_FILES.items():
        local_path = ntrex_dir / fname
        if not local_path.exists():
            url = f"{NTREX_BASE_URL}/{fname}"
            print(f"Downloading NTREX-128 {fname}...")
            urllib.request.urlretrieve(url, local_path)
        data[lang] = [
            ln.strip() for ln in local_path.read_text(encoding="utf-8").splitlines()
        ]
    return data


def build_records(
    en_list: list[str], fr_list: list[str], ht_list: list[str], source: str
) -> list[dict]:
    records = []
    for en, fr, ht in zip(en_list, fr_list, ht_list):
        if not (en and fr and ht):
            continue
        syn = extract_syn_targets(ht)
        records.append(
            {
                "source": source,
                "en": en,
                "fr": fr,
                "ht": ht,
                "z_lex": extract_z_lex(fr),
                "z_syn": syn["z_syn"],
                "word_spans": syn["word_spans"],
                "syn_tags": syn["syn_tags"],
                "syn_tag_ids": syn["syn_tag_ids"],
            }
        )
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Build deterministic tri-parallel targets (FLORES-200 + NTREX-128)."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--skip-ntrex",
        action="store_true",
        help="Skip NTREX-128 download if running offline without cached files.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = out_dir / "syn_tag_vocab.json"
    vocab_path.write_text(
        json.dumps(SYN_TAG_VOCAB, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved 32-class syntactic slot vocabulary -> {vocab_path}")

    flores = download_and_read_flores(out_dir)
    flores_dev = build_records(
        flores["dev"]["eng_Latn"],
        flores["dev"]["fra_Latn"],
        flores["dev"]["hat_Latn"],
        source="flores200_dev",
    )
    flores_devtest = build_records(
        flores["devtest"]["eng_Latn"],
        flores["devtest"]["fra_Latn"],
        flores["devtest"]["hat_Latn"],
        source="flores200_devtest",
    )

    write_jsonl(out_dir / "flores200_dev.jsonl", flores_dev)
    write_jsonl(out_dir / "flores200_devtest.jsonl", flores_devtest)
    print(f"Saved {len(flores_dev):,} tuples -> {out_dir / 'flores200_dev.jsonl'}")
    print(
        f"Saved {len(flores_devtest):,} held-out tuples -> {out_dir / 'flores200_devtest.jsonl'}"
    )

    train_records = list(flores_dev)
    if not args.skip_ntrex:
        ntrex = download_and_read_ntrex(out_dir)
        ntrex_recs = build_records(
            ntrex["eng_Latn"],
            ntrex["fra_Latn"],
            ntrex["hat_Latn"],
            source="ntrex128",
        )
        write_jsonl(out_dir / "ntrex128.jsonl", ntrex_recs)
        train_records.extend(ntrex_recs)
        print(f"Saved {len(ntrex_recs):,} tuples -> {out_dir / 'ntrex128.jsonl'}")

    train_path = out_dir / "triparallel_train.jsonl"
    write_jsonl(train_path, train_records)
    print(
        f"Saved combined human tri-parallel training set: {len(train_records):,} tuples -> {train_path}\n"
    )

    print("--- Verified Sample Records (FLORES-200 dev) ---")
    for rec in flores_dev[:3]:
        print(f"EN      : {rec['en']}")
        print(f"FR      : {rec['fr']}")
        print(f"HT      : {rec['ht']}")
        print(f"Z_LEX   : {rec['z_lex']}")
        print(f"Z_SYN   : {rec['z_syn']}")
        print(f"SYN_TAGS: {rec['syn_tags']}\n")


if __name__ == "__main__":
    main()
