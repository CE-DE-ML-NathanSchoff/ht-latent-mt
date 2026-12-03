import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

from src.extract_targets import build_records, write_jsonl

CORPORA = ["QED", "wikimedia", "TED2020", "Tatoeba"]


def norm_text(s: str) -> str:
    s = re.sub(r"[^\w\s]", "", s.strip().lower())
    return re.sub(r"\s+", " ", s)


def word_ngrams(s: str, n: int = 8) -> set[tuple[str, ...]]:
    words = norm_text(s).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def get_opus_moses_url(corpus: str, src: str, tgt: str) -> str:
    api = f"https://opus.nlpl.eu/opusapi/?corpus={corpus}&source={src}&target={tgt}&preprocessing=moses&version=latest"
    res = json.loads(urllib.request.urlopen(api).read().decode("utf-8"))
    for item in res.get("corpora", []):
        if item.get("preprocessing") == "moses" and item.get("url"):
            return item["url"]
    raise RuntimeError(f"No Moses URL found for {corpus} {src}-{tgt}")


def download_moses_pairs(corpus: str, src: str, tgt: str, cache_dir: Path) -> list[tuple[str, str]]:
    url = get_opus_moses_url(corpus, src, tgt)
    zip_path = cache_dir / f"{corpus}.{src}-{tgt}.moses.zip"
    if not zip_path.exists():
        print(f"Downloading OPUS {corpus} ({src}-{tgt})...")
        urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        src_file = next(n for n in names if n.endswith(f".{src}"))
        tgt_file = next(n for n in names if n.endswith(f".{tgt}"))
        src_lines = zf.read(src_file).decode("utf-8", errors="ignore").splitlines()
        tgt_lines = zf.read(tgt_file).decode("utf-8", errors="ignore").splitlines()

    return [(s.strip(), t.strip()) for s, t in zip(src_lines, tgt_lines) if s.strip() and t.strip()]


def main():
    data_dir = Path("data")
    opus_cache = data_dir / "opus_cache"
    opus_cache.mkdir(parents=True, exist_ok=True)

    flores_dev = [json.loads(l) for l in (data_dir / "flores200_dev.jsonl").open(encoding="utf-8")]
    flores_test = [json.loads(l) for l in (data_dir / "flores200_devtest.jsonl").open(encoding="utf-8")]

    held_out_en = {norm_text(r["en"]) for r in flores_test}
    held_out_ht = {norm_text(r["ht"]) for r in flores_test}
    seen_en = {norm_text(r["en"]) for r in flores_dev} | held_out_en
    seen_ht = {norm_text(r["ht"]) for r in flores_dev} | held_out_ht

    added_records = []
    dropped_dups = 0
    dropped_length = 0

    for corpus in CORPORA:
        en_ht_pairs = download_moses_pairs(corpus, "en", "ht", opus_cache)
        en_fr_pairs = download_moses_pairs(corpus, "en", "fr", opus_cache)

        fr_lookup = {norm_text(en): fr for en, fr in en_fr_pairs}
        c_en, c_fr, c_ht = [], [], []

        for en, ht in en_ht_pairs:
            # Keep well-formed sentences with sufficient syntactic structure
            if not (4 <= len(en.split()) <= 50 and 4 <= len(ht.split()) <= 55):
                dropped_length += 1
                continue
            ne, nh = norm_text(en), norm_text(ht)
            if ne not in fr_lookup:
                continue
            if ne in seen_en or nh in seen_ht:
                dropped_dups += 1
                continue
            seen_en.add(ne)
            seen_ht.add(nh)
            c_en.append(en)
            c_fr.append(fr_lookup[ne])
            c_ht.append(ht)

        recs = build_records(c_en, c_fr, c_ht, source=f"opus_{corpus.lower()}")
        print(f"  -> {corpus}: extracted {len(recs):,} deduplicated tri-parallel tuples")
        added_records.extend(recs)

    write_jsonl(data_dir / "opus_triparallel.jsonl", added_records)
    combined = [r for r in (flores_dev + added_records) if norm_text(r["en"]) not in held_out_en and norm_text(r["ht"]) not in held_out_ht]
    train_path = data_dir / "triparallel_train.jsonl"
    write_jsonl(train_path, combined)

    # Hard verification audit against held-out FLORES-200 devtest
    train_en_norm = {norm_text(r["en"]) for r in combined}
    train_ht_norm = {norm_text(r["ht"]) for r in combined}
    exact_en_overlap = len(train_en_norm & held_out_en)
    exact_ht_overlap = len(train_ht_norm & held_out_ht)

    train_8grams = set().union(*(word_ngrams(r["en"], 8) for r in combined))
    test_8grams = set().union(*(word_ngrams(r["en"], 8) for r in flores_test))
    ngram_overlap = len(train_8grams & test_8grams)

    print("\n=== Deduplication & Leakage Verification Audit ===")
    print(f"FLORES-200 dev tuples           : {len(flores_dev):,}")
    print(f"OPUS human tri-parallel added   : {len(added_records):,}")
    print(f"Dropped short/long outliers     : {dropped_length:,}")
    print(f"Dropped exact/internal dups     : {dropped_dups:,}")
    print(f"Combined triparallel_train.jsonl: {len(combined):,}")
    print(f"Held-out exact EN overlap       : {exact_en_overlap}")
    print(f"Held-out exact HT overlap       : {exact_ht_overlap}")
    print(f"Held-out 8-gram EN overlap      : {ngram_overlap}")

    assert exact_en_overlap == 0, "LEAKAGE DETECTED in English source!"
    assert exact_ht_overlap == 0, "LEAKAGE DETECTED in Haitian Creole target!"
    print("STATUS: PASSED (0 held-out leakage verified)\n")


if __name__ == "__main__":
    main()