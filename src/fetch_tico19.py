import json
import re
import urllib.request
import zipfile
from pathlib import Path

from src.extract_targets import build_records, write_jsonl

TICO_ZIP_URLS = [
    "https://tico-19.github.io/data/tico19-testset.zip",
    "https://github.com/tico-19/tico-19.github.io/raw/master/data/tico19-testset.zip",
]


def norm_text(s: str) -> str:
    s = re.sub(r"[^\w\s]", "", s.strip().lower())
    return re.sub(r"\s+", " ", s)


def word_ngrams(s: str, n: int = 8) -> set[tuple[str, ...]]:
    words = norm_text(s).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_tsv_rows(raw_bytes: bytes) -> list[dict[str, str]]:
    lines = raw_bytes.decode("utf-8").splitlines()
    if not lines:
        return []
    header = [h.strip() for h in lines[0].split("\t")]
    rows = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < len(header):
            continue
        rows.append({h: val.strip() for h, val in zip(header, parts)})
    return rows


def fetch_tico_triparallel(cache_dir: Path, exclude_cmu_tag: bool = False) -> tuple[list[dict], int]:
    zip_path = cache_dir / "tico19-testset.zip"
    if not zip_path.exists():
        print("Downloading TICO-19 multi-parallel corpus (~12 MB)...")
        for url in TICO_ZIP_URLS:
            try:
                urllib.request.urlretrieve(url, zip_path)
                break
            except Exception as e:
                print(f"Mirror {url} failed ({e}), trying next...")
        if not zip_path.exists():
            raise RuntimeError("Could not download tico19-testset.zip")

    skipped_cmu = 0
    fr_map: dict[str, tuple[str, str]] = {}
    tri_rows: list[dict] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        en_fr_files = sorted(n for n in names if n.endswith(".tsv") and ".en-fr" in n.lower() and "fr_ca" not in n.lower())
        en_ht_files = sorted(n for n in names if n.endswith(".tsv") and ".en-ht" in n.lower())

        if not (en_fr_files and en_ht_files):
            raise RuntimeError(f"Unexpected TICO-19 archive layout: {names[:15]}")

        for fn in en_fr_files:
            for row in load_tsv_rows(zf.read(fn)):
                en = row.get("sourceString") or row.get("en") or ""
                fr = row.get("targetString") or row.get("fr") or ""
                if en and fr:
                    fr_map[norm_text(en)] = (en, fr)

        for fn in en_ht_files:
            for row in load_tsv_rows(zf.read(fn)):
                src_tag = (row.get("source") or "").upper()
                if exclude_cmu_tag and "CMU" in src_tag:
                    skipped_cmu += 1
                    continue
                en = row.get("sourceString") or row.get("en") or ""
                ht = row.get("targetString") or row.get("ht") or ""
                key = norm_text(en)
                if key in fr_map and ht:
                    orig_e, orig_f = fr_map[key]
                    tri_rows.append({"en": orig_e, "fr": orig_f, "ht": ht, "domain": src_tag})

    return tri_rows, skipped_cmu


def main():
    data_dir = Path("data")
    flores_dev = [json.loads(l) for l in (data_dir / "flores200_dev.jsonl").open(encoding="utf-8")]
    flores_test = [json.loads(l) for l in (data_dir / "flores200_devtest.jsonl").open(encoding="utf-8")]

    # Collect any held-out CMU Crisis files in data/ if present
    cmu_files = sorted(data_dir.glob("*crisis*.jsonl"))
    cmu_rows = []
    for cf in cmu_files:
        cmu_rows.extend(json.loads(l) for l in cf.open(encoding="utf-8"))

    held_out_en = {norm_text(r["en"]) for r in flores_test} | {norm_text(r["en"]) for r in cmu_rows}
    held_out_ht = {norm_text(r["ht"]) for r in flores_test} | {norm_text(r["ht"]) for r in cmu_rows if "ht" in r}
    seen_en = {norm_text(r["en"]) for r in flores_dev} | held_out_en
    seen_ht = {norm_text(r["ht"]) for r in flores_dev} | held_out_ht

    raw_tico, skipped_cmu = fetch_tico_triparallel(data_dir, exclude_cmu_tag=bool(cmu_rows))

    clean_en, clean_fr, clean_ht = [], [], []
    dropped_dups = 0
    for r in raw_tico:
        ne, nh = norm_text(r["en"]), norm_text(r["ht"])
        if ne in seen_en or nh in seen_ht:
            dropped_dups += 1
            continue
        seen_en.add(ne)
        seen_ht.add(nh)
        clean_en.append(r["en"])
        clean_fr.append(r["fr"])
        clean_ht.append(r["ht"])

    tico_records = build_records(clean_en, clean_fr, clean_ht, source="tico19")
    write_jsonl(data_dir / "tico19.jsonl", tico_records)

    combined = flores_dev + tico_records
    train_path = data_dir / "triparallel_train.jsonl"
    write_jsonl(train_path, combined)

    # Hard verification audit against held-out splits
    train_en_norm = {norm_text(r["en"]) for r in combined}
    train_ht_norm = {norm_text(r["ht"]) for r in combined}
    exact_en_overlap = len(train_en_norm & held_out_en)
    exact_ht_overlap = len(train_ht_norm & held_out_ht)

    train_8grams = set().union(*(word_ngrams(r["en"], 8) for r in combined))
    test_8grams = set().union(*(word_ngrams(r["en"], 8) for r in flores_test))
    ngram_overlap = len(train_8grams & test_8grams)

    print("\n=== Deduplication & Leakage Verification Audit ===")
    print(f"FLORES-200 dev tuples          : {len(flores_dev):,}")
    print(f"TICO-19 raw aligned tuples     : {len(raw_tico) + skipped_cmu:,}")
    print(f"Skipped CMU-tagged rows        : {skipped_cmu}")
    print(f"Dropped exact/internal dups    : {dropped_dups}")
    print(f"Clean TICO-19 tuples added     : {len(tico_records):,}")
    print(f"Combined triparallel_train.jsonl: {len(combined):,}")
    print(f"Held-out exact EN overlap      : {exact_en_overlap}")
    print(f"Held-out exact HT overlap      : {exact_ht_overlap}")
    print(f"Held-out 8-gram EN overlap     : {ngram_overlap}")

    assert exact_en_overlap == 0, "LEAKAGE DETECTED in English source!"
    assert exact_ht_overlap == 0, "LEAKAGE DETECTED in Haitian Creole target!"
    print("STATUS: PASSED (0 held-out leakage verified)\n")


if __name__ == "__main__":
    main()