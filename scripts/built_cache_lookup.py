#!/usr/bin/env python3
import argparse
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from joblib import dump, load
from collections import defaultdict



M8_COLS = [
    "query","target","fident","alnlen","mismatch","gapopen",
    "qstart","qend","tstart","tend","evalue","bitscore"
]


def load_foldseek_csv(path):
    df = pd.read_csv(
        path, sep="\t", header=None, names=M8_COLS,
        dtype={"query":str,"target":str}, low_memory=False
    )

    df = df.rename(columns={"query": "pid1", "target": "pid2"}).copy()
    df["pid1"] = df["pid1"].astype(str)
    df["pid2"] = df["pid2"].astype(str)
    df["bitscore"] = pd.to_numeric(df["bitscore"], errors="coerce").fillna(0.0)
    return df


def build_bits_intra_lookup(df, make_symmetric=True, take="max", drop_self=True):
    agg = defaultdict(float) if take in ("max", "sum") else dict()

    for row in df.itertuples(index=False):
        pid1, pid2, bs = row.pid1, row.pid2, row.bitscore

        if drop_self and pid1 == pid2:
            continue

        if take == "max":
            agg[(pid1, pid2)] = max(agg[(pid1, pid2)], bs)
            if make_symmetric:
                agg[(pid2, pid1)] = max(agg[(pid2, pid1)], bs)
        else:
            agg[(pid1, pid2)] = bs
            if make_symmetric:
                agg[(pid2, pid1)] = bs

    return dict(agg)


def build_species_intra_cache(intra_m8_path, out_path, compress_level=3):
    df = load_foldseek_csv(str(intra_m8_path))
    lookup = build_bits_intra_lookup(df)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dump(lookup, out_path, compress=compress_level)
    return out_path


def build_all_species_intra_caches(intra_dir, species_list, out_dir, compress_level=3):
    intra_dir = Path(intra_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_files = []
    for s in tqdm(list(species_list), desc="Building per-species intra cache"):
        in_file = intra_dir / f"{s}_vs_{s}.m8"
        out_file = out_dir / f"{s}.joblib"
        build_species_intra_cache(in_file, out_file, compress_level=compress_level)
        out_files.append(out_file)

    return out_files


def load_species_intra_cache(cache_file):
    if not Path(cache_file).exists():
        raise FileNotFoundError(f"Missing intra cache: {cache_file}")
    return load(cache_file)


def main():
    parser = argparse.ArgumentParser(description="Build per-species Foldseek intra cache")
    parser.add_argument("--intra_m8", required=True, help="Input species_vs_species m8 file")
    parser.add_argument("--species", required=True, help="Proteome ID")
    parser.add_argument("--out_dir", required=True, help="Output cache directory")
    parser.add_argument("--compress_level", type=int, default=3)
    args = parser.parse_args()

    out_file = Path(args.out_dir) / f"{args.species}.joblib"
    build_species_intra_cache(args.intra_m8, out_file, compress_level=args.compress_level)
    print(f"[DONE] Intra cache built: {out_file}")


if __name__ == "__main__":
    main()


    