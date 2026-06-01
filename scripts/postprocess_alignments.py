#!/usr/bin/env python3

import os
import argparse
import numpy as np
import pandas as pd


def filter_topk(file_path, out_dir=".", topk=50):
    basename = os.path.basename(file_path)

    column_names = [
        "query", "target", "fident", "alnlen", "mismatch",
        "gapopen", "qstart", "qend", "tstart", "tend",
        "evalue", "bitscore"
    ]

    df = pd.read_csv(file_path, sep="\t", header=None, names=column_names)
    df["evalue"] = pd.to_numeric(df["evalue"], errors="coerce")
    df["fident"] = pd.to_numeric(df["fident"], errors="coerce")
    df["bitscore"] = pd.to_numeric(df["bitscore"], errors="coerce")

    # Keep top-k per query
    topk_df = (
        df.sort_values(
            ["query", "evalue", "bitscore", "fident"],
            ascending=[True, True, False, False]
        )
        .groupby("query", sort=False)
        .head(topk)
    )

    os.makedirs(out_dir, exist_ok=True)
    out_name = f"{os.path.splitext(basename)[0]}.top{topk}.m8"
    out_path = os.path.join(out_dir, out_name)
    topk_df.to_csv(out_path, sep="\t", index=False, header=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keep top-k Foldseek hits per query")
    parser.add_argument("--file", required=True, help="Input Foldseek .m8 file")
    parser.add_argument("--out_dir", default=".", help="Output directory")
    parser.add_argument("--topk", type=int, default=30, help="Top-k hits per query")
    args = parser.parse_args()

    filter_topk(args.file, args.out_dir, args.topk)


