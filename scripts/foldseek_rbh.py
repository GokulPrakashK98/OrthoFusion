import os
import json
import sqlite3
import argparse
import pandas as pd



M8_COLS = [
    "query", "target", "fident", "alnlen", "mismatch", "gapopen",
    "qstart", "qend", "tstart", "tend", "evalue", "bitscore"
]


def read_m8(path):
    """Read m8 files and convert to numeric fields"""
    df = pd.read_csv(
        path, sep="\t", header=None, names=M8_COLS,
        dtype={"query":str,"target":str}, low_memory=False
    )
    df = df[df["query"] != df["target"]].copy()
    df = df.dropna(subset=["bitscore"])

    for c in ("fident","alnlen","qstart","qend","tstart","tend","evalue","bitscore"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["alnlen"] = df["alnlen"].fillna(0).astype(int)
    return df


def load_proteome_mappings(proteome_map):
    """Load the proteome to protein id mappings"""
    with open(proteome_map, "r") as json_file:
        proteome_protein_map = json.load(json_file)
    return proteome_protein_map


def load_lengths_map(db_path, pids):
    """Fetch sequence lengths for all proteins"""
    pids = list(pids)
    if not pids:
        return {}
    
    conn = sqlite3.connect(db_path)

    try:
        q = "SELECT protein_id, length FROM protein_length WHERE protein_id IN ({})".format(
            ",".join(["?"]*len(pids))
        )
        rows = conn.cursor().execute(q, tuple(pids)).fetchall()
        lens = {pid: int(L or 0) for pid, L in rows}
        return lens
    finally:
        conn.close()
    


def _overlap_fail(qlen, slen, qAggr, sAggr, qLoc, sLoc, cov_cutoff, over_cutoff):
    """Return True if alignment fails overlap/coverage filters."""
    if qAggr < over_cutoff * qlen: return True
    if qLoc  < cov_cutoff  * qlen: return True
    if sAggr < over_cutoff * slen: return True
    if sLoc  < cov_cutoff  * slen: return True
    return False


def apply_fragment_filter(df, lenQ, lenS, cov_cutoff=0.20, over_cutoff=0.30):
    """Remove short fragment alignments based on query/subject coverage."""
    qlen = df["query"].map(lenQ).fillna(0).astype(int)
    slen = df["target"].map(lenS).fillna(0).astype(int)
    qAggr = (df["qend"] - df["qstart"]).abs().astype(int) + 1
    sAggr = (df["tend"] - df["tstart"]).abs().astype(int) + 1
    qLoc  = df["alnlen"].astype(int)
    sLoc  = df["alnlen"].astype(int)

    keep = []
    for a, b, qa, sa, ql, sl in zip(qlen, slen, qAggr, sAggr, qLoc, sLoc):
        if a <= 0 or b <= 0:
            keep.append(False)
            continue
        keep.append(not _overlap_fail(a, b, qa, sa, ql, sl, cov_cutoff, over_cutoff))
    return df.loc[keep].copy()


# ----------------- Foldseek RBH ------------------------
def get_foldseek_rbh(
        ab_m8, ba_m8, sp1, sp2, proteome_map, length_map, cov_cutoff=0.20, 
        over_cutoff=0.30, min_bitscore=40.0, topk=1, out_dir=None
    ):
    """
    Compute RBH between two proteomes using Foldseek alignment results
    and coverage filtering.
    """
    # Mappings
    proteome_protein_map = load_proteome_mappings(proteome_map)

    if sp1 not in proteome_protein_map or sp2 not in proteome_protein_map:
        raise KeyError(f"Missing proteome mapping for {sp1} or {sp2}")

    lenA = load_lengths_map(length_map, set(proteome_protein_map[sp1]))
    lenB = load_lengths_map(length_map, set(proteome_protein_map[sp2]))

    # Foldseek/MMseqs2 may shorten IDs from headers containing pipes
    # (e.g. sp|O07835|IORA_THEKO -> O07835). Build a mapping from every
    # pipe-delimited sub-part back to the full ID, so whatever foldseek
    # extracted can be translated. If there are no pipes, the ID maps
    # to itself. Ambiguous sub-parts (shared by multiple proteins) are
    # excluded to avoid wrong mappings.
    def _build_id_map(full_ids):
        m = {}
        ambiguous = set()
        for fid in full_ids:
            m[fid] = fid
            for part in fid.split("|"):
                if part and part != fid:
                    if part in ambiguous:
                        continue
                    if part in m and m[part] != fid:
                        del m[part]
                        ambiguous.add(part)
                    else:
                        m[part] = fid
        return m

    id_map_A = _build_id_map(proteome_protein_map[sp1])
    id_map_B = _build_id_map(proteome_protein_map[sp2])
    id_map_all = {**id_map_A, **id_map_B}

    if not os.path.exists(ab_m8):
        raise FileNotFoundError(f"Missing file: {ab_m8}")
    if not os.path.exists(ba_m8):
        raise FileNotFoundError(f"Missing file: {ba_m8}")

    print(f"[INFO] Reading: {ab_m8} and {ba_m8}")
    
    # Load alignments and map foldseek IDs to full IDs
    df_ab = read_m8(ab_m8)
    df_ba = read_m8(ba_m8)
    df_ab["query"]  = df_ab["query"].map(id_map_all).fillna(df_ab["query"])
    df_ab["target"] = df_ab["target"].map(id_map_all).fillna(df_ab["target"])
    df_ba["query"]  = df_ba["query"].map(id_map_all).fillna(df_ba["query"])
    df_ba["target"] = df_ba["target"].map(id_map_all).fillna(df_ba["target"])

    df_ab = apply_fragment_filter(df_ab, lenA, lenB, cov_cutoff, over_cutoff)
    df_ba = apply_fragment_filter(df_ba, lenB, lenA, cov_cutoff, over_cutoff)
    df_ab = df_ab[df_ab["bitscore"] >= min_bitscore].copy()
    df_ba = df_ba[df_ba["bitscore"] >= min_bitscore].copy()

    # Top-k hits per query
    df_ab_topk = (
        df_ab.sort_values(["query", "evalue", "bitscore", "fident"],
                    ascending=[True, True, False, False])
        .groupby("query", as_index=False)
        .head(topk)
        .copy()
    )
    
    df_ba_topk = (
        df_ba.sort_values(["query", "evalue", "bitscore", "fident"],
                    ascending=[True, True, False, False])
        .groupby("query", as_index=False)
        .head(topk)
        .copy()
    )

    # Reciprocal pairs
    print(f"[INFO] Computing RBH for {sp1} vs {sp2}")
    df_ab_topk["pairs"] = list(map(frozenset, zip(df_ab_topk["query"], df_ab_topk["target"])))
    df_ba_topk["pairs"] = list(map(frozenset, zip(df_ba_topk["query"], df_ba_topk["target"])))
    rbh_pairs = set(df_ab_topk["pairs"]) & set(df_ba_topk["pairs"])
    print(f"[DONE] Total rbh pairs: {len(rbh_pairs)}")

    # Combined RBH dataframe
    df_rbh = pd.concat([
        df_ab_topk[df_ab_topk["pairs"].isin(rbh_pairs)],
        df_ba_topk[df_ba_topk["pairs"].isin(rbh_pairs)]
    ], ignore_index=True).drop_duplicates(subset=["pairs"])

    df_rbh = df_rbh[["query", "target", "bitscore", "fident", "evalue"]]
    df_rbh.rename(columns={"query": "pid1", "target": "pid2", "bitscore": "score"}, inplace=True)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{sp1}_vs_{sp2}@RBHtop{topk}_foldseek.csv")
        df_rbh[["pid1", "pid2", "score", "fident"]].to_csv(out_path, index=False)
        print(f"[INFO] Saved RBH: {out_path}")

    pairs = set(map(tuple, zip(df_rbh["pid1"], df_rbh["pid2"])))
    return pairs, df_rbh


def main():
    parser = argparse.ArgumentParser(description="Compute Foldseek RBH from two m8 files")
    parser.add_argument("--ab_m8", required=True, help="Alignment file for sp1 vs sp2")
    parser.add_argument("--ba_m8", required=True, help="Alignment file for sp2 vs sp1")
    parser.add_argument("--sp1", required=True, help="Proteome 1 name")
    parser.add_argument("--sp2", required=True, help="Proteome 2 name")
    parser.add_argument("--proteome_map", required=True, help="Path to proteome_protein_map.json")
    parser.add_argument("--length_map", required=True, help="Path to protein metadata SQLite DB")
    parser.add_argument("--cov_cutoff", type=float, default=0.20)
    parser.add_argument("--over_cutoff", type=float, default=0.30)
    parser.add_argument("--min_bitscore", type=float, default=40.0)
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--out_dir", default=None, help="Directory to save RBH CSV")
    args = parser.parse_args()

    pairs, _ = get_foldseek_rbh(
        ab_m8=args.ab_m8,
        ba_m8=args.ba_m8,
        sp1=args.sp1,
        sp2=args.sp2,
        proteome_map=args.proteome_map,
        length_map=args.length_map,
        cov_cutoff=args.cov_cutoff,
        over_cutoff=args.over_cutoff,
        min_bitscore=args.min_bitscore,
        topk=args.topk,
        out_dir=args.out_dir,
    )

    print(f"[INFO] Final RBH unique pairs: {len(pairs)}")


if __name__ == "__main__":
    main()

