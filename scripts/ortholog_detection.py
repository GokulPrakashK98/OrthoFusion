#!/usr/bin/env python3
import os
import json
import time
import sqlite3
import warnings
import argparse
import pandas as pd
from pathlib import Path
from joblib import load
from filter_functions import create_seed_df
from pymilvus import MilvusClient

warnings.filterwarnings("ignore")

# Internal scripts
from filter_functions import *
from milvus_functions import get_vectors
from cluster_merging import merge_overlapping_clusters



# ------------- Utility functions -------------

def open_sqlite_readonly(db_path):
    uri = f"file:{db_path}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def non_empty(df):
    return (df is not None and (len(df)) > 0)


def get_pairs_set(df):
    if non_empty(df) and ("pairs" in df.columns):
        return set(df["pairs"])
    return set()


def create_out_table(seed_df, conn):
    res = []
    proteins = set(seed_df["pid1"]).union(seed_df["pid2"])
    lengths = load_lengths_map(conn, proteins)

    for _, row in seed_df.iterrows():
        pid1, pid2 = row["pid1"], row["pid2"]
        seed_cos = row["score"]
        len_a = lengths.get(pid1, 0)
        len_b = lengths.get(pid2, 0)
        seed_pen = exp_penalize(seed_cos, len_a, len_b)
        res.append({
            "pid1": pid1,
            "pid2": pid2,
            "cos": seed_cos,
            "pen": seed_pen,
            "conf_A": 1.0,
            "conf_B": 1.0,
            "seed_A": pid1,
            "seed_B": pid2
        })
    return pd.DataFrame(res)


def preprocess_df(file_path, true_proteins=None):
    ''' Preprocess input CSV to have pairs column'''

    df = pd.read_csv(file_path)
    df.rename(columns={
        df.columns[0]: "pid1",
        df.columns[1]: "pid2",
        df.columns[2]: "score"
    }, inplace=True)

    if true_proteins is not None:
        mask = df["pid1"].isin(true_proteins) & df["pid2"].isin(true_proteins)
        df = df[mask].reset_index(drop=True)

    df["pairs"] = [tuple(sorted(p)) for p in zip(df["pid1"], df["pid2"])]
    return df


def _build_short_to_full_map(conn, species):
    """Build a mapping from any pipe-delimited sub-part of a protein ID to the
    full ID (e.g. O07835 -> sp|O07835|IORA_THEKO). Handles any header format:
    if IDs have no pipes, they map to themselves. Ambiguous sub-parts (shared
    by multiple proteins) are excluded to avoid wrong mappings."""
    rows = conn.cursor().execute(
        "SELECT protein_id FROM proteome_protein WHERE proteome_id = ?", (species,)
    ).fetchall()
    m = {}
    ambiguous = set()
    for (full_id,) in rows:
        m[full_id] = full_id
        for part in full_id.split("|"):
            if part and part != full_id:
                if part in ambiguous:
                    continue
                if part in m and m[part] != full_id:
                    del m[part]
                    ambiguous.add(part)
                else:
                    m[part] = full_id
    return m


def _remap_intra_cache(cache, id_map):
    """Re-key an intra bitscore cache from short IDs to full IDs."""
    remapped = {}
    for (a, b), score in cache.items():
        a_full = id_map.get(a, a)
        b_full = id_map.get(b, b)
        remapped[(a_full, b_full)] = score
    return remapped


# ------------- Detection functions -------------

def detect_orthologs_fseek(
        client, conn, sp1, sp2, fseek_neigh, prott5_seed, fseek_seed, intra_cache_a, 
        intra_cache_b, true_proteins=None, conf_cut_off=0.05, tau=0.70, rho=0.90, 
        alpha=5.0, enable_bestcross=False
    ):
    '''Detect orthologs for a single proteome pair using Foldseek results'''

    # Seeds from RBH@topk20
    filtered_df = preprocess_df(fseek_neigh, true_proteins)
    seeds_from_topkRBH = create_seed_df(filtered_df) if non_empty(filtered_df) else pd.DataFrame()

    # Top-1 seeds from both sources
    seeds_df_prott5 = preprocess_df(prott5_seed, true_proteins)
    seeds_df_fseek = preprocess_df(fseek_seed, true_proteins)

    if seeds_df_fseek.empty and seeds_df_prott5.empty and seeds_from_topkRBH.empty:
        return pd.DataFrame()

    # Combining fseek and topk20 seeds
    seeds_df = pd.concat((seeds_df_fseek, seeds_from_topkRBH), ignore_index=True)
    seeds_df = seeds_df.drop_duplicates(subset=["pairs"]).reset_index(drop=True)


    full_proteins = set(filtered_df["pid1"]).union(
        set(filtered_df["pid2"]), 
        set(seeds_df.get("pid1", [])) if non_empty(seeds_df) else set(), 
        set(seeds_df.get("pid2", [])) if non_empty(seeds_df) else set()
    )
    lengths = load_lengths_map(conn, full_proteins)

    # Build groups and a score lookup
    groups, scores = create_groups_with_scores(seeds_df, filtered_df)

    # Optional best-cross
    if enable_bestcross:
        best_crossA, best_crossB = compute_best_cross(filtered_df, lengths)
    else:
        best_crossA, best_crossB = None, None

    # Intra lookups from cache — remap short foldseek IDs to full IDs
    intra_dict_a = load(intra_cache_a) if intra_cache_a else {}
    intra_dict_b = load(intra_cache_b) if intra_cache_b else {}
    id_map_a = _build_short_to_full_map(conn, sp1)
    id_map_b = _build_short_to_full_map(conn, sp2)
    intra_dict_a = _remap_intra_cache(intra_dict_a, id_map_a)
    intra_dict_b = _remap_intra_cache(intra_dict_b, id_map_b)

    coreA = set(seeds_df["pid1"]) if non_empty(seeds_df) else None
    coreB = set(seeds_df["pid2"]) if non_empty(seeds_df) else None

    clusters = filter_groups_foldseek(
        groups=groups,
        lookup=scores,
        intra_dict_a=intra_dict_a,
        intra_dict_b=intra_dict_b,
        lengths=lengths,
        coreA=coreA,
        coreB=coreB,
        best_crossA=best_crossA,
        best_crossB=best_crossB, 
        tau=tau, 
        rho=rho,
        alpha=alpha
    )

    clusters = merge_overlapping_clusters(clusters)

    final_out = get_pairwise_out(
        clusters=clusters,
        conf_cut_off=conf_cut_off,
        method="fseek",
        lookup=scores,
        lengths=lengths
    )

    final_df = pairwise_df(final_out)
    prott5_seed = create_out_table(seeds_df_prott5, conn=conn)
    out_df = pd.concat([final_df, prott5_seed], ignore_index=True)
    out_df.drop_duplicates(subset=["pid1", "pid2"], inplace=True)
    out_df["method"] = "foldseek"

    return out_df


def detect_orthologs_prott5(
        client, conn, sp1, sp2, prott5_neigh, prott5_seed, fseek_seed, true_proteins=None, 
        conf_cut_off=0.05, tau=0.70, rho=0.90, alpha=5.0, enable_bestcross=False,
        collection="prott5_test"
    ):
    '''Detect orthologs for a single proteome pair using ProtT5 embeddings'''

    # Seeds from RBH@topk20
    filtered_df = preprocess_df(prott5_neigh, true_proteins)
    seeds_from_topkRBH = create_seed_df(filtered_df) if non_empty(filtered_df) else pd.DataFrame()

    # Getting seeds from both topk1 sources
    seeds_df_fseek = preprocess_df(fseek_seed, true_proteins)
    seeds_df_prott5 = preprocess_df(prott5_seed, true_proteins)

    if seeds_df_fseek.empty and seeds_df_prott5.empty and seeds_from_topkRBH.empty:
        return pd.DataFrame()

    seeds_df = pd.concat((seeds_df_fseek, seeds_df_prott5, seeds_from_topkRBH), ignore_index=True)
    seeds_df = seeds_df.drop_duplicates(subset=["pairs"]).reset_index(drop=True)

    full_proteins = set(filtered_df["pid1"]).union(
        set(filtered_df["pid2"]), 
        set(seeds_df.get("pid1", [])) if non_empty(seeds_df) else set(), 
        set(seeds_df.get("pid2", [])) if non_empty(seeds_df) else set()
    )

    emb_dict = get_vectors(client, collection, list(full_proteins))
    lengths = load_lengths_map(conn, full_proteins)

    # Build groups and a score lookup
    groups, scores = create_groups_with_scores(seeds_df, filtered_df)

    # Optional best-cross
    if enable_bestcross:
        best_crossA, best_crossB = compute_best_cross(filtered_df, lengths)
    else:
        best_crossA, best_crossB = None, None

    coreA = set(seeds_df["pid1"]) if non_empty(seeds_df) else None
    coreB = set(seeds_df["pid2"]) if non_empty(seeds_df) else None

    clusters = filter_groups_prott5(
        groups=groups, 
        emb_dict=emb_dict, 
        lengths=lengths,
        coreA=coreA, 
        coreB=coreB,
        best_crossA=best_crossA, 
        best_crossB=best_crossB, 
        tau=tau, 
        rho=rho, 
        alpha=alpha
    )

    clusters = merge_overlapping_clusters(clusters)

    final_out = get_pairwise_out(
        clusters=clusters, 
        conf_cut_off=conf_cut_off,
        method="prott5",
        emb_dict=emb_dict,
        lengths=lengths
    )

    final_df = pairwise_df(final_out)
    final_df.drop_duplicates(subset=["pid1", "pid2"], inplace=True)
    final_df["method"] = "prott5"

    return final_df


# ------------- Main function -------------

def run_ortholog_detection(
        sp1, sp2, prott5_seed, fseek_seed, prott5_neigh, fseek_neigh, mapping_db, intra_cache_a, 
        intra_cache_b, out_dir, true_proteins=None, conf_cut_off=0.05, tau=0.70, rho=0.90, alpha=5.0,
        enable_bestcross=True, milvus_host="localhost", milvus_port="19530", collection="prott5_test"
    ):

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = open_sqlite_readonly(str(mapping_db))
    client = MilvusClient(uri=f"http://{milvus_host}:{milvus_port}")

    try:
        print(f"[INFO] Detecting Foldseek orthologs for {sp1} vs {sp2}")
        pred_fseek = detect_orthologs_fseek(
            client=client,
            conn=conn,
            sp1=sp1,
            sp2=sp2,
            fseek_neigh=fseek_neigh,
            prott5_seed=prott5_seed,
            fseek_seed=fseek_seed,
            intra_cache_a=intra_cache_a,
            intra_cache_b=intra_cache_b,
            true_proteins=true_proteins,
            conf_cut_off=conf_cut_off,
            tau=tau,
            rho=rho,
            alpha=alpha,
            enable_bestcross=enable_bestcross,
        )

        print(f"[INFO] Detecting ProtT5 orthologs for {sp1} vs {sp2}")
        pred_prott5 = detect_orthologs_prott5(
            client=client,
            conn=conn,
            sp1=sp1,
            sp2=sp2,
            prott5_neigh=prott5_neigh,
            prott5_seed=prott5_seed,
            fseek_seed=fseek_seed,
            true_proteins=true_proteins,
            conf_cut_off=conf_cut_off,
            tau=tau,
            rho=rho,
            alpha=alpha,
            enable_bestcross=enable_bestcross,
            collection=collection,
        )


        fseek_set = set(map(tuple, pred_fseek[["pid1", "pid2"]].to_numpy())) if not pred_fseek.empty else set()
        prott5_set = set(map(tuple, pred_prott5[["pid1", "pid2"]].to_numpy())) if not pred_prott5.empty else set()

        union_set = fseek_set.union(prott5_set)
        intersection_set = fseek_set.intersection(prott5_set)

        pred_union = pd.DataFrame(list(union_set), columns=["pid1", "pid2"])
        pred_intersection = pd.DataFrame(list(intersection_set), columns=["pid1", "pid2"])

        # Save both union & intersection
        pred_fseek.to_csv(os.path.join(out_dir, f"{sp1}_vs_{sp2}@foldseek.csv"), index=False, sep="\t")
        pred_prott5.to_csv(os.path.join(out_dir, f"{sp1}_vs_{sp2}@prott5.csv"), index=False, sep="\t")
        pred_union.to_csv(os.path.join(out_dir, f"{sp1}_vs_{sp2}@union.csv"), index=False, sep="\t")
        pred_intersection.to_csv(os.path.join(out_dir, f"{sp1}_vs_{sp2}@intersection.csv"), index=False, sep="\t")

        print(f"[DONE] Ortholog detection finished for {sp1} vs {sp2}")

    finally:
        try:
            conn.close()
        except:
            pass
        try:
            client.close()
        except:
            pass


def main():
    parser = argparse.ArgumentParser(description="Run ortholog detection for one proteome pair")
    parser.add_argument("--sp1", required=True)
    parser.add_argument("--sp2", required=True)
    parser.add_argument("--prott5_seed", required=True)
    parser.add_argument("--fseek_seed", required=True)
    parser.add_argument("--prott5_neigh", required=True)
    parser.add_argument("--fseek_neigh", required=True)
    parser.add_argument("--mapping_db", required=True)
    parser.add_argument("--intra_cache_a", required=True)
    parser.add_argument("--intra_cache_b", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--conf_cut_off", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.70)
    parser.add_argument("--rho", type=float, default=0.90)
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--true_proteins", default=None)
    parser.add_argument("--enable_bestcross", action="store_true")
    parser.add_argument("--milvus_host", type=str, default="127.0.0.1")
    parser.add_argument("--milvus_port", type=str, default="19530")
    parser.add_argument("--collection", type=str, default="prott5_test")
    args = parser.parse_args()

    start_time = time.time()

    run_ortholog_detection(
        sp1=args.sp1,
        sp2=args.sp2,
        prott5_seed=args.prott5_seed,
        fseek_seed=args.fseek_seed,
        prott5_neigh=args.prott5_neigh,
        fseek_neigh=args.fseek_neigh,
        mapping_db=args.mapping_db,
        intra_cache_a=args.intra_cache_a,
        intra_cache_b=args.intra_cache_b,
        out_dir=args.out_dir,
        conf_cut_off=args.conf_cut_off,
        tau=args.tau,
        rho=args.rho,
        alpha=args.alpha,
        true_proteins=args.true_proteins,
        enable_bestcross=args.enable_bestcross,
        milvus_host=args.milvus_host,
        milvus_port=args.milvus_port,
        collection=args.collection
    )

    print(f"[INFO] Total runtime: {time.time() - start_time:.4f} seconds")


if __name__ == "__main__":
    main()


