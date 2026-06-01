import os
import sys
import shutil
import argparse
import subprocess
from tqdm import tqdm
from pathlib import Path
from itertools import product


# Internal scripts
from foldseek_createdb import run_cmd



def get_db_path(db_dir, proteome, gpu=False):
    db_dir = Path(db_dir)
    base_db = db_dir / proteome / proteome
    padded_db = db_dir / f"{proteome}_ss_padded" / proteome
    if gpu and padded_db.exists():
        return padded_db
    elif base_db.exists():
        return base_db
    else:
        raise FileNotFoundError(f"No valid Foldseek DB found for {proteome}")


def run_foldseek_alignment(foldseekdb_dir, results_dir, tmp_dir, threads=8, log_dir=None, gpu=False):
    """Run all pairwise foldseek alignments (Inter & Intra)"""
    foldseekdb_dir = Path(foldseekdb_dir)
    results_dir = Path(results_dir)
    tmp_dir = Path(tmp_dir)
    log_dir = Path(log_dir)

    # Create subfolders
    intra_dir = results_dir / "intra_alignment"
    inter_dir = results_dir / "inter_alignment"
    intra_dir.mkdir(parents=True, exist_ok=True)
    inter_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    foldseek_dbs = sorted([
        db for db in foldseekdb_dir.iterdir() 
        if db.is_dir() and not db.name.endswith("_ss_padded")
        ])
    # print(f"[INFO] Found {len(foldseek_dbs)} proteome DBs")

    if not foldseek_dbs:
        print(f"[ERROR] No Foldseek databases found")
        sys.exit(1)

    for dbA, dbB in tqdm(product(foldseek_dbs, foldseek_dbs), desc="Foldseek Alignment"):
        a_name, b_name = dbA.name, dbB.name
        is_intra = a_name == b_name
        out_dir = intra_dir if is_intra else inter_dir
        out_path = out_dir / f"{a_name}_vs_{b_name}.m8"

        if out_path.exists():
            print(f"[SKIP] Alignment already exists: {out_path}")
            continue
        
        # Use seperate tmp dir for each alignment
        pair_tmp = tmp_dir / f"{a_name}_vs_{b_name}"
        pair_tmp.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{a_name}_vs_{b_name}.log" if log_dir else None

        try:
            dbA_path = get_db_path(foldseekdb_dir, a_name, gpu=gpu)
            dbB_path = get_db_path(foldseekdb_dir, b_name, gpu=gpu)
        except FileNotFoundError as e:
            print(f"[WARN] Skipping {a_name} vs {b_name}: {e}")
            continue
        
        # Foldseek easy-search workflow
        cmd_easy_seacrh = [
            "foldseek", "easy-search",
            str(dbA_path), str(dbB_path),
            str(out_path), str(pair_tmp),
            "--threads", str(threads)
        ]

        if gpu:
            cmd_easy_seacrh += ["--gpu", "1"]

        try:
            run_cmd(cmd_easy_seacrh, log_file=log_file)
        except Exception as e:
            print(f"[ERROR] Foldseek alignment failed for {a_name} vs {b_name}: {e}")
            if log_file:
                print(f"[INFO] See log: {log_file}")
        finally:
            if pair_tmp.exists():
                shutil.rmtree(pair_tmp, ignore_errors=True)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Foldseek alignments (intra + inter).")
    parser.add_argument("--foldseekdb_dir", help="Directory containing per proteome Foldseek DBs")
    parser.add_argument("--results_dir", required=True, help="Output directory for Foldseek alignments")
    parser.add_argument("--tmp_dir", required=True, help="Temporary directory for intermediate files")
    parser.add_argument("--log_dir", required=True, help="Log directory for alignment log files")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gpu", action="store_true", help="Enable GPU mode")
    args = parser.parse_args()

    run_foldseek_alignment(
        foldseekdb_dir=args.foldseekdb_dir,
        results_dir=args.results_dir,
        tmp_dir=args.tmp_dir,
        threads=args.threads,
        log_dir=args.log_dir,
        gpu=args.gpu
    )

