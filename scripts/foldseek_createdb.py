#!/usr/bin/env python3
import sys
import argparse
import subprocess
from pathlib import Path


def run_cmd(
    cmd, log_file=None
):
    if log_file:
        with open(log_file, "a") as log:
            result = subprocess.run(cmd, stdout=log, stderr=log)
    else:
        result = subprocess.run(cmd)

    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def create_foldseek_db(
    fasta_path, output_dir, model_path, 
    threads=8, gpu=False, log_dir=None
):
    '''Create Foldseek DB and padded DB for a given FASTA file.'''

    fasta_path = Path(fasta_path)
    base = fasta_path.stem

    base_db_dir = Path(output_dir) / base
    base_db_dir.mkdir(parents=True, exist_ok=True)

    base_db = base_db_dir / base
    padded_db = base_db_dir / f"{base}_padded"

    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_file = Path(log_dir) / f"{base}_foldseek.log"
    else:
        log_file = None
    
    # Skip if already exists
    if (
        base_db.with_suffix(".dbtype").exists() and 
        padded_db.with_suffix(".dbtype").exists()
    ):
        print(f"[SKIP] Foldseek DB and padded DB already exist for {base}")
        return base_db
    
    # Create DB
    cmd_createdb = [
        "foldseek", "createdb",
        str(fasta_path),
        str(base_db),
        "--prostt5-model", str(model_path),
        "--threads", str(threads)
    ]
    if gpu:
        cmd_createdb += ["--gpu", "1"]

    # Create padded DB
    cmd_padded = [
        "foldseek", "makepaddedseqdb",
        str(base_db),
        str(padded_db)
    ]

    try:
        run_cmd(cmd_createdb, log_file)
        run_cmd(cmd_padded, log_file)
    except Exception as e:
        print(f"[ERROR] Foldseek DB creation failed for {base}: {e}")
        if log_file:
            print(f"[INFO] See log: {log_file}")
        raise

    return base_db



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create Foldseek database for FASTA input.")
    parser.add_argument("fasta", help="Path to input FASTA file")
    parser.add_argument("--out_dir", required=True, help="Output directory for Foldseek DB")
    parser.add_argument("--log_dir", default=None, help="Optional log directory")
    parser.add_argument("--model", required=True, help="Path to ProstT5 model")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gpu", action="store_true", help="Enable GPU mode")
    args = parser.parse_args()

    try:
        create_foldseek_db(
            fasta_path=args.fasta,
            output_dir=args.out_dir,
            model_path=args.model,
            threads=args.threads,
            log_dir=args.log_dir,
            gpu=args.gpu
        )
    except Exception as e:
        print(f"[ERROR] Foldseek DB creation failed: {e}")
        sys.exit(1)
    
