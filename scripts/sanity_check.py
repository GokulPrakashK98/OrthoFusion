#!/usr/bin/env python3
import os
import sys
import argparse

from utils import (
    directory_check, model_check, milvus_check,
    parse_ids, parse_lengths, save_json, save_mapping_db
)


def main():
    parser = argparse.ArgumentParser(description="Run OrthoFusion sanity checks")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--protT5_dir", required=True)
    parser.add_argument("--milvus_host", required=True)
    parser.add_argument("--milvus_port", required=True)
    parser.add_argument("--embedding_dir", required=True)
    parser.add_argument("--foldseekdb_dir", required=True)
    parser.add_argument("--foldseekalign_dir", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--done_file", default="sanity_check.done")
    args = parser.parse_args()

    print("[PROCESS] Starting sanity checks")

    
    # Input directory check 
    status, msg = directory_check(args.input_dir)
    if not status:
        print(f"[ERROR] {msg}", file=sys.stderr)
        sys.exit(1)
    print(msg)

    # Model check 
    status, msg = model_check(args.protT5_dir)
    if not status:
        print(f"[ERROR] {msg}", file=sys.stderr)
        sys.exit(1)
    print(msg)

    # Milvus check 
    status, msg = milvus_check(host=args.milvus_host, port=args.milvus_port)
    if not status:
        print(f"[ERROR] {msg}", file=sys.stderr)
        sys.exit(1)
    print(msg)

    # FASTA files check 
    fasta_files = sorted(
        f for f in os.listdir(args.input_dir)
        if f.endswith(".fasta")
    )
    if len(fasta_files) < 2:
        print("[ERROR] OrthoFusion requires at least 2 FASTA files", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Loaded {len(fasta_files)} FASTA files from input directory")

    # Create required directories 
    for d in [
        args.embedding_dir,
        args.foldseekdb_dir,
        args.foldseekalign_dir,
        args.results_dir
    ]:
        os.makedirs(d, exist_ok=True)

    # Creating mapping files
    proteome_to_proteins = {}
    proteins_to_length = {}

    for fasta in fasta_files:
        proteome = os.path.splitext(fasta)[0]
        fasta_path = os.path.join(args.input_dir, fasta)

        pids = parse_ids(fasta_path)
        lengths = parse_lengths(fasta_path)
        proteome_to_proteins[proteome] = pids
        proteins_to_length.update(lengths)

    proteome_mapping_path = save_json(proteome_to_proteins, args.results_dir, "proteome_protein_map.json")
    length_mapping_path = save_json(proteins_to_length, args.results_dir, "protein_length_map.json")
    mapping_db_path = save_mapping_db(args.results_dir, proteins_to_length, proteome_to_proteins)

    print(f"[INFO] Proteome <-> Protein mapping file saved: {proteome_mapping_path}")
    print(f"[INFO] Protein <-> Length mapping file saved: {length_mapping_path}")
    print(f"[INFO] Protein metadata DB saved: {mapping_db_path}")

    with open(args.done_file, "w") as f:
        f.write("ok\n")
    print("[DONE] Sanity check passed")


if __name__ == "__main__":
    main()

    