import os
import time
import json
import argparse
from pathlib import Path
from multiprocessing import Pool
from itertools import combinations

# Internal scripts
from utils import setup_logger
from foldseek_rbh import get_foldseek_rbh


def worker_foldseek_rbh(pair_args):
    """Worker function to compute RBH for a single proteome pair."""
    pair, proteome_map, length_map, result_dir, out_dir, log_dir, params = pair_args
    proteome_A, proteome_B = pair

    log_dir = Path(log_dir) / f"topk{params['top_k']}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{proteome_A}_{proteome_B}_foldseek_rbh.log"

    logger = setup_logger(
        name=f"{proteome_A}_{proteome_B}",
        log_path=str(log_path),
        need_console_handler=False
    )

    logger.info(f"[INFO] Running Foldseek RBH for: {proteome_A} vs {proteome_B}")
    logger.info(f"[INFO] Parameters: TopK={params['top_k']}, MinBitscore={params['min_bitscore']}")

    try:
        pairs, _ = get_foldseek_rbh(
            result_dir=result_dir,
            sp1=proteome_A,
            sp2=proteome_B,
            proteome_map=proteome_map,
            length_map=length_map,
            cov_cutoff=params["cov_cutoff"],
            over_cutoff=params["over_cutoff"],
            min_bitscore=params["min_bitscore"],
            top_k=params["top_k"],
            out_dir=out_dir,
            logger=logger
        )
        logger.info(f"[DONE] RBH found for {proteome_A} vs {proteome_B}: {len(pairs)} pairs")
        return (proteome_A, proteome_B, len(pairs))
    except Exception as e:
        logger.error(f"[ERROR] Foldseek RBH failed for {proteome_A} vs {proteome_B}: {e}")
        return None


def main(proteome_map, length_map, result_dir, out_dir, log_dir,
         cov_cutoff=0.20, over_cutoff=0.30, min_bitscore=40.0, top_k=1, processes=8):
    """Run Foldseek RBH across all proteome pairs"""

    out_dir = Path(out_dir) / f"topk_{top_k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Read proteome map
    with open(proteome_map, "r") as f:
        proteome_dict = json.load(f)
    proteome_ids = list(proteome_dict.keys())
    proteome_pairs = list(combinations(proteome_ids, 2))

    params = dict(cov_cutoff=cov_cutoff, over_cutoff=over_cutoff,
                  min_bitscore=min_bitscore, top_k=top_k)

    arg_lst = [
        (pair, proteome_map, length_map, result_dir, out_dir, log_dir, params)
        for pair in proteome_pairs
    ]

    with Pool(
        processes=processes, 
        maxtasksperchild=100
    ) as pool:
        pool.map(worker_foldseek_rbh, arg_lst)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Foldseek-based RBH across all proteome pairs")
    parser.add_argument("--proteome_map", type=str, required=True, help="Path to proteome-protein mapping JSON")
    parser.add_argument("--length_map", type=str, required=True, help="SQLite DB file with protein lengths/sequences")
    parser.add_argument("--result_dir", type=str, required=True, help="Directory containing Foldseek .m8 results")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for RBH results")
    parser.add_argument("--log_dir", type=str, required=True, help="Log directory")
    parser.add_argument("--cov_cutoff", type=float, default=0.20, help="Coverage cutoff")
    parser.add_argument("--over_cutoff", type=float, default=0.30, help="Overlap cutoff")
    parser.add_argument("--min_bitscore", type=float, default=40.0, help="Minimum bitscore cutoff")
    parser.add_argument("--top_k", type=int, default=1, help="Top-k hits to consider")
    parser.add_argument("--processes", type=int, default=8, help="Number of worker processes")
    args = parser.parse_args()

    main(
        proteome_map=args.proteome_map,
        length_map=args.length_map,
        result_dir=args.result_dir,
        out_dir=args.out_dir,
        log_dir=args.log_dir,
        cov_cutoff=args.cov_cutoff,
        over_cutoff=args.over_cutoff,
        min_bitscore=args.min_bitscore,
        top_k=args.top_k,
        processes=args.processes
    )
