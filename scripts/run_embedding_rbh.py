import os
import time
import json
import logging
import argparse
from pathlib import Path
from multiprocessing import Pool
from itertools import combinations


# Internal scripts
from utils import setup_logger
from embeddings_rbh import milvus_connect_and_load, get_rbhs


# Global Milvus client
milvus_client = None


def init_milvus(host, port, collection, load=True):
    """Initializer for each worker process"""
    global milvus_client
    milvus_client = milvus_connect_and_load(
        host=host,
        port=port,
        collection=collection,
        load=load
    )


def worker_get_rbhs(pair_args):
    """Worker function to compute RBH for a single proteome pair"""
    global milvus_client
    pair, protein_id_path, collection, top_k, out_dir, log_dir = pair_args
    proteome_A, proteome_B = pair

    log_dir = Path(log_dir) / f"topk{top_k}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{proteome_A}_{proteome_B}_rbh.log"

    logger = setup_logger(
        name=f"{proteome_A}_{proteome_B}", 
        log_path=str(log_path),
        need_console_handler=False
    )
    logger.info(f"[INFO] Running embedding RBH at Top-k {top_k} for pair: {proteome_A} vs {proteome_B}")
    logger.info(f"[INFO] Using Milvus Collection: {collection}")

    try:
        result = get_rbhs(
            client=milvus_client, 
            proteome_pair=pair, 
            protein_mapping_path=protein_id_path, 
            collection=collection, 
            top_k=top_k, 
            out_dir=out_dir, 
            logger=logger
        )
        logger.info(f"[DONE] Finished RBH for pair: {proteome_A} vs {proteome_B}")
        return result
    except Exception as e:
        logger.error(f"[ERROR] RBH failed for {proteome_A} vs {proteome_B}: {e}")
        return None


def main(protein_id_path, out_dir, log_dir, top_k=1, collection="prost", 
         host="localhost", port="19530", processes=8):
    """Running embedding-based RBH across all proteome pairs"""

    out_dir = Path(out_dir) / f"topk_{top_k}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read proteome map
    with open(protein_id_path, "r") as f:
        proteome_dict = json.load(f)
    proteome_ids = list(proteome_dict.keys())
    proteome_pairs = list(combinations(proteome_ids, 2))

    arg_lst = [
        (pair, protein_id_path, collection, top_k, out_dir, log_dir) 
        for pair in proteome_pairs
    ]

    with Pool(
        processes=processes, 
        initializer=init_milvus, 
        initargs=(host, port, collection), 
        maxtasksperchild=100
    ) as pool:
        pool.map(worker_get_rbhs, arg_lst)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run embedding-based RBH across all proteome pairs using Milvus")
    parser.add_argument("--protein_id_path", type=str, required=True, help="Path to proteome-protein mapping file")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save RBH results")
    parser.add_argument("--log_dir", type=str, required=True, help="Directory to save per -pair RBH log")
    parser.add_argument("--top_k", type=int, default=1, help="Top-k value for RBH")
    parser.add_argument("--collection",  type=str, default="prost", help="Collection name in Milvus")
    parser.add_argument("--host",  type=str, default="127.0.0.1", help="Milvus host")
    parser.add_argument("--port",  type=str, default="19530", help="Milvus port")
    parser.add_argument("--processes",  type=int, default=2, help="Number of parallel workers")
    args = parser.parse_args()

    main(
        protein_id_path=args.protein_id_path, 
        out_dir=args.out_dir,
        log_dir=args.log_dir,
        top_k=args.top_k,
        collection=args.collection,
        host=args.host,
        port=args.port,
        processes=args.processes
    )

