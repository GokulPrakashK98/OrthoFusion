import os
import sys
import time
import subprocess
from pathlib import Path


# Internal scripts
from scripts.upload_embeddings import create_milvus_db
from scripts.utils import setup_logger, load_config, make_dirs
from scripts.utils import model_check, save_json, save_mapping_db
from scripts.utils import parse_ids, parse_lengths, directory_check
from scripts.utils import milvus_check, is_gpu_available
from scripts.ortholog_detection import run_ortholog_detection



def main():
    # Load logger and config
    start_time = time.time()
    logger = setup_logger(name="OrthoFusion", debug=False)
    cfg = load_config()


    # ------------ GPU check ---------------------
    gpu_status = is_gpu_available()
    if gpu_status and not cfg.get("use_gpu", False):
        cfg["use_gpu"] = True
        logger.info(f"[INFO] GPU detected: overriding config['use_gpu'] = True")
    elif not gpu_status and cfg.get("use_gpu", False):
        cfg["use_gpu"] = False
        logger.info(f"[INFO] No GPU detected: overriding config['use_gpu'] = False")


    # ------------ Sanity checks -----------------
    logger.info(f"[PROCESS] (1/8): Starting sanity checks")
    input_dir = cfg["input_dir"]

    status, msg = directory_check(input_dir)
    if not status:
        logger.error(f"[ERROR] {msg}")
        sys.exit(1)

    status, msg = model_check(cfg["protT5_dir"])
    if not status:
        logger.error(f"[ERROR] {msg}")
        sys.exit(1)

    host, port = cfg["milvus_host"], cfg["milvus_port"]
    status, msg = milvus_check(host=host, port=port)
    if not status:
        logger.error(f"[ERROR] {msg}")
        sys.exit(1)

    logger.info(f"[INFO] Loading fasta files")
    fasta_files = sorted([f for f in os.listdir(input_dir) if f.endswith(".fasta")])
    if len(fasta_files) < 2:
        logger.error(f"OrthoFusion requires at least 2 FASTA files")
        sys.exit(1)
    logger.info(f"[INFO] Loaded {len(fasta_files)} FASTA files from input directory")

    # Create output directories
    for d in [
        cfg["embedding_dir"], 
        cfg["foldseekdb_dir"],
        cfg["foldseekalign_dir"],
        cfg["results_dir"],
        cfg["logs_dir"],
        cfg["tmp_dir"]
        ]:
        os.makedirs(d, exist_ok=True)
    logger.info("[DONE] Sanity check passed\n")


    # ---------------------------------------------------------------
    #                Generate embeddings using ProtT5 
    # ---------------------------------------------------------------

    start_time_prott5 = time.time()
    logger.info(f"[PROCESS] (2/8): Start creating embeddings using ProtT5")
    embed_log_dir = make_dirs(cfg["logs_dir"], "embeddings")

    proteome_to_proteins = {}
    proteins_to_length = {}

    for fasta in fasta_files:
        proteome = os.path.splitext(fasta)[0].split("_")[0]
        fasta_path = os.path.join(input_dir, fasta)
        h5_path = os.path.join(cfg["embedding_dir"], f"{proteome}.h5")

        # Extract protein mapping and lengths
        pids = parse_ids(fasta_path)
        lengths = parse_lengths(fasta_path)
        proteome_to_proteins[proteome] = pids
        proteins_to_length.update(lengths)

        if os.path.exists(h5_path):
            logger.info(f"[SKIP] Embeddings already exist for {proteome}")
            continue
        
    #     logger.info(f"[INFO] Generating embeddings for {proteome} {len(pids)} sequences using ProtT5")
    #     cmd = [
    #         "python", "scripts/generate_protT5_embeddings.py",
    #         "--fasta", fasta_path,
    #         "--h5", h5_path,
    #         "--model_dir", cfg["protT5_dir"]
    #     ]

    #     proteome_log = os.path.join(embed_log_dir, f"{proteome}.log")
    #     with open(proteome_log, "w") as plog:

    #         try:
    #             subprocess.run(cmd, check=True, stdout=plog, stderr=plog)
    #             logger.info(f"[DONE] {proteome} embeddings saved to {h5_path}")
    #         except subprocess.CalledProcessError as e:
    #             logger.error(f"[ERROR] Embedding generation failed for {proteome}: {e}")
    #             logger.error(f"[INFO] Check detailed log: {proteome_log}")
    
    # logger.info(f"[DONE] Embeddings generated for the given FASTA files")

    # # Save mappings
    proteome_mapping_path = save_json(proteome_to_proteins, cfg["results_dir"], "proteome_protein_map.json")
    length_mapping_path = save_json(proteins_to_length, cfg["results_dir"], "protein_length_map.json")
    mapping_db_path = save_mapping_db(cfg["results_dir"], proteins_to_length, proteome_to_proteins)

    logger.info(f"[INFO] Proteome <-> Protein mapping file saved: {proteome_mapping_path}")
    logger.info(f"[INFO] Protein <-> Length mapping file saved: {length_mapping_path}")
    logger.info(f"[INFO] Protein metadata DB saved: {mapping_db_path}")
    logger.info(f"Embedding generation run-time: {time.time() - start_time_prott5:2f} seconds\n")


    # ---------------------------------------------------------------
    #                Uploading embeddings to Milvus 
    # ---------------------------------------------------------------

    start_time_milvus = time.time()
    logger.info(f"[PROCESS] (3/8): Starting uploading embedding to Milvus")
    milvus_log_dir = make_dirs(cfg["logs_dir"], "milvus")
    try:
        collection, model = cfg["collection"], cfg["model"]
    #    status, msg = create_milvus_db(
    #        embeddings_dir=cfg["embedding_dir"], 
    #        log_dir=milvus_log_dir, 
    #        metadata_file=None,
    #        host=host,
    #        port=port,
    #        init_milvusdb=cfg.get("init_milvusdb", False),
    #        collection=collection,
    #        model=model
    #    )
        
    #    logger.info(msg)
    #    logger.info(f"Milvus upload run-time: {time.time() - start_time_milvus:2f} seconds\n")
    except Exception as e:
        logger.info(f"[ERROR] Failed to upload embeddings to Milvus")
        logger.error(f"[INFO] Check detailed log: {milvus_log_dir}")
        sys.exit(1)
    

    # ---------------------------------------------------------------
    #               Creating Foldseek DBs
    # ---------------------------------------------------------------

#    start_time_fseekdb = time.time()
#    logger.info(f"[PROCESS] (4/8): Starting Foldseek DB creation")
#    fseekdb_log_dir =  make_dirs(cfg["logs_dir"], "foldseekdb")
#    fseek_out_dir = cfg["foldseekdb_dir"]
#
#    for fasta in fasta_files:
#        proteome = os.path.splitext(fasta)[0].split("_")[0]
#        fasta_path = os.path.join(input_dir, fasta)
#        logger.info(f"[INFO] Creating Foldseek DB for {proteome}")
#
#        cmd = [
#            "python", "scripts/foldseek_createdb.py",
#            fasta_path,
#            "--out_dir", fseek_out_dir,
#            "--model", cfg["foldseek_model"],
#            "--threads", str(cfg["num_threads"]),
#            "--log_dir", fseekdb_log_dir,
#        ]
#
#        if cfg.get("use_gpu", False):
#            cmd.append("--gpu")
#
#        try:
 #           subprocess.run(cmd, check=True)
 #       except Exception as e:
 #           logger.error(f"[ERROR] Foldseek creation failed for {proteome}: {e}")
 #           logger.error(f"[INFO] Check detailed log: {fseekdb_log_dir}")
#           sys.exit(1)
#
#    logger.info(f"[DONE] Foldseek DB creation completed")
#    logger.info(f"[INFO] Foldseek DBs saved: {fseek_out_dir}")
#    logger.info(f"[INFO] Foldseek DB logs saved: {fseekdb_log_dir}")
#    logger.info(f"Foldseek DB generation run-time: {time.time() - start_time_fseekdb:2f} seconds\n")
    

    # ---------------------------------------------------------------
    #               Foldseek Alignment (inter & intra)
    # ---------------------------------------------------------------

    start_time_fseekalign = time.time()
    logger.info(f"[PROCESS] (5/8): Starting Foldseek Alignment")

    fseek_align_log_dir =  make_dirs(cfg["logs_dir"], "foldseek_align")
    fseek_align_dir = cfg["foldseekalign_dir"]
    fseekdb_dir = cfg["foldseekdb_dir"]
    tmp_dir = make_dirs(cfg["tmp_dir"], "foldseek_align")

    cmd = [
        "python", "scripts/foldseek_alignment.py", 
        "--foldseekdb_dir", fseekdb_dir,
        "--results_dir", fseek_align_dir,
        "--tmp_dir", str(tmp_dir),
        "--log_dir", str(fseek_align_log_dir),
        "--threads", str(cfg["num_threads"])
    ]

    if cfg.get("use_gpu", False):
        cmd.append("--gpu")

    try:
        # subprocess.run(cmd, check=True)
        print("skipping")
    except Exception as e:
        logger.error(f"[ERROR] Foldseek alignments failed {proteome}: {e}")
        logger.error(f"[INFO] Check detailed log: {fseek_align_log_dir}")
        sys.exit(1)
    
    logger.info(f"[DONE] Foldseek Alignment completed")
    logger.info(f"[INFO] Foldseek Alignment results saved: {fseek_align_dir}")
    logger.info(f"[INFO] Foldseek Alignment logs saved: {fseek_align_log_dir}")
    logger.info(f"Foldseek alignment run-time: {time.time() - start_time_fseekalign:2f} seconds\n")


    # ---------------------------------------------------------------
    #        Reciprocal Best Hits (Embeddings)
    # ---------------------------------------------------------------

    start_time_emb_rbh = time.time()
    logger.info(f"[PROCESS] (6/8): Starting Embedding-based RBH computation")

    rbh_log_dir = make_dirs(cfg["logs_dir"], "rbh_embeddings")
    rbh_out_dir = make_dirs(cfg["results_dir"], "rbh_embeddings")
    processes = max(1, int(cfg["num_threads"]) - 1)

    # ---------------- Seed orthologs ----------------
    seed = cfg["seed_topk"]
    cmd_seed = [
        "python", "scripts/run_embedding_rbh.py",
        "--protein_id_path", proteome_mapping_path,
        "--out_dir", rbh_out_dir,
        "--log_dir", rbh_log_dir,
        "--top_k", str(seed),
        "--collection", str(collection),
        "--host", str(host),
        "--port", str(port),
        "--processes", str(processes)
    ]

    try:
        subprocess.run(cmd_seed, check=True)
    except Exception as e:
        logger.error(f"[ERROR] Embedding-based seed RBH failed : {e}")
        logger.error(f"[INFO] Check detailed log: {rbh_log_dir}")
        sys.exit(1)

    # ---------------- Local neighborhood ----------------
    neighborhood = cfg["neighborhood_topk"]
    cmd_neighborhood = [
        "python", "scripts/run_embedding_rbh.py",
        "--protein_id_path", proteome_mapping_path,
        "--out_dir", rbh_out_dir,
        "--log_dir", rbh_log_dir,
        "--top_k", str(neighborhood),
        "--collection", str(collection),
        "--host", str(host),
        "--port", str(port),
        "--processes", str(processes)
    ]

    try:
        subprocess.run(cmd_neighborhood, check=True)
    except Exception as e:
        logger.error(f"[ERROR] Embedding-based neighborhood RBH failed : {e}")
        logger.error(f"[INFO] Check detailed log: {rbh_log_dir}")
        sys.exit(1)

    logger.info(f"[DONE] Embedding-based RBH computation completed")
    logger.info(f"[INFO] Seed RBH results saved: {rbh_out_dir}")
    logger.info(f"[INFO] Neighborhood RBH results saved: {rbh_out_dir}")
    logger.info(f"[INFO] Embedding-based RBH logs saved: {rbh_log_dir}")
    logger.info(f"Embedding-based RBH run-time: {time.time() - start_time_emb_rbh:2f} seconds\n")


    # ---------------------------------------------------------------
    #        Reciprocal Best Hits (Foldseek)
    # ---------------------------------------------------------------

    start_time_fseek_rbh = time.time()
    logger.info(f"[PROCESS] (7/8): Starting Foldseek-based RBH computation")

    fseek_rbh_log_dir = make_dirs(cfg["logs_dir"], "rbh_foldseek")
    fseek_rbh_out_dir = make_dirs(cfg["results_dir"], "rbh_foldseek")
    fseek_inter_align_dir = Path(fseek_align_dir) / "inter_alignment"
    coverage_cutoff = cfg["coverage_cutoff"]
    overlap_cutoff = cfg["overlap_cutoff"]
    min_bitscore = cfg["min_bitscore"]

    # ---------------- Seed orthologs ----------------
    cmd_seed = [
        "python", "scripts/run_foldseek_rbh.py",
        "--proteome_map", proteome_mapping_path,
        "--length_map", mapping_db_path,
        "--result_dir", str(fseek_inter_align_dir),
        "--out_dir", fseek_rbh_out_dir,
        "--log_dir", fseek_rbh_log_dir,
        "--cov_cutoff", str(coverage_cutoff),
        "--over_cutoff", str(overlap_cutoff),
        "--min_bitscore", str(min_bitscore),
        "--top_k", str(seed),
        "--processes", str(processes)
    ]

    try:
        subprocess.run(cmd_seed, check=True)
    except Exception as e:
        logger.error(f"[ERROR] Foldseek-based seed RBH failed : {e}")
        logger.error(f"[INFO] Check detailed log: {fseek_rbh_log_dir}")
        sys.exit(1)

    # ---------------- Local neighborhood ----------------
    cmd_seed = [
        "python", "scripts/run_foldseek_rbh.py",
        "--proteome_map", proteome_mapping_path,
        "--length_map", mapping_db_path,
        "--result_dir", str(fseek_inter_align_dir),
        "--out_dir", fseek_rbh_out_dir,
        "--log_dir", fseek_rbh_log_dir,
        "--cov_cutoff", str(coverage_cutoff),
        "--over_cutoff", str(overlap_cutoff),
        "--min_bitscore", str(min_bitscore),
        "--top_k", str(neighborhood),
        "--processes", str(processes)
    ]

    try:
        subprocess.run(cmd_seed, check=True)
    except Exception as e:
        logger.error(f"[ERROR] Foldseek-based neighborhood RBH failed : {e}")
        logger.error(f"[INFO] Check detailed log: {fseek_rbh_log_dir}")
        sys.exit(1)

    logger.info(f"[DONE] Foldseek-based RBH computation completed")
    logger.info(f"[INFO] Seed RBH results saved: {fseek_rbh_out_dir}")
    logger.info(f"[INFO] Neighborhood RBH results saved: {fseek_rbh_out_dir}")
    logger.info(f"[INFO] Foldseek-based RBH logs saved: {fseek_rbh_log_dir}")
    logger.info(f"Foldseek-based RBH run-time: {time.time() - start_time_fseek_rbh:2f} seconds\n")


    # ---------------------------------------------------------------
    #        In-paralog Assignment (ProtT5 & Foldseek)
    # ---------------------------------------------------------------

    start_time_in = time.time()
    logger.info(f"[PROCESS] (8/8): Starting In-Paralog Assignment workflow")
    final_out_dir = make_dirs(cfg["results_dir"], "final_results")

    fseek_seeds = Path(fseek_rbh_out_dir) / "topk_1"
    fseek_neigh = Path(fseek_rbh_out_dir) / f"topk_{neighborhood}"
    fseek_intra = Path(fseek_align_dir) / "intra_alignment"
    prott5_seeds = Path(rbh_out_dir) / "topk_1"
    prott5_neigh = Path(rbh_out_dir) / f"topk_{neighborhood}"

    try:
        run_ortholog_detection(
            proteome_map=proteome_mapping_path,
            prott5_seeds=prott5_seeds,
            prott5_neigh=prott5_neigh,
            fseek_seeds=fseek_seeds,
            fseek_neigh=fseek_neigh,
            fseek_intra=fseek_intra,
            mapping_db=mapping_db_path,
            out_dir=final_out_dir,
            conf_cut_off=cfg.get("confidence_cutoff", 0.05),
            tau=cfg.get("tau_threshold", 0.70),
            rho=cfg.get("rho_threshold", 0.90),
            alpha=cfg.get("alpha_strength", 5.0),
            topk=cfg.get("neighborhood_topk", 20),
            num_workers=cfg.get("num_threads", 8),
            chunk_size=cfg.get("max_task_per_worker", 10),
            enable_bestcross=cfg.get("enable_bestcross", True),
            milvus_host=host,
            milvus_port=port,
            logger=logger
        )

        logger.info(f"[DONE] Ortholog detection and in-paralog assignment completed successfully")
        logger.info(f"[INFO] Final ortholog pairs saved: {final_out_dir}")
    except Exception as e:
        logger.error(f"[ERROR] Ortholog pipeline failed during in-paralog assignment: {e}")
        sys.exit(1)
    logger.info(f"In-paralog assignment & final aggregation run-time: {time.time() - start_time_in:2f} seconds\n")


    logger.info("=" * 50)
    logger.info(f"[DONE] OrthoFusion successfully executed!!")
    logger.info("=" * 50)
    logger.info(f"[TIME] OrthoFusion runtime: {time.time() - start_time:.3f} seconds")



if __name__ == "__main__":
    main()

