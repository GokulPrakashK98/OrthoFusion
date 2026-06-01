import os
import yaml
import time
import json
import torch
import shutil
import sqlite3
import logging
from Bio import SeqIO
from pathlib import Path
from datetime import datetime
from pymilvus import MilvusClient



#  ------------------ Logger helper --------------------

def setup_logger(name, log_path=None, stage=None, debug=False, need_console_handler=True):
    """Create a logger that writes to both files and console"""
    timestamp = datetime.now().strftime("%Y%m%d_%H_%M_%S")

    if log_path:
        logfile = log_path
    else:
        log_dir = Path.cwd() / "logs"
        log_dir.mkdir(exist_ok=True)
        if stage:
            stage_dir = log_dir / f"{stage.lower()}"
            stage_dir.mkdir(exist_ok=True)
            logfile = stage_dir / f"{name.lower()}_{timestamp}.log"
        else:
            logfile = log_dir / f"{name.lower()}_{timestamp}.log"

    # configure logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.handlers.clear()

    # File handler
    file_handler = logging.FileHandler(logfile, mode="w")
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s — %(levelname)s — %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler
    if need_console_handler:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG if debug else logging.INFO)
        formatter = logging.Formatter('%(levelname)s — %(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    logger.info("=" * 50)
    logger.info(f"{name} started at {timestamp}")
    logger.info("=" * 50)

    return logger


#  ------------------ Sanity check helpers --------------------

def directory_check(path):
    if not os.path.exists(path):
        return False, f"[ERROR] Directory does not exist: {path}"
    if not os.path.isdir(path):
        return False, f"[ERROR] Path is not a directory: {path}"
    if not os.listdir(path):
        return False, f"[ERROR] Directory is empty: {path}"
    return True, f"[OK] Directory is valid: {path}"


def model_check(model_dir):
    if not os.path.exists(model_dir):
        msg = f"Given model directory does not exist locally: {model_dir}"
        return False, msg
    
    required_files = [
        "config.json", 
        "tokenizer_config.json", 
        "added_tokens.json", 
        "special_tokens_map.json", 
        "pytorch_model.bin"]
    
    missing = [f for f in required_files if not os.path.exists(os.path.join(model_dir, f))]
    if missing:
        msg = f"{model_dir} is missing required files: {', '.join(missing)}"
        return False, msg

    msg = "[OK] Model directory is valid and ready: {model_dir}"
    return True, msg


def milvus_check(host, port, retries=2, delay=1):
    uri = f"http://{host}:{port}"
    for attempt in range(1, retries+1):
        try:
            client = MilvusClient(uri=uri)
            client.list_collections()
            msg = f"[OK] Milvus connection valid: {uri}"
            return True, msg
        except Exception as e:
            error_msg = e
            time.sleep(delay)

    msg = f"[ERROR] Failed to connect to Milvus after {retries} at {uri}: {error_msg}"
    return False, msg
    

#  ------------------ Parsing helpers --------------------

def extract_protein_ids(record):
    record = record.strip()
    if "|" in record:
        parts = [p.strip() for p in record.split("|") if p.strip()]
        if len(parts) >= 2:
            return parts[1]
        else:
            parts[0]
    return record.split()[0]


def parse_ids(fasta_path):
    return [record.id for record in SeqIO.parse(fasta_path, "fasta")]


def parse_lengths(fasta_path):
    return {record.id: len(str(record.seq)) for record in SeqIO.parse(fasta_path, "fasta")}


def save_json(mappings, result_dir, filename):
    make_dirs(result_dir, "mappings")
    map_path = os.path.join(result_dir, "mappings", filename)
    with open(map_path, "w") as jfile:
        json.dump(mappings, jfile, indent=2)
    return map_path


def save_mapping_db(result_dir, protein_to_length, proteome_to_proteins):
    make_dirs(result_dir, "mappings")
    db_path = os.path.join(result_dir, "mappings", "protein_metadata.db")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS protein_length (
            protein_id TEXT PRIMARY KEY,
            length INTEGER
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS proteome_protein (
            proteome_id TEXT,
            protein_id TEXT,
            PRIMARY KEY (proteome_id, protein_id)
        )
    """)

    # Bulk insert
    cur.executemany("INSERT OR REPLACE INTO protein_length VALUES (?, ?)",
                    protein_to_length.items())
    for prot, pids in proteome_to_proteins.items():
        cur.executemany("INSERT OR REPLACE INTO proteome_protein VALUES (?, ?)",
                        [(prot, pid) for pid in pids])

    conn.commit()
    conn.close()
    return db_path


#  ------------------ Utility helpers --------------------

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def make_dirs(base_dir, stage):
    stage_dir = os.path.join(base_dir, stage)
    os.makedirs(stage_dir, exist_ok=True)
    return stage_dir


def is_gpu_available():
    try:
        return torch.cuda.is_available()
    except Exception as e:
        return False
    

def log_message(message, logger=None, level="INFO"):
    if logger is not None:
        logger.info(f"[{level}] {message}")
    else:
        print(f"[{level} {message}]")


def cleanup_tmp_dirs(tmp_dirs):
    for tmp_dir in tmp_dirs:
        if tmp_dir and os.path.exists(tmp_dir):
            try:
                shutil.rmtree(tmp_dir)
                return True, f"[INFO] Removed temporary directories"
            except Exception as e:
                return False, f"[ERROR] Failed to remove temporary directories: {e}"

