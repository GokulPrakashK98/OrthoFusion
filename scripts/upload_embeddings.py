import os
import sys
import argparse
import subprocess
import pandas as pd
from tqdm import tqdm
from pymilvus import MilvusClient


def get_species_name(proteome_id, metadata_path):
    df_stats = pd.read_csv(metadata_path)
    try:
        species_name = df_stats[df_stats['Proteome_ID']==proteome_id]["Species_Name"].values[0]
        return species_name
    except Exception as e:
        print(f"Error occured: {e}")
        return None


def create_milvus_db(
        embeddings_dir, log_dir, host, port, init_milvusdb=False, 
        metadata_file=None, collection="prott5_test", model="protT5"
    ):
    os.makedirs(log_dir, exist_ok=True)

    # ----------- Check if collection exists -----------
    client = MilvusClient(host=host, port=port)
    existing_collections = [item.lower() for item in client.list_collections()]

    if collection.lower() in existing_collections:
        entity_count = client.get_collection_stats(collection)["row_count"]
        print(f"[INFO] Collection {collection} already exists with {entity_count} embeddings")

        if not init_milvusdb:
            msg = f"[SKIP] Embeddings already uploaded to Milvus. Skipping upload step."
            return False, msg
        elif init_milvusdb:
            print(f"Overwriting {collection} in Milvus from scratch")
            client.drop_collection(collection)


    if os.path.isdir(embeddings_dir):
        embedding_files = [item for item in os.listdir(embeddings_dir)
                            if item.endswith(".h5")]
    else:
        print(f"Not a valid embedding directory.")
        sys.exit(1)
    
    # ----------- Processing file uploads -----------
    for file in tqdm(embedding_files, desc="Uploading H5 files"):
        # print(f"[INFO] Working on: {file}")
        file_path = os.path.join(embeddings_dir, file)
        base_name = os.path.splitext(os.path.basename(file))[0]

        # Extract organism info
        if metadata_file:
            organism = get_species_name(os.path.basename(file).split("_", 1)[0], metadata_file)
            if organism is None or isinstance(organism, float) and not organism == organism:
                organism = "unknown"
                print(f"[Warning] Unknown organism in {file}")
        else:
            organism = "unknown"

        # Upload script
        log_file = os.path.join(log_dir, f"{base_name}_{collection}.log")
        metric = "COSINE"
        index = "HNSW"

        cmd = [
                "python", "scripts/milvus_upload.py", file_path,
                "--collection", collection,
                "--metric", metric,
                "--organism", organism,
                "--model", model,
                "--index_type", index,
                "--host", str(host),
                "--port", str(port),
                "--normalize"
                ]
        
        if init_milvusdb:
            cmd.append("--init_milvusdb")

        with open(log_file, "w") as log:
            process = subprocess.run(cmd, stderr=log, stdout=log)

            if process.returncode != 0:
                print(f"[ERROR] {file} failed (log: {log})")

    return True, f"[DONE] Milvus upload completed successfully"



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding_dir", required=True, help="Directory of embeddings")
    parser.add_argument("--log_dir", required=True, help="Directory to store logs")
    parser.add_argument("--collection", type=str, default="prott5")
    parser.add_argument("--model", type=str, default="protT5")
    parser.add_argument("--metadata_file", type=str, default=None)
    parser.add_argument("--host",  type=str, default="127.0.0.1", help="Milvus host")
    parser.add_argument("--port",  type=str, default="19530", help="Milvus port")
    parser.add_argument("--init_milvusdb", action="store_true", help="Rebuild Milvus collection from scratch")
    args = parser.parse_args()

    create_milvus_db(
        embeddings_dir=args.embedding_dir,
        log_dir=args.log_dir,
        metadata_file=args.metadata_file, 
        collection=args.collection,
        init_milvusdb=args.init_milvusdb,
        model=args.model,
        host=args.host, 
        port=args.port
    )
  