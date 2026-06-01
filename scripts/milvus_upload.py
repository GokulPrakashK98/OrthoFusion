#!/usr/bin/env python
import os
import time
import h5py
import argparse
import numpy as np
from pymilvus import MilvusClient, DataType
from concurrent.futures import ThreadPoolExecutor, as_completed



def normalize_vector(
    vec, eps=1e-8
):
    '''Normalize a vector using L2 normalization'''

    vec = vec - np.mean(vec)
    std = np.std(vec)
    vec = vec / (std + eps)
    norm = np.linalg.norm(vec)
    return vec / (norm + eps)


# parallelize batches
def process_batch(
    h5_file, keys_batch, normalize, proteome_id, model
):
    '''Process a batch of keys from the H5 file and return records for Milvus'''

    records = []
    with h5py.File(h5_file, "r") as f:
        for key in keys_batch:
            protein_id = key

            vector = f[key][:].astype("float32")
            if normalize:
                vector = normalize_vector(vector)

            record = {
                "protein_id": protein_id,
                "proteome_id": proteome_id,
                "model": model,
                "vector": vector.tolist(),
            }
            records.append(record)

    return records


def proteome_exists(
        client, collection_name, proteome_id
):
    """Check if a proteome already exists in Milvus"""

    try:
        res = client.query(
            collection_name=collection_name,
            filter=f'proteome_id == "{proteome_id}"',
            output_fields=["protein_id"],
            limit=1
        )
        return len(res) > 0
    except Exception as e:
        print(f"[WARN] Failed to check proteome existence: {e}")
        return False
    

def upload_embeddings(
    h5_file, collection_name, model, normalize, host, 
    port, batch_size=5000, max_workers=None
):
    '''Main function to upload embeddings from H5 to Milvus'''

    uri = f"http://{host}:{port}"
    client = MilvusClient(uri=uri)

    if not client.has_collection(collection_name):
        raise RuntimeError(
            f"Collection '{collection_name}' does not exist. Run init_milvus_collection.py first."
        )

    proteome_id = os.path.splitext(os.path.basename(h5_file))[0]
    if proteome_exists(client, collection_name, proteome_id):
        print(f"[SKIP] Proteome '{proteome_id}' already exists in collection '{collection_name}'")
        return

    with h5py.File(h5_file, "r") as f:
        all_keys = list(f.keys())

    total_keys = len(all_keys)
    print(f"[INFO] Processing {total_keys} entries from {os.path.basename(h5_file)}")

    max_workers = max_workers or max(1, os.cpu_count() or 1)

    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i in range(0, total_keys, batch_size):
            keys_batch = all_keys[i:i + batch_size]
            futures.append(
                executor.submit(
                    process_batch,
                    h5_file,
                    keys_batch,
                    normalize,
                    proteome_id,
                    model
                )
            )

        for i, future in enumerate(as_completed(futures), start=1):
            batch_data = future.result()
            client.upsert(
                collection_name=collection_name,
                data=batch_data
            )
            print(f"[INFO] Batch {i} upserted")

    print(f"[INFO] Finished upload for {h5_file}")


def main():
    parser = argparse.ArgumentParser(description="Upload one H5 embedding file to Milvus.")
    parser.add_argument("--h5_file", required=True)
    parser.add_argument("--collection", default="prott5")
    parser.add_argument("--model", default="protT5")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19530)
    parser.add_argument("--batch_size", type=int, default=5000)
    parser.add_argument("--max_workers", type=int, default=None)
    args = parser.parse_args()

    h5_file = os.path.abspath(args.h5_file)
    if not os.path.isfile(h5_file):
        raise FileNotFoundError(f"H5 file not found: {h5_file}")

    upload_embeddings(
        h5_file=h5_file,
        collection_name=args.collection,
        model=args.model,
        normalize=args.normalize,
        host=args.host,
        port=args.port,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"[INFO] Total execution time: {time.time() - start:.2f} seconds")


