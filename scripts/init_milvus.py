#!/usr/bin/env python3
import os
import time
import h5py
import argparse
from pymilvus import MilvusClient, DataType



def get_embedding_dim(h5_file):
    with h5py.File(h5_file, "r") as f:
        keys = list(f.keys())
        if not keys:
            raise ValueError(f"No embeddings found in {h5_file}")
        sample_vec = f[keys[0]][:].astype("float32")
    return len(sample_vec)


def ensure_collection_and_index(
    client, collection_name, embedding_dim,
    metric, normalize, index_type, recreate=False
):
    '''Ensure the collection exists and has the correct schema and index'''

    if client.has_collection(collection_name):
        if recreate:
            print(f"[INFO] Dropping existing collection: {collection_name}")
            client.drop_collection(collection_name)
        else:
            print(f"[INFO] Collection already exists: {collection_name}")
            return

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        enable_partition_key=True
    )

    schema.add_field(
        field_name="protein_id",
        datatype=DataType.VARCHAR,
        max_length=256,
        is_primary=True
    )
    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=embedding_dim
    )
    schema.add_field(
        field_name="proteome_id",
        datatype=DataType.VARCHAR,
        max_length=128,
        is_partition_key=True
    )
    schema.add_field(
        field_name="model",
        datatype=DataType.VARCHAR,
        max_length=64
    )

    print(f"[INFO] Creating collection: {collection_name}")
    client.create_collection(
        collection_name=collection_name,
        schema=schema
    )


    index_params = MilvusClient.prepare_index_params()
    index_config = {
        "HNSW": {"M": 128, "efConstruction": 600},
        "IVF_FLAT": {"nlist": 128},
        "IVF_PQ": {"nlist": 128, "m": 8, "nbits": 8},
        "AUTOINDEX": {},
    }

    # If normalized use IP instaed of COSINE
    index_params.add_index(
        field_name="vector",
        index_name="vector_index",
        index_type=index_type,
        metric_type="IP" if normalize else metric,
        params=index_config.get(index_type, {})
    )

    print(f"[INFO] Creating index on '{collection_name}' ...")
    client.create_index(
        collection_name=collection_name,
        index_params=index_params,
        sync=True
    )
    print(f"[INFO] Index created using {index_type}")


def main():
    parser = argparse.ArgumentParser(description="Initialize Milvus collection once.")
    parser.add_argument("--h5_file", required=True, help="H5 file to get embedding dimension")
    parser.add_argument("--collection", default="prott5")
    parser.add_argument("--metric", default="COSINE")
    parser.add_argument("--index_type", default="HNSW", choices=["HNSW", "IVF_FLAT", "IVF_PQ", "AUTOINDEX"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19530)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    h5_file = os.path.abspath(args.h5_file)
    if not os.path.isfile(h5_file):
        raise FileNotFoundError(f"H5 file not found: {h5_file}")

    dim = get_embedding_dim(h5_file)
    print(f"[INFO] Detected embedding dimension: {dim}")

    client = MilvusClient(uri=f"http://{args.host}:{args.port}")
    ensure_collection_and_index(
        client=client,
        collection_name=args.collection,
        embedding_dim=dim,
        metric=args.metric,
        normalize=args.normalize,
        index_type=args.index_type,
        recreate=args.recreate,
    )


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"[INFO] Done in {time.time() - start:.2f} s")

