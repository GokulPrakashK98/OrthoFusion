#!/usr/bin/env python3
import os
import sys
import json
import time
import argparse
import pandas as pd
from pymilvus import MilvusClient



def load_protein_lookup(protein_mapping_path):
    with open(protein_mapping_path, "r") as f:
        protein_ids = json.load(f)
    return protein_ids


def milvus_connect_and_load(host, port, collection, load=True):
    """Connect to DB and load the collection"""

    try:
        client = MilvusClient(host=host, port=port)

        if collection not in client.list_collections():
            raise RuntimeError(f"Collection '{collection}' not found")

        if load:
            client.load_collection(collection_name=collection)
        return client

    except Exception as e:
        raise RuntimeError(f"Failed to connect/load Milvus collection '{collection}': {e}")


def batched_query_vectors(client, collection, ids, batch_size=300):
    """Query vectors for a list of protein IDs in batches"""

    pid_to_vec = {}
    total_ids = len(ids)

    for i in range(0, total_ids, batch_size):
        batch_ids = ids[i:i + batch_size]
        filters = f'protein_id in {batch_ids}'

        try:
            results = client.query(
                collection_name=collection,
                filter=filters,
                output_fields=["vector", "protein_id"]
            )

            for item in results:
                pid = item.get("protein_id")
                vec = item.get("vector")
                if pid is not None and vec is not None:
                    pid_to_vec[pid] = vec

        except Exception as e:
            print(f"[WARN] Query batch {i}-{i+batch_size} failed: {e}")
            time.sleep(1)

    query_vectors = []
    query_ids = []

    for pid in ids:
        vec = pid_to_vec.get(pid)
        if vec is not None:
            query_vectors.append(vec)
            query_ids.append(pid)

    return query_vectors, query_ids


def batched_search(client, collection, vectors, proteome_id, batch_size=1000, topk=1):
    """"Search the DB based on query vectors in batches"""

    results = []
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]

        try:
            hits = client.search(
                collection_name=collection,
                data=batch,
                limit=topk,
                output_fields=["protein_id", "proteome_id"],
                search_params={"metric_type": "IP"},
                filter=f"proteome_id == '{proteome_id}'"
            )
            results.extend(hits)

        except Exception as e:
            print(f"[WARN] Search batch {i}-{i+batch_size} failed: {e}")
            time.sleep(1)

    return results


# ----------------- Embeddings RBH Function ------------------------
def get_rbhs(
        client, proteome_A, proteome_B, protein_mapping_path, collection, topk, out_dir
):
    """Get RBH for the given pair of proteome ids"""

    # Load protein id lookup dictionary
    protein_dict = load_protein_lookup(protein_mapping_path)

    if proteome_A not in protein_dict or proteome_B not in protein_dict:
        raise KeyError(f"Missing proteome in mapping: {proteome_A} or {proteome_B}")

    protein_ids_A = protein_dict[proteome_A]
    protein_ids_B = protein_dict[proteome_B]
        
    print(f"[INFO] Proteome A: {proteome_A}, proteins: {len(protein_ids_A)}")
    print(f"[INFO] Proteome B: {proteome_B}, proteins: {len(protein_ids_B)}")
    
    ############ A --> B #############
    # Get query vectors based on ids
    query_vectors_A, query_info_A = batched_query_vectors(
        client=client, 
        collection=collection, 
        ids=protein_ids_A, 
        batch_size=300
    )
    
    # Search in B with vectors from A
    hits_A_to_B = batched_search(
        client=client, 
        collection=collection, 
        vectors=query_vectors_A, 
        proteome_id=proteome_B, 
        batch_size=1000, 
        topk=topk
    )

    A_to_B_topk = {}
    for idx, item_lst in enumerate(hits_A_to_B):
        pid = query_info_A[idx]
        hit_info_dict = {}

        for hit_rank, hit in enumerate(item_lst, start=1):
            entity = hit.get("entity", {})
            hit_id = entity.get("protein_id", "NA")
            hit_score = hit.get("distance", None)

            if hit_id == pid:
                continue

            hit_info_dict[hit_id] = {"score": hit_score, "rank": hit_rank}

        A_to_B_topk[pid] = hit_info_dict

    print(f"[INFO] Total hits A to B: {len(A_to_B_topk)}")


    ############ B --> A #############
    # Get query vectors based on ids
    query_vectors_B, query_info_B = batched_query_vectors(
        client=client, 
        collection=collection, 
        ids=protein_ids_B, 
        batch_size=300
    )
    
    # Search in A with vectors from B
    hits_B_to_A = batched_search(
        client=client, 
        collection=collection, 
        vectors=query_vectors_B, 
        proteome_id=proteome_A,
        batch_size=1000, 
        topk=topk
    )

    B_to_A_topk = {}
    for idx, item_lst in enumerate(hits_B_to_A):
        pid = query_info_B[idx]
        hit_info_dict = {}
        
        for hit_rank, hit in enumerate(item_lst, start=1):
            entity = hit.get("entity", {})
            hit_id = entity.get("protein_id", "NA")
            hit_score = hit.get("distance", None)
            if hit_id == pid:
                continue

            hit_info_dict[hit_id] = {"score": hit_score, "rank": hit_rank}
        B_to_A_topk[pid] = hit_info_dict

    print(f"[INFO] Total hits B to A: {len(B_to_A_topk)}")


    ############ Reciprocal Top-K Macthing ############
    rbh_pairs = []

    for a, top_b_hits in A_to_B_topk.items():
        # Iterate over hits from B
        for b, info_b in top_b_hits.items():
            top_a_hits = B_to_A_topk.get(b)
            # Check if "a" from A is also a top hit in B
            if top_a_hits and a in top_a_hits:
                info_a = top_a_hits[a]
                score = info_a["score"]
                rbh_pairs.append((a, b, score))

    unique_rbhs = sorted(set(rbh_pairs))
    print(f"[DONE] Reciprocal Top-K Hits: {len(unique_rbhs)}")

    # Saving RBH pairs as csv file
    df_rbh = pd.DataFrame(unique_rbhs, columns=["pid1", "pid2", "score"])
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    out_path = os.path.join(out_dir, f"{proteome_A}_vs_{proteome_B}@RBHtop{topk}_prott5.csv")
    df_rbh.to_csv(out_path, index=False)
    print(f"[INFO] Best hits saved to: {out_path}")

    return unique_rbhs, df_rbh, out_path



def main():
    parser = argparse.ArgumentParser(description="Compute embedding-based RBH using Milvus")
    parser.add_argument("--proteome_A", required=True)
    parser.add_argument("--proteome_B", required=True)
    parser.add_argument("--protein_mapping", required=True, help="proteome_protein_map.json")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument("--topk", type=int, required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()


    client = milvus_connect_and_load(
        host=args.host, 
        port=args.port, 
        collection=args.collection,
        load=True
    )

    get_rbhs(
        client=client,
        proteome_A=args.proteome_A,
        proteome_B=args.proteome_B,
        protein_mapping_path=args.protein_mapping,
        collection=args.collection,
        topk=args.topk,
        out_dir=args.out_dir
    )


if __name__ == "__main__":
    main()

    
