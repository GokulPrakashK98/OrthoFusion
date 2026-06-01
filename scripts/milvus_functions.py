import time


def get_vectors(client, collection, ids, batch_size=1000):
    """Query DB based on given protein ids in batches"""
    query_vectors = {}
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
                vector = item.get("vector", [])
                pid = item.get("protein_id", "NA")

                if vector and pid:
                    query_vectors[pid] = vector
        
        except Exception as e:
            print(f"Batch {i}-{i+batch_size} failed: {e}")
            time.sleep(1)
    
    return query_vectors



def get_vec_and_info(client, collection, ids, batch_size):
    """Query DB based on given protein ids in batches"""
    query_info = {}
    total_ids = len(ids)

    for i in range(0, total_ids, batch_size):
        batch_ids = ids[i:i + batch_size]
        filters = f'protein_id in {batch_ids}'

        try:
            results = client.query(
                collection_name=collection,
                filter=filters,
                output_fields=["vector", "protein_id", "proteome_id"]
            )

            for item in results:
                vector = item.get("vector", [])
                pid = item.get("protein_id", "NA")
                proteome_id = item.get("proteome_id", "NA")

                if vector and pid and proteome_id:
                    query_info[pid] = {"vector": vector, "proteome": proteome_id}
        
        except Exception as e:
            print(f"Batch {i}-{i+batch_size} failed: {e}")
            time.sleep(1)
    
    return query_info

