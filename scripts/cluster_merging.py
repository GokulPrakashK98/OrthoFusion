import numpy as np
from collections import defaultdict, OrderedDict


def index_clusters_by_gene(clusters):
    gene_to_clusters = defaultdict(set)

    for i, cl in enumerate(clusters):
        for g in cl["sp1"]:
            gene_to_clusters[g].add(i)
        for g in cl["sp2"]:
            gene_to_clusters[g].add(i)

    return gene_to_clusters


def build_cluster_graph(gene_to_clusters):
    graph = defaultdict(set)

    for clust_ids in gene_to_clusters.values():
        clust_ids = list(clust_ids)
        for i in range(len(clust_ids)):
            for j in range(i + 1, len(clust_ids)):
                graph[clust_ids[i]].add(clust_ids[j])
                graph[clust_ids[j]].add(clust_ids[i])

    return graph


def connected_components(graph, n):
    visited = set()
    components = []

    for i in range(n):
        if i in visited:
            continue
        stack = [i]
        comp = set()
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp.add(u)
            stack.extend(graph[u] - visited)
        components.append(comp)

    return components


def merge_cluster_component(component, clusters):
    sp1 = {}
    sp2 = {}

    merged_A_intra = {}
    merged_B_intra = {}
    merged_cross = {}
    seed_scores = []

    for idx in component:
        cl = clusters[idx]

        # merge sp1 / sp2
        for g, c in cl["sp1"].items():
            sp1[g] = max(sp1.get(g, 0.0), c)
        for g, c in cl["sp2"].items():
            sp2[g] = max(sp2.get(g, 0.0), c)

        # collect seed scores
        seed_scores.append(cl["scores"]["seed"])

        # merge score dicts
        merged_A_intra.update(cl["scores"]["A_intra"])
        merged_B_intra.update(cl["scores"]["B_intra"])
        merged_cross.update(cl["scores"]["cross"])

    # pick canonical seed (max pen)
    canonical_seed = max(seed_scores, key=lambda s: s["pen"])

    return {
        "seed": canonical_seed["pair"],
        "sp1": OrderedDict(sorted(sp1.items(), key=lambda x: -x[1])),
        "sp2": OrderedDict(sorted(sp2.items(), key=lambda x: -x[1])),
        "scores": {
            "seed": canonical_seed,
            "A_intra": merged_A_intra,
            "B_intra": merged_B_intra,
            "cross": merged_cross
        }
    }



def merge_overlapping_clusters(clusters):
    if len(clusters) <= 1:
        return clusters

    gene_index = index_clusters_by_gene(clusters)
    graph = build_cluster_graph(gene_index)
    components = connected_components(graph, len(clusters))

    merged = []
    for comp in components:
        merged.append(merge_cluster_component(comp, clusters))

    return merged


