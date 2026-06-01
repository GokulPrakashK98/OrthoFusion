import os
import math
import numpy as np
import pandas as pd
from tqdm import tqdm
from itertools import product
from collections import OrderedDict
from collections import defaultdict



# --------------------------------
# Filters: lengths & scores
# --------------------------------

def rel_len_diff(a_len, b_len):
    """Compute relative difference ratio between two lengths"""
    if a_len <= 0 or b_len <= 0:
        return 1.0
    len_diff = abs(a_len - b_len) / float(max(a_len, b_len))
    return len_diff


def length_ok_by_diff(a_len, b_len, diff_thr=0.50):
    """Check if two lengths are within difference threshold"""
    return rel_len_diff(a_len, b_len) <= diff_thr


def length_ok_fold(a_len, b_len, fold_thr=3.0):
    """Check if two lengths are within a fold-change threshold"""
    m = min(a_len, b_len) or 1
    M = max(a_len, b_len)
    return (M / m) <= fold_thr


def exp_penalize(sim, a_len, b_len, alpha=5.0):
    """Penalize similarity based on sequence length difference"""
    return sim * math.exp(-alpha * rel_len_diff(a_len, b_len))


def length_multiplier(len_diff_ratio):
    """
    mult = 1 - (3/2) ** ((ldr - 1) / ldr)
    Approaches 1 when lengths are similar: 0 as they diverge.
    """
    ldr = max(1e-9, len_diff_ratio)
    exponent = (ldr - 1.0) / ldr
    return 1.0 - (1.5 ** exponent)


def confidence_from_cosines(seed_cos, intra_cos, len_diff_ratio):
    """Estimate confidence score from similarities and length difference"""
    denom = max(1e-12, 1.0 - seed_cos)
    raw = (intra_cos - seed_cos) / denom
    conf = raw * length_multiplier(len_diff_ratio)
    return max(0.0, min(1.0, conf))


# --------------------------------
# Filtering Functions
# --------------------------------

def cosine(vec1, vec2):
    """Compute cosine similarity"""
    vec1 = vec1 / (np.linalg.norm(vec1) + 1e-12)
    vec2 = vec2 / (np.linalg.norm(vec2) + 1e-12)
    return np.dot(vec1, vec2)


def fetch_seqs_length(conn, protein_id):
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM protein_length WHERE protein_id = ?", (protein_id,))
    row = cursor.fetchone()
    return row


def get_all_proteomes(conn):
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT proteome_id FROM proteome_protein")
    proteomes = [row[0] for row in cursor.fetchall()]
    return proteomes


def load_lengths_map(conn, pids):
    """Fetch sequence lengths for all proteins"""
    pids = list(pids)
    if not pids:
        return {}
    
    lens = {}
    batch_size = 900  # SQLite default limit is 999 variables
    for i in range(0, len(pids), batch_size):
        batch = pids[i:i + batch_size]
        placeholders = ",".join(["?"] * len(batch))
        query = f"SELECT protein_id, length FROM protein_length WHERE protein_id IN ({placeholders})"
        rows = conn.cursor().execute(query, tuple(batch)).fetchall()
        for pid, length in rows:
            lens[pid] = int(length or 0)
    return lens


def compute_best_cross(full_df, lens, alpha=5.0):
    """Compute best penalized similarity per protein"""
    df = full_df.copy()
    df["La"] = df["pid1"].map(lens).fillna(0).astype(int)
    df["Lb"] = df["pid2"].map(lens).fillna(0).astype(int)
    df["pen"] = df.apply(lambda r: exp_penalize(r["score"], r["La"], r["Lb"], alpha=alpha), axis=1)

    bestA = df.groupby("pid1")["pen"].max().to_dict()
    bestB = df.groupby("pid2")["pen"].max().to_dict()
    return bestA, bestB


def filter_entries_based_on_dataset(full_df, true_proteins):
    """Filter dataframe to keep only reference proteins"""
    filtered = full_df[
        full_df["pid1"].isin(true_proteins) &
        full_df["pid2"].isin(true_proteins)
        ]
    return filtered


def create_seed_df(full_df):
    """Extract top-scoring reciprocal seed pairs"""
    # Getting seed candidates (topk1)
    best_for_sp1 = full_df.loc[full_df.groupby("pid1")["score"].idxmax()].reset_index(drop=True)
    best_for_sp2 = full_df.loc[full_df.groupby("pid2")["score"].idxmax()].reset_index(drop=True)

    seeds = pd.merge(best_for_sp1, best_for_sp2, on=["pid1", "pid2"])
    seeds.rename(columns={"score_x": "score"}, inplace= True)
    seeds = seeds[["pid1", "pid2", "score"]]
    seeds["pairs"] = seeds.apply(lambda row: tuple(sorted([row["pid1"], row["pid2"]])), axis=1)
    return seeds


def create_groups_with_scores(seed_df, full_df):
    """Form ortholog groups around seed pairs"""
    groups = {}
    lookup = {}

    full_lookup = {
        (row["pid1"], row["pid2"]): row["score"]
        for _, row in full_df.iterrows()
    }

    rev_items = {
        (y, x): sc
        for (x,y), sc in full_lookup.items()
    }

    full_lookup.update(rev_items)

    # Create groups from full df based on
    # Candidate orthologs from seed df
    for _, seed in seed_df.iterrows():
        a = seed["pid1"]
        b = seed["pid2"]
        seed_key = f"{a}|||{b}"

        group_a = {a}
        group_b = {b}

        # Always include seed pair
        lookup[(a, b)] = seed["score"]

        # Collect neighbors sharing 'b'
        same_b = full_df[full_df["pid2"]==b]
        for _,row in same_b.iterrows():
            cand_a = row["pid1"]
            if cand_a == a:
                continue
            group_a.add(cand_a)
            lookup[(cand_a, b)] = row["score"]

        # Collect neighbors sharing 'a'
        same_a = full_df[full_df["pid1"]==a]
        for _,row in same_a.iterrows():
            cand_b = row["pid2"]
            if cand_b == b:
                continue
            group_b.add(cand_b)
            lookup[(a, cand_b)] = row["score"]

        # Add missing pairs to lookup table
        for a2 in group_a:
            for b2 in group_b:
                if (a2, b2) in full_lookup:
                    lookup[(a2, b2)] = full_lookup[(a2, b2)]
                elif (b2, a2) in full_lookup:
                    lookup[(a2, b2)] = full_lookup[(b2, a2)]

        groups[seed_key] = {
            "sp1": group_a, 
            "sp2": group_b
        }

    return groups, lookup


def get_bitscore(lookup_dict, a, b):
    key1 = (a, b)
    key2 = (b, a)

    if key1 in lookup_dict:
        return lookup_dict[key1]
    if key2 in lookup_dict:
        return lookup_dict[key2]
    return None


# ProtT5 embedding-based ortholog group filtering
def filter_groups_prott5(
        groups, emb_dict, lengths, coreA=None, coreB=None, best_crossA=None, best_crossB=None, 
        bc_eps = 0.01, alpha=5.0, abs_sim=0.5, tau=0.70, rho=0.90, conf_cutoff=0.05, bc_coef=0.90, 
        round_digits=4
    ):
    """Filter ortholog groups using penalties and thresholds"""
    def L(pid):
        return int(lengths.get(pid, 0))

    clusters = []
    for seed_key, members in groups.items():
        a, b = seed_key.split("|||")
        if a not in emb_dict or b not in emb_dict:
            continue

        len_a, len_b = L(a), L(b)
        seed_cos = cosine(emb_dict[a], emb_dict[b])
        seed_pen = exp_penalize(seed_cos, len_a, len_b, alpha=alpha)

        A_side = OrderedDict([(a, 1.0)])
        B_side = OrderedDict([(b, 1.0)])

        # tracking
        score_dict = {
            "seed": {"pair": (a,b), "cos": seed_cos, "pen": seed_pen},
            "A_intra": {},
            "B_intra": {},
            "cross": {}
        }

        # -------- A side --------
        for a2 in sorted(members["sp1"]):
            if a2 == a or a2 not in emb_dict:
                continue
            
            # fake paralog check
            if coreA is not None and a2 in coreA:
                # a2 is in core in another cluster, skip
                continue
            
            # length checks
            len_a2 = L(a2)
            if not (
                length_ok_by_diff(len_a, len_a2) and 
                length_ok_fold(len_a, len_a2)
            ):
                continue

            intra_cos = cosine(emb_dict[a], emb_dict[a2])
            intra_pen = exp_penalize(intra_cos, len_a, len_a2, alpha=alpha)
            score_dict["A_intra"][(a, a2)] = {"cos": intra_cos, "pen": intra_pen}

            # seed gate
            gate = max(abs_sim, rho * seed_pen)
            if intra_pen < gate:
                continue
            
            # best-cross gate
            if best_crossA is not None:                
                bc_gate = max(
                    abs_sim, bc_coef * best_crossA.get(a, 0.0), 
                    bc_coef * best_crossA.get(a2, 0.0)
                )
                if intra_pen + bc_eps < bc_gate:
                    continue
            
            # penalized cross-coherence
            if tau is not None:
                cross_pen_max = exp_penalize(
                    cosine(emb_dict[a2], emb_dict[b]), 
                    len_a2, len_b, alpha=alpha
                )
                
                for b2 in members["sp2"]:
                    if b2 in emb_dict:
                        cross_cos = cosine(emb_dict[a2], emb_dict[b2])
                        cross_pen = exp_penalize(cross_cos, len_a2, L(b2), alpha=alpha)
                        score_dict["cross"][(a2, b2)] = {"cos": cross_cos, "pen": cross_pen}

                        if cross_pen > cross_pen_max:
                            cross_pen_max = cross_pen

                if cross_pen_max < tau * seed_pen:
                    continue
            
            # final confidence
            ldr = rel_len_diff(len_a, len_a2)
            conf = confidence_from_cosines(seed_cos, intra_cos, ldr)
            if conf >= conf_cutoff:
                A_side[a2] = round(conf, round_digits)

        # -------- B side --------
        for b2 in sorted(members["sp2"]):
            if b2 == b or b2 not in emb_dict:
                continue

            # fake paralog check
            if coreB is not None and b2 in coreB:
                # b2 is in core in another cluster, skip
                continue
            
            # length checks
            len_b2 = L(b2)
            if not (
                length_ok_by_diff(len_b, len_b2) and 
                length_ok_fold(len_b, len_b2)
            ):
                continue

            intra_cos = cosine(emb_dict[b], emb_dict[b2])
            intra_pen = exp_penalize(intra_cos, len_b, len_b2, alpha=alpha)
            score_dict["B_intra"][(b, b2)] = {"cos": intra_cos, "pen": intra_pen}

            # seed gate
            gate = max(abs_sim, rho * seed_pen)
            if intra_pen < gate:
                continue
            
            # best-cross gate
            if best_crossB is not None:                
                bc_gate = max(
                    abs_sim, bc_coef * best_crossB.get(b, 0.0), 
                    bc_coef * best_crossB.get(b2, 0.0)
                )

                if intra_pen + bc_eps < bc_gate:
                    continue
            
            # penalized cross coherence
            if tau is not None:
                cross_pen_max = exp_penalize(
                    cosine(emb_dict[b2], emb_dict[a]), 
                    len_b2, len_a, alpha=alpha
                )

                for a2 in members["sp1"]:
                    if a2 in emb_dict:
                        cross_cos = cosine(emb_dict[b2], emb_dict[a2])
                        cross_pen = exp_penalize(cross_cos, len_b2, L(a2), alpha=alpha)
                        score_dict["cross"][(a2, b2)] = {"cos": cross_cos, "pen": cross_pen}

                        if cross_pen > cross_pen_max:
                            cross_pen_max = cross_pen

                if cross_pen_max < tau * seed_pen:
                    continue
            
            # final confidence
            ldr = rel_len_diff(len_b, len_b2)
            conf = confidence_from_cosines(seed_cos, intra_cos, ldr)
            if conf >= conf_cutoff:
                B_side[b2] = round(conf, round_digits)

        # sort with anchors first, then by confidence desc
        A_sorted = OrderedDict(sorted(A_side.items(), key=lambda kv: (kv[0] != a, -kv[1])))
        B_sorted = OrderedDict(sorted(B_side.items(), key=lambda kv: (kv[0] != b, -kv[1])))

        clusters.append({
            "seed": (a,b), 
            "sp1": A_sorted, 
            "sp2": B_sorted,
            "scores": score_dict
        })

    return clusters


def filter_groups_foldseek(
        groups, lookup, intra_dict_a, intra_dict_b, lengths, coreA=None, coreB=None, 
        best_crossA=None, best_crossB=None, alpha=5.0, bc_eps = 0.01, abs_sim=0.5, 
        tau=0.70, rho=0.90, conf_cutoff=0.05, bc_coef=0.90, round_digits=4
    ):
    """Filter ortholog groups using penalties and thresholds"""
    def L(pid):    
        return int(lengths.get(pid, 0))

    clusters = []

    for seed_key, members in groups.items():
        a, b = seed_key.split("|||")
        if (a, b) not in lookup and (b, a) not in lookup:
            continue
        
        len_a, len_b = L(a), L(b)
        seed_cos = get_bitscore(lookup, a, b)
        seed_pen = exp_penalize(seed_cos, len_a, len_b, alpha=alpha)

        A_side = OrderedDict([(a, 1.0)])
        B_side = OrderedDict([(b, 1.0)])

        # tracking
        score_dict = {
            "seed": {"pair": (a,b), "cos": seed_cos, "pen": seed_pen},
            "A_intra": {},
            "B_intra": {},
            "cross": {}
        }

        # -------- A side --------
        for a2 in sorted(members["sp1"]):
            if a2 == a:
                continue
            
            # fake paralog check
            if coreA is not None and a2 in coreA:
                # a2 is in core in another cluster, skip
               continue

            len_a2 = L(a2)

            if not (
                length_ok_by_diff(len_a, len_a2) and 
                length_ok_fold(len_a, len_a2)
            ):
                continue

            intra_cos = get_bitscore(intra_dict_a, a, a2)
            if intra_cos is None:
                continue
            intra_pen = exp_penalize(intra_cos, len_a, len_a2, alpha=alpha)
            score_dict["A_intra"][(a, a2)] = {"cos": intra_cos, "pen": intra_pen}

            # seed gate
            gate = max(abs_sim, rho * seed_pen)
            if intra_pen < gate:
                continue
            
            # best-cross gate
            if best_crossA is not None:
                bc_gate = max(abs_sim, bc_coef * best_crossA.get(a, 0.0), 
                            bc_coef * best_crossA.get(a2, 0.0))
                if intra_pen + bc_eps < bc_gate:
                    continue
            
            # penalized cross-coherence
            if tau is not None:
                score_a2_b = get_bitscore(lookup, a2, b)
                cross_pen_max = exp_penalize(score_a2_b, L(a2), L(b), alpha=alpha)

                for b2 in members["sp2"]:
                    score_a2_b2 = get_bitscore(lookup, a2, b2)
                    if not score_a2_b2:
                        continue

                    cross_pen = exp_penalize(score_a2_b2, L(a2), L(b2), alpha=alpha)
                    score_dict["cross"][(a2, b2)] = {"cos": score_a2_b2, "pen": cross_pen}

                    if cross_pen > cross_pen_max:
                        cross_pen_max = cross_pen

                if cross_pen_max < tau * seed_pen:
                    continue
            
            # final confidence
            ldr = rel_len_diff(len_a, L(a2))
            conf = confidence_from_cosines(seed_cos, intra_cos, ldr)
            if conf >= conf_cutoff:
                A_side[a2] = round(conf, round_digits)
        
        # -------- B side --------
        for b2 in sorted(members["sp2"]):
            if b2 == b:
                continue

            # fake paralog check
            if coreB is not None and b2 in coreB:
                # b2 is in core in another cluster, skip
                continue

            len_b2 = L(b2)
            if not (
                length_ok_by_diff(len_b, len_b2) and 
                length_ok_fold(len_b, len_b2)
            ):
                continue

            intra_cos = get_bitscore(intra_dict_b, b, b2)
            if intra_cos is None:
                continue
            intra_pen = exp_penalize(intra_cos, len_b, len_b2, alpha=alpha)
            score_dict["B_intra"][(b, b2)] = {"cos": intra_cos, "pen": intra_pen}

            # seed gate
            gate = max(abs_sim, rho * seed_pen)
            if intra_pen < gate:
                continue
            
            # best-cross gate
            if best_crossB is not None:
                bc_gate = max(abs_sim, bc_coef * best_crossB.get(b, 0.0), 
                            bc_coef * best_crossB.get(b2, 0.0))

                if intra_pen + bc_eps < bc_gate:
                    continue
            
            # penalized cross coherence
            if tau is not None:
                score_b2_a = get_bitscore(lookup, b2, a)
                if not score_b2_a:
                    continue
                cross_pen_max = exp_penalize(score_b2_a, len_b2, len_a, alpha=alpha)

                for a2 in members["sp1"]:
                    score_b2_a2 = get_bitscore(lookup, b2, a2)
                    if not score_b2_a2:
                        continue
                    cross_pen = exp_penalize(score_b2_a2, len_b2, L(a2), alpha=alpha)
                    score_dict["cross"][(a2, b2)] = {"cos": score_b2_a2, "pen": cross_pen}

                    if cross_pen > cross_pen_max:
                        cross_pen_max = cross_pen

                if cross_pen_max < tau * seed_pen:
                    continue
            
            # final confidence
            ldr = rel_len_diff(len_b, len_b2)
            conf = confidence_from_cosines(seed_cos, intra_cos, ldr)
            if conf >= conf_cutoff:
                B_side[b2] = round(conf, round_digits)
    
        # sort with anchors first, then by confidence desc
        A_sorted = OrderedDict(sorted(A_side.items(), key=lambda kv: (kv[0] != a, -kv[1])))
        B_sorted = OrderedDict(sorted(B_side.items(), key=lambda kv: (kv[0] != b, -kv[1])))

        clusters.append({
            "seed": (a,b), 
            "sp1": A_sorted, 
            "sp2": B_sorted,
            "scores": score_dict
        })

    return clusters


def pairs_cartesian(
        cluster, conf_cut_off=0, method="prott5",
        emb_dict=None, lookup=None, lengths=None
    ):
    """Generate all high confidence cross-species pairs from a cluster"""

    L = lambda pid: int(lengths.get(pid, 0))
    left = [(g, c) for g,c in cluster["sp1"].items() if c >= conf_cut_off]
    right = [(g, c) for g,c in cluster["sp2"].items() if c >= conf_cut_off]

    cross_scores = cluster.get("scores", {}).get("cross", {})
    seed_a, seed_b = cluster.get("seed")
    pairs_with_scores = {}

    for (a, conf_a), (b, conf_b) in product(left, right):
        key = tuple(sorted((a, b)))
        sc = cross_scores.get((a, b)) or cross_scores.get((b, a))
        if sc is not None:
            cos = sc["cos"]
            pen = sc["pen"]
        else:
            len_a, len_b = L(a), L(b)
            if method == "fseek":
                raw = get_bitscore(lookup, a, b)
                cos = raw if raw is not None else None
                pen = exp_penalize(cos, len_a, len_b) if cos is not None else None
            else:
                if a in emb_dict and b in emb_dict:
                    cos = cosine(emb_dict[a], emb_dict[b])
                    pen = exp_penalize(cos, len_a, len_b)
                else:
                    cos = None
                    pen = None

        pairs_with_scores[key] = {
            "cos": cos,
            "pen": pen,
            "conf_A": conf_a,
            "conf_B": conf_b,
            "seed": (seed_a, seed_b)
        }

    seed_key = tuple(sorted((seed_a, seed_b)))
    seed_cos = cluster["scores"]["seed"]["cos"]
    seed_pen = cluster["scores"]["seed"]["pen"]
    pairs_with_scores[seed_key] = {
        "cos": seed_cos,
        "pen": seed_pen,
        "conf_A": 1.0,
        "conf_B": 1.0,
        "seed": (seed_a, seed_b)
    }

    return pairs_with_scores


def get_pairwise_out(
        clusters, conf_cut_off=0, method="prott5",
        emb_dict=None, lookup=None, lengths=None
    ):
    """Combine all pairwise outputs from all clusters"""
    final_out = {}
    for cluster in clusters:
        res = pairs_cartesian(cluster, conf_cut_off, method, emb_dict, lookup, lengths)
        final_out.update(res)
    return final_out


def pairwise_df(final_out):
    records = []
    for (a, b), vals in final_out.items():
        record = {
            "pid1": a,
            "pid2": b,
            "cos": vals.get("cos"),
            "pen": vals.get("pen"),
            "conf_A": vals.get("conf_A"),
            "conf_B": vals.get("conf_B")
        }

        if "seed" in vals:
            record["seed_A"], record["seed_B"] = vals["seed"]
        records.append(record)

    return pd.DataFrame(records)


# --------------------------------
# Helper functions
# --------------------------------

def find_correct_path(dir_path, sp1, sp2, topk=1):
    """Locate RBH csv in a directory"""
    file_names = [
        f"{sp1}_vs_{sp2}@RBHtop{topk}.csv",
        f"{sp2}_vs_{sp1}@RBHtop{topk}.csv"
    ] 

    for fname in file_names:
        fpath = os.path.join(dir_path, fname)
        if os.path.isfile(fpath):
            return fpath
    return None


def preprocess_df(file_path, true_proteins=None):
    df = pd.read_csv(file_path)
    columns = list(df.columns)
    df.rename(columns={columns[0]: "pid1", columns[1]: "pid2", columns[2]: "score"}, inplace= True)
    if true_proteins is not None:
        df = df[
            (df["pid1"].isin(true_proteins)) &
            (df["pid2"].isin(true_proteins))
        ].reset_index(drop=True)
    df["pairs"] = df.apply(lambda row: tuple(sorted([row["pid1"], row["pid2"]])), axis=1)
    return df


# --------------------------------
# Benchmarking Functions
# --------------------------------

def get_vgnc_benchmark_stats(pred_file, ground_truth):
    # Build ground truth pairs
    ground_truth["pairs"] = ground_truth.apply(lambda row: tuple(sorted([row["pid1"], row["pid2"]])), axis=1)
    gt_pairs = set(ground_truth["pairs"])
    gt_proteins = set(ground_truth["pid1"]).union(set(ground_truth["pid2"]))

    # Build protein -> (species, family) lookup
    prot_info = {}
    for _, row in ground_truth.iterrows():
        prot_info[row["pid1"]] = {"species": row["sp1"], "family": row["fam1"]}
        prot_info[row["pid2"]] = {"species": row["sp2"], "family": row["fam2"]}

    # Build VGNC family presence per species
    vgnc_per_species = {}
    for prot, info in prot_info.items():
        vgnc_per_species.setdefault(info["species"], set()).add(info["family"])
        
    tp = 0
    fp = 0

    tp_lst = []
    fp_lst = []

    # Process predicted_pairs
    pred_filtered = pred_file[
            pred_file["pid1"].isin(gt_proteins) &
            pred_file["pid2"].isin(gt_proteins)
        ]

    pred_filtered["pairs"] = pred_filtered.apply(lambda row: tuple(sorted([row["pid1"], row["pid2"]])), axis=1)

    for _, row in pred_filtered.iterrows():
        pair = row["pairs"]
        if pair in gt_pairs:
            tp += 1
            tp_lst.append(pair)
        else:
            # Species - Family filter
            # All FPs are not totally wrong, so we check for a predicted pair (A,B)
            # we check if the gene family of A exist in species of B and vice versa.
            # if both gene family are known to exist in other species, we count the pair as fp.
            p1, p2 = pair
            sp1, fam1 = prot_info[p1]["species"], prot_info[p1]["family"]
            sp2, fam2 = prot_info[p2]["species"], prot_info[p2]["family"]

            id1_in_sp2 = fam1 in vgnc_per_species.get(sp2, set())
            id2_in_sp1 = fam2 in vgnc_per_species.get(sp1, set())
            if id1_in_sp2 and id2_in_sp1:
                fp += 1
                fp_lst.append(pair)
    
    all_tps = set(tp_lst)
    all_fps = set(fp_lst)
    all_fns = gt_pairs - all_tps
    fn = len(all_fns)

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "TP": tp,
        "TP_set": all_tps,
        "FP": fp,
        "FP_set": all_fps,
        "FN": fn,
        "FN_set": all_fns
    }


def get_benchmark_stats(ground_truth, pred_file):
    # Getting ground truth
    gt_proteins = set(ground_truth["pid1"]).union(set(ground_truth["pid2"]))
    gt_pairs = set([tuple(sorted([row["pid1"], row["pid2"]])) for _, row in ground_truth.iterrows()])

    tp = 0
    fp = 0

    # Process predicted_pairs
    pred_filtered = pred_file[
            pred_file["pid1"].isin(gt_proteins) &
            pred_file["pid2"].isin(gt_proteins)
        ]

    pred_filtered["pairs"] = pred_filtered.apply(lambda row: tuple(sorted([row["pid1"], row["pid2"]])), axis=1)
    pred_pairs = set(pred_filtered["pairs"])

    all_tps = pred_pairs & gt_pairs
    tp = len(all_tps)
    all_fps = pred_pairs - gt_pairs
    fp = len(all_fps)
    all_fns = gt_pairs - pred_pairs
    fn = len(all_fns)

    # Compute precision, recall and f1score
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "TP": tp,
        "TP_set": all_tps,
        "FP": fp,
        "FP_set": all_fps,
        "FN": fn,
        "FN_set": all_fns
    }


def print_info(result):
    print(f"TP: {result['TP']}")
    print(f"FN: {result['FN']}")
    print(f"FP: {result['FP']}")
    print(f"Recall: {result['recall']}")
    print(f"Precision: {result['precision']}")
    print(f"F1 score: {result['f1_score']}\n")

