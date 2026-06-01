#!/usr/bin/env nextflow

import groovy.yaml.YamlSlurper
import java.nio.file.Paths

params.config_file = "config.yaml"
def cfg = new YamlSlurper().parse(new File(params.config_file))

// helper function
def resolvePath = { base, path ->
    path.startsWith("/") ? path : Paths.get(base, path).toString()
}

nextflow.enable.dsl=2

params.prostt5_model       = cfg.foldseek_model
params.prott5_model        = cfg.protT5_dir
params.script_dir          = resolvePath(cfg.code_dir, cfg.scripts_dir)
params.input_dir           = resolvePath(cfg.work_dir, cfg.input_dir)

params.results_dir         = resolvePath(cfg.work_dir, cfg.results_dir)
params.outdb_dir           = resolvePath(cfg.work_dir, cfg.foldseekdb_dir)
params.outemb_dir          = resolvePath(cfg.work_dir, cfg.embedding_dir)
params.foldseekalign_dir   = resolvePath(cfg.work_dir, cfg.foldseekalign_dir)
params.fseeklog_dir        = resolvePath(cfg.work_dir, cfg.logs_dir)

params.env_path            = cfg.env_path
params.fasta_ext           = cfg.fasta_ext
params.sep                 = cfg.sep
params.postprocess_topk    = cfg.postprocess_topk

params.seed_topk           = cfg.seed_topk
params.neighborhood_topk   = cfg.neighborhood_topk
params.coverage_cutoff     = cfg.coverage_cutoff
params.overlap_cutoff      = cfg.overlap_cutoff
params.min_bitscore        = cfg.min_bitscore
params.enable_bestcross    = cfg.enable_bestcross
params.confidence_cutoff   = cfg.confidence_cutoff
params.tau_threshold       = cfg.tau_threshold
params.rho_threshold       = cfg.rho_threshold
params.alpha_strength      = cfg.alpha_strength

params.milvus_host         = cfg.milvus_host
params.milvus_port         = cfg.milvus_port
params.collection          = cfg.collection
params.model               = cfg.model




// ----------------------------------------------------
// Sanity Check
// ----------------------------------------------------
process SANITY_CHECK {
    label "sanity_check"
    tag "sanity_check"

    output:
    path "sanity_check.done"

    script:
    """
    set -euo pipefail

    python "${params.script_dir}/sanity_check.py" \
        --input_dir "${params.input_dir}" \
        --protT5_dir "${params.prott5_model}" \
        --milvus_host "${params.milvus_host}" \
        --milvus_port "${params.milvus_port}" \
        --embedding_dir "${params.outemb_dir}" \
        --foldseekdb_dir "${params.outdb_dir}" \
        --foldseekalign_dir "${params.foldseekalign_dir}" \
        --results_dir "${params.results_dir}" \
        --done_file "sanity_check.done"
    """
}

// ----------------------------------------------------
// Generate Embeddings
// ----------------------------------------------------
process GENERATE_EMBEDDINGS {
    label "prott5_embeddings"
    tag { db }

    maxForks 2
    publishDir params.outemb_dir, mode: 'copy', overwrite: true

    input:
    tuple val(db), val(db_padded), path(fasta_file)

    output:
    path "${db}.h5"

    script:
    """
    set -euo pipefail

    mkdir -p "${params.outemb_dir}"
    OUT_FILE="${db}.h5"
    FINAL_PATH="${params.outemb_dir}/${db}.h5"

    if [ -f "\$FINAL_PATH" ]; then
        echo "[INFO] Embedding already exists: \$FINAL_PATH"
        ln -s "\$FINAL_PATH" "\$OUT_FILE"
    else
        . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
        conda activate "${params.env_path}"

        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

        echo "==== GENERATING EMBEDDINGS ===="
        echo "Input FASTA : ${fasta_file}"
        echo "ID          : ${db}"
        echo "Model dir   : ${params.prott5_model}"
        echo "Output h5   : ${db}.h5"

        python "${params.script_dir}/generate_protT5_embeddings.py" \
            --fasta "${fasta_file}" \
            --model_dir "${params.prott5_model}" \
            --h5 "\$OUT_FILE"
    fi
    """
}


// ----------------------------------------------------
// Milvus Initialization
// ----------------------------------------------------
process INIT_MILVUS {
    label "milvus_initialization"
    tag "init_milvus"

    input:
    path h5_file

    output:
    path "milvus_init.done"

    script:
    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    python "${params.script_dir}/init_milvus.py" \
        --h5_file "${h5_file}" \
        --collection "${params.collection}" \
        --metric "COSINE" \
        --index_type "HNSW" \
        --host "${params.milvus_host}" \
        --port "${params.milvus_port}" \
        --normalize

    touch milvus_init.done
    """
}


// ----------------------------------------------------
// Milvus Upload
// ----------------------------------------------------
process UPLOAD_MILVUS {
    label "milvus_upload"
    tag { h5_file.baseName }

    input:
    tuple path(h5_file), path(init_done)

    output:
    tuple val(h5_file.baseName), path("${h5_file.baseName}.milvus.upload.done")

    script:
    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    python "${params.script_dir}/milvus_upload.py" \
        --h5_file "${h5_file}" \
        --collection "${params.collection}" \
        --model "${params.model}" \
        --host "${params.milvus_host}" \
        --port "${params.milvus_port}" \
        --normalize

    touch "${h5_file.baseName}.milvus.upload.done"
    """
}


// ----------------------------------------------------
// Foldseek DB Creation
// ----------------------------------------------------
process FOLDSEEK_CREATEDB {
    label "foldseek_createdb"
    tag { db }

    maxForks 2

    input:
    tuple val(db), val(db_padded), path(fasta_file)

    output:
    tuple val(db), val(db_padded), path("${db}.done")

    script:
    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    mkdir -p "${params.outdb_dir}"
    mkdir -p "${params.fseeklog_dir}"

    echo "==== CREATING FOLDSEEK DB ===="
    echo "Input FASTA : ${fasta_file}"
    echo "DB name     : ${db}"
    echo "Padded DB   : ${db_padded}"
    echo "Output dir  : ${params.outdb_dir}"

    python "${params.script_dir}/foldseek_createdb.py" \
        "${fasta_file}" \
        --model "${params.prostt5_model}" \
        --out_dir "${params.outdb_dir}" \
        --log_dir "${params.fseeklog_dir}" \
        --gpu

    touch "${db}.done"
    """
}


// ----------------------------------------------------
// Foldseek Inter Alignments
// ----------------------------------------------------
process FOLDSEEK_INTER {
    label "inter_alignments"
    tag { "${query_db} vs ${target_db}" }

    maxForks 2
    // publishDir { "${params.foldseekalign_dir}/inter_alignments" }, mode: 'copy', overwrite: true

    input:
    tuple val(query_db), val(query_db_padded), val(target_db), val(target_db_padded)
    
    output:
    tuple path("${query_db}_vs_${target_db}.m8"), path("${target_db}_vs_${query_db}.m8")

    script:
    def query_db_path         = "${params.outdb_dir}/${query_db}/${query_db}"
    def query_db_padded_path  = "${params.outdb_dir}/${query_db}/${query_db_padded}"
    def target_db_path        = "${params.outdb_dir}/${target_db}/${target_db}"
    def target_db_padded_path = "${params.outdb_dir}/${target_db}/${target_db_padded}"

    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    mkdir -p "${params.foldseekalign_dir}/inter_alignments"

    echo "==== FOLDSEEK INTER ALIGNMENTS ===="
    echo "Forward: ${query_db_path} vs ${target_db_padded_path}"
    echo "Reverse: ${target_db_path} vs ${query_db_padded_path}"

    foldseek search "${query_db_path}" "${target_db_padded_path}" "${query_db}_vs_${target_db}" tmp_fwd --gpu 1 --threads 8 --remove-tmp-files 1
    foldseek convertalis "${query_db_path}" "${target_db_padded_path}" "${query_db}_vs_${target_db}" "${query_db}_vs_${target_db}.m8"

    foldseek search "${target_db_path}" "${query_db_padded_path}" "${target_db}_vs_${query_db}" tmp_rev --gpu 1 --threads 8 --remove-tmp-files 1
    foldseek convertalis "${target_db_path}" "${query_db_padded_path}" "${target_db}_vs_${query_db}" "${target_db}_vs_${query_db}.m8"    
    """
}


// ----------------------------------------------------
// Foldseek Intra Alignments
// ----------------------------------------------------
process FOLDSEEK_INTRA {
    label "intra_alignments"
    tag { "${db} vs ${db}" }

    maxForks 2
    publishDir { "${params.foldseekalign_dir}/intra_alignments" }, mode: 'copy', overwrite: true

    input:
    tuple val(db), val(db_padded)

    output:
    path "${db}_vs_${db}.m8"

    script:
    def query_db_path = "${params.outdb_dir}/${db}/${db}"
    def target_db_path = "${params.outdb_dir}/${db}/${db_padded}"

    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    mkdir -p "${params.foldseekalign_dir}/intra_alignments"

    echo "==== FOLDSEEK INTRA ALIGNMENTS ===="
    echo "Query DB path : ${query_db_path}"
    echo "Target DB path: ${target_db_path}"

    foldseek search "${query_db_path}" "${target_db_path}" "${db}_vs_${db}" tmp_intra --gpu 1 --threads 8 --remove-tmp-files 1
    foldseek convertalis "${query_db_path}" "${target_db_path}" "${db}_vs_${db}" "${db}_vs_${db}.m8"    
    """
}


// ----------------------------------------------------
// Foldseek Intra Cache Building
// ----------------------------------------------------
process BUILD_INTRA_CACHE {
    label "build_intra_cache"
    tag { species }

    publishDir { "${params.results_dir}/intra_cache" }, mode: 'copy', overwrite: true

    input:
    tuple val(species), path(intra_m8)

    output:
    tuple val(species), path("${species}.joblib")

    script:
    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    python "${params.script_dir}/built_cache_lookup.py" \
        --intra_m8 "${intra_m8}" \
        --species "${species}" \
        --out_dir .
    """
}

// ----------------------------------------------------
// Foldseek Inter Alignments Postprocessing
// ----------------------------------------------------
process FOLDSEEK_POSTPROCESS {
    label "postprocess_inter_alignments"
    tag { "${fwd_m8.baseName} + ${rev_m8.baseName}" }

    publishDir { "${params.foldseekalign_dir}/inter_alignments" }, mode: 'copy', overwrite: true

    input:
    tuple path(fwd_m8), path(rev_m8)

    output:
    tuple path("${fwd_m8.baseName}.top${params.postprocess_topk}.m8"), 
          path("${rev_m8.baseName}.top${params.postprocess_topk}.m8")
    
    script:
    """
    set -euo pipefail

    echo "==== FOLDSEEK TOPK FILTERING ===="
    echo "Forward file : ${fwd_m8}"
    echo "Reverse file : ${rev_m8}"
    echo "Top-k      : ${params.postprocess_topk}"

    python "${params.script_dir}/postprocess_alignments.py" \
        --file "${fwd_m8}" \
        --out_dir . \
        --topk "${params.postprocess_topk}"

    python "${params.script_dir}/postprocess_alignments.py" \
        --file "${rev_m8}" \
        --out_dir . \
        --topk "${params.postprocess_topk}"
    """
}


// ----------------------------------------------------
// Foldseek RBH --> Seed and Neighborhood
// ----------------------------------------------------
process FOLDSEEK_RBH {
    label "foldseek_rbh"
    tag { "${sp1} vs ${sp2} | top${topk} | ${rbh_label}" }

    publishDir { "${params.results_dir}/rbh_foldseek/${rbh_label}" }, mode: 'copy', overwrite: true

    input:
    tuple val(sp1), val(sp2), path(ab_m8), path(ba_m8), val(topk), val(rbh_label)

    output:
    tuple val(sp1), val(sp2), val(rbh_label), path("${sp1}_vs_${sp2}@RBHtop${topk}_foldseek.csv")
    
    script:

    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    echo "==== FOLDSEEK RBH ===="
    echo "AB file : ${ab_m8}"
    echo "BA file : ${ba_m8}"
    echo "sp1     : ${sp1}"
    echo "sp2     : ${sp2}"
    echo "top-k   : ${topk}"
    echo "label   : ${rbh_label}"

    python "${params.script_dir}/foldseek_rbh.py" \
        --ab_m8 "${ab_m8}" \
        --ba_m8 "${ba_m8}" \
        --sp1 "${sp1}" \
        --sp2 "${sp2}" \
        --proteome_map "${params.results_dir}/mappings/proteome_protein_map.json" \
        --length_map "${params.results_dir}/mappings/protein_metadata.db" \
        --cov_cutoff "${params.coverage_cutoff}" \
        --over_cutoff "${params.overlap_cutoff}" \
        --min_bitscore "${params.min_bitscore}" \
        --topk "${topk}" \
        --out_dir .
    """
}


// ----------------------------------------------------
// Embeddings RBH --> Seed and Neighborhood
// ----------------------------------------------------
process PROTT5_RBH {
    label "prott5_rbh"
    tag { "${proteome_A} vs ${proteome_B} | top${topk} | ${rbh_label}" }

    publishDir { "${params.results_dir}/rbh_embeddings/${rbh_label}" }, mode: 'copy', overwrite: true

    input:
    tuple val(proteome_A), val(proteome_B), path(done_A), path(done_B), val(topk), val(rbh_label)

    output:
    tuple val(proteome_A), val(proteome_B), val(rbh_label), path("${proteome_A}_vs_${proteome_B}@RBHtop${topk}_prott5.csv")

    script:
    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    echo "==== MILVUS RBH ===="
    echo "proteome_A : ${proteome_A}"
    echo "proteome_B : ${proteome_B}"
    echo "topk      : ${topk}"
    echo "label      : ${rbh_label}"

    python "${params.script_dir}/embeddings_rbh.py" \
        --proteome_A "${proteome_A}" \
        --proteome_B "${proteome_B}" \
        --protein_mapping "${params.results_dir}/mappings/proteome_protein_map.json" \
        --collection "${params.collection}" \
        --host "${params.milvus_host}" \
        --port "${params.milvus_port}" \
        --topk "${topk}" \
        --out_dir .
    """
}


// ----------------------------------------------------
// Ortholog Detection 
// ----------------------------------------------------
process ORTHOLOG_DETECTION {
    label "ortholog_detection"
    tag { "${sp1} vs ${sp2}" }

    publishDir { "${params.results_dir}/pairwise_orthologs" }, mode: 'copy', overwrite: true

    input:
    tuple val(sp1), val(sp2),
        path(fseek_seed),
        path(fseek_neigh),
        path(prott5_seed),
        path(prott5_neigh),
        path(intra_cache_a),
        path(intra_cache_b)

    output:
    tuple val(sp1), val(sp2),
        path("${sp1}_vs_${sp2}@foldseek.csv"),
        path("${sp1}_vs_${sp2}@prott5.csv"),
        path("${sp1}_vs_${sp2}@union.csv"),
        path("${sp1}_vs_${sp2}@intersection.csv")


    script:
    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    python "${params.script_dir}/ortholog_detection.py" \
        --sp1 "${sp1}" \
        --sp2 "${sp2}" \
        --prott5_seed "${prott5_seed}" \
        --fseek_seed "${fseek_seed}" \
        --prott5_neigh "${prott5_neigh}" \
        --fseek_neigh "${fseek_neigh}" \
        --mapping_db "${params.results_dir}/mappings/protein_metadata.db" \
        --intra_cache_a "${intra_cache_a}" \
        --intra_cache_b "${intra_cache_b}" \
        --out_dir . \
        --conf_cut_off "${params.confidence_cutoff}" \
        --tau "${params.tau_threshold}" \
        --rho "${params.rho_threshold}" \
        --alpha "${params.alpha_strength}" \
        ${params.enable_bestcross ? '--enable_bestcross' : ''} \
        --milvus_host "${params.milvus_host}" \
        --milvus_port "${params.milvus_port}" \
        --collection "${params.collection}"
    """
}



// ----------------------------------------------------
// OrthoFusion Workflow
// ----------------------------------------------------
workflow {

    // Run sanity check 
    sanity_done = SANITY_CHECK()


    // Create Foldseek DBs and generate embeddings
    fasta_files = Channel
        .fromPath("${params.input_dir}/*.${params.fasta_ext}", checkIfExists: true)
        .map { file ->
            def db = file.baseName
            def db_padded = "${db}_padded"
            tuple(db, db_padded, file)
        }
    
    fasta_after_sanity = fasta_files
        .combine(sanity_done)
        .map { db, db_padded, file, done ->
            tuple(db, db_padded, file)
    }

    db_ready = FOLDSEEK_CREATEDB(fasta_after_sanity)
    h5_ready = GENERATE_EMBEDDINGS(fasta_after_sanity)


    // Initialize Milvus and upload embeddings
    first_h5 = h5_ready.first()
    milvus_init = INIT_MILVUS(first_h5)

    upload_inputs = h5_ready.combine(milvus_init)
    upload_ready = UPLOAD_MILVUS(upload_inputs)


    // Create Foldseek inter and intra pairs
    inter_pairs = db_ready
        .combine(db_ready)
        .filter { row -> row[0] < row[3] }
        .map { qdb, qpad, qdone, tdb, tpad, tdone ->
        tuple(qdb, qpad, tdb, tpad)
    }

    intra_pairs = db_ready
        .map { db, db_padded, db_done ->
            tuple(db, db_padded)
    }


    // Run foldseek intra alignments
    intra_alignments = FOLDSEEK_INTRA(intra_pairs)


    // Build intra cache from intra alignments
    intra_cache_inputs = intra_alignments
        .map { intra_m8 ->
            def species = intra_m8.baseName.split("_vs_")[0]
            tuple(species, intra_m8)
        }
    intra_cache_ready = BUILD_INTRA_CACHE(intra_cache_inputs)


    // Run foldseek inter alignments
    inter_alignments = FOLDSEEK_INTER(inter_pairs)


    // Postprocess inter alignments
    inter_postprocessed = FOLDSEEK_POSTPROCESS(inter_alignments)


    // Generate Foldseek RBH
    fseek_seed_rbh_inputs = inter_postprocessed
        .map { ab_m8, ba_m8 ->
            def ab_name = ab_m8.baseName
                .replaceFirst(/\.m8$/, '')
                .replaceFirst(/\.top\d+$/, '')
            def sp1 = ab_name.split("_vs_")[0]
            def sp2 = ab_name.split("_vs_")[1]
            def topk = params.seed_topk
            def rbh_label = "seed"
            tuple(sp1, sp2, ab_m8, ba_m8, topk, rbh_label)
        }
    
    fseek_neighborhood_rbh_inputs = inter_postprocessed
        .map { ab_m8, ba_m8 ->
            def ab_name = ab_m8.baseName
                .replaceFirst(/\.m8$/, '')
                .replaceFirst(/\.top\d+$/, '')
            def sp1 = ab_name.split("_vs_")[0]
            def sp2 = ab_name.split("_vs_")[1]
            def topk = params.neighborhood_topk
            def rbh_label = "neighborhood"
            tuple(sp1, sp2, ab_m8, ba_m8, topk, rbh_label)
        }
    
    fseek_rbh_inputs = fseek_seed_rbh_inputs.mix(fseek_neighborhood_rbh_inputs)
    fseek_rbh_result = FOLDSEEK_RBH(fseek_rbh_inputs)


    // Create embeddings inter pairs
    embed_inter_pairs = upload_ready
        .combine(upload_ready)
        .filter { row -> row[0] < row[2] }
        .map { proteome_A, done_A, proteome_B, done_B ->
            tuple(proteome_A, proteome_B, done_A, done_B)
    }


    // Generate Milvus RBH
    embed_seed_rbh_inputs = embed_inter_pairs
        .map { proteome_A, proteome_B, done_A, done_B ->
            def topk = params.seed_topk
            def rbh_label = "seed"
            tuple(proteome_A, proteome_B, done_A, done_B, topk, rbh_label)
        }

    embed_neighborhood_rbh_inputs = embed_inter_pairs
        .map { proteome_A, proteome_B, done_A, done_B ->
            def topk = params.neighborhood_topk
            def rbh_label = "neighborhood"
            tuple(proteome_A, proteome_B, done_A, done_B, topk, rbh_label)
        }

    embed_rbh_inputs = embed_seed_rbh_inputs.mix(embed_neighborhood_rbh_inputs)
    prott5_rbh_result = PROTT5_RBH(embed_rbh_inputs)


    // ----------   Run ortholog detection    ----------

    // Foldseek Seed and Neighborhood
    fseek_seed = fseek_rbh_result
        .filter { sp1, sp2, label, csv -> label == "seed" }
        .map { sp1, sp2, label, csv -> tuple([sp1, sp2], csv) }

    fseek_neigh = fseek_rbh_result
        .filter { sp1, sp2, label, csv -> label == "neighborhood" }
        .map { sp1, sp2, label, csv -> tuple([sp1, sp2], csv) }

    // Embeddings Seed and Neighborhood
    prott5_seed = prott5_rbh_result
        .filter { sp1, sp2, label, csv -> label == "seed" }
        .map { sp1, sp2, label, csv -> tuple([sp1, sp2], csv) }

    prott5_neigh = prott5_rbh_result
        .filter { sp1, sp2, label, csv -> label == "neighborhood" }
        .map { sp1, sp2, label, csv -> tuple([sp1, sp2], csv) }

    // Join Seed and Neighborhood results
    seed_join = fseek_seed.join(prott5_seed)
        .map { key, fseek_seed_csv, prott5_seed_csv ->
            tuple(key, fseek_seed_csv, prott5_seed_csv)
        }

    neigh_join = fseek_neigh.join(prott5_neigh)
        .map { key, fseek_neigh_csv, prott5_neigh_csv ->
            tuple(key, fseek_neigh_csv, prott5_neigh_csv)
        }

    rbh_join = seed_join.join(neigh_join)
        .map { key, fseek_seed_csv, prott5_seed_csv, fseek_neigh_csv, prott5_neigh_csv ->
            def sp1 = key[0]
            def sp2 = key[1]
            tuple(sp1, sp2, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv)
        }
    
    // Join with intra cache
    cache_by_species = intra_cache_ready
        .map { species, cache_file -> tuple(species, cache_file) }

    with_cache_a = rbh_join
        .map { sp1, sp2, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv ->
            tuple(sp1, sp2, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv)
        }
        .combine(cache_by_species, by: 0)
        .map { sp1, sp2, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv, intra_cache_a ->
            tuple(sp1, sp2, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv, intra_cache_a)
        }

    ortholog_inputs = with_cache_a
        .map { sp1, sp2, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv, intra_cache_a ->
            tuple(sp2, sp1, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv, intra_cache_a)
        }
        .combine(cache_by_species, by: 0)
        .map { sp2, sp1, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv, intra_cache_a, intra_cache_b ->
            tuple(sp1, sp2, fseek_seed_csv, fseek_neigh_csv, prott5_seed_csv, prott5_neigh_csv, intra_cache_a, intra_cache_b)
        }

    // Run ortholog detection
    ortholog_detection = ORTHOLOG_DETECTION(ortholog_inputs)

}


