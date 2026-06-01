#!/usr/bin/env nextflow
nextflow.enable.dsl=2

params.model_dir    = "/mnt/hpc-scratch/hpc-rd-knowledgedisc/ai_models/prostt5"
params.script_dir   = "/mnt/hpc-scratch/hpc-rd-knowledgedisc/fede/GitLab/orthofusion"
params.input_dir    = "/mnt/hpc-scratch/hpc-rd-knowledgedisc/fede/KWS_OrthoFusion/data"
params.output_dir   = "/mnt/hpc-scratch/hpc-rd-knowledgedisc/fede/GitLab/orthofusion/embeddings"
params.env_path     = "/mnt/beegfs/scratch/hpc-bioinf/fede/CONDA_ENV/orthofusion"
params.fasta_ext    = "fasta"


// -------------------------------------------------
// Process
// -------------------------------------------------
process GENERATE_EMBEDDINGS {

    label "prott5_embeddings"
    tag { fasta_file.baseName }

    // Only 2 tasks in parallel
    maxForks 2

    publishDir params.output_dir, mode: 'copy', overwrite: true

    input:
    path fasta_file

    output:
    path "${fasta_file.baseName}.h5"

    script:
    """
    set -euo pipefail

    . /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
    conda activate "${params.env_path}"

    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    echo "==== GENERATING EMBEDDINGS ===="
    echo "Input FASTA: ${fasta_file}"
    echo "Model dir  : ${params.model_dir}"
    echo "Output h5  : ${fasta_file.baseName}.h5"

    python "${params.script_dir}/generate_embeddings.py" \
        --fasta "${fasta_file}" \
        --model_dir "${params.model_dir}" \
        --h5 "${fasta_file.baseName}.h5"
    """
}


// -------------------------------------------------
// Workflow
// -------------------------------------------------
workflow {

    fasta_files = Channel.fromPath(
        "${params.input_dir}/*.${params.fasta_ext}",
        checkIfExists: true
    )

    GENERATE_EMBEDDINGS(fasta_files)
}