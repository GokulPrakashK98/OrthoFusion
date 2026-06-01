#!/bin/bash

set -e

. /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
conda activate /mnt/beegfs/scratch/hpc-bioinf/fede/CONDA_ENV/orthofusion

echo "Running Script..."
unset JAVA_HOME
unset JAVA_BIN_DIR
unset NXF_JAVA_HOME
unset _JAVA_OPTIONS
unset JAVA_OPTIONS
JH=/mnt/software/java/jdk/jdk-21.0.2/
export JAVA_HOME=$JH
export JAVA_BIN_DIR=$JH
export NXF_JAVA_HOME=$JH
echo "##INFO: JAVA_HOME" $JAVA_HOME
echo "##INFO: JAVA_BIN_DIR" $JAVA_HOME
echo "##INFO: NXF_JAVA_HOME" $NXF_JAVA_HOME
echo "##INFO: NXF_OPTS" $NXF_OPTS

/mnt/hpc-scratch/hpc-rd-knowledgedisc/fede/GitLab/orthofusion/nextflow/nextflow run /mnt/hpc-scratch/hpc-rd-knowledgedisc/fede/GitLab/orthofusion/nextflow/generate_embeddings.nf -profile cluster -c /mnt/hpc-scratch/hpc-rd-knowledgedisc/fede/GitLab/orthofusion/nextflow/nextflow.config
#/mnt/hpc-scratch/hpc-rd-knowledgedisc/gokul/Thesis/blastai/files_gokul/with_milvus_standalone/zscore_scripts/nextflow run /mnt/hpc-scratch/hpc-rd-knowledgedisc/gokul/Thesis/blastai/files_gokul/3di_translations/3di_search.nf -profile cluster -c /mnt/hpc-scratch/hpc-rd-knowledgedisc/gokul/Thesis/blastai/files_gokul/3di_translations/nextflow.config

