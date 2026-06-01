#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/config.yaml"

# Parse config.yaml for env_path and code_dir
ENV_PATH=$(grep '^env_path:' "$CONFIG_FILE" | awk '{print $2}')
CODE_DIR=$(grep '^code_dir:' "$CONFIG_FILE" | awk '{print $2}')

. /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_PATH"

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
echo "##INFO: JAVA_BIN_DIR" $JAVA_BIN_DIR
echo "##INFO: NXF_JAVA_HOME" $NXF_JAVA_HOME
echo "##INFO: NXF_OPTS" $NXF_OPTS

PROFILE="cluster"
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -profile)
            PROFILE="$2"
            shift 2
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

echo "##INFO: Using profile: $PROFILE"
echo "##INFO: Extra args: ${ARGS[@]}"

"${CODE_DIR}/nextflow/nextflow" run \
    "${CODE_DIR}/orthofusion.nf" \
    -c "${CODE_DIR}/nextflow.config" \
    -profile "$PROFILE" \
    ${ARGS[@]}