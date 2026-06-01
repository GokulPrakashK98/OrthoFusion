#!/bin/bash

set -euo pipefail

# ============================================================
#  Download QfO 2022_02 release from EBI FTP
#  This script downloads the dataset into a local folder:
#      ./qfo_2022/
# ============================================================


# ---------------- Configuration ----------------
FTP_URL="https://ftp.ebi.ac.uk/pub/databases/reference_proteomes/previous_releases/qfo_release-2022_02/"
OUTDIR="$(pwd)/qfo_2022"


# ---------------- Setup ----------------
echo "[INFO] Downloading QfO 2022_02 release"
echo "[INFO] Source URL  : $FTP_URL"

mkdir -p "$OUTDIR"


# ---------------- Download ----------------
wget --recursive --no-parent --no-host-directories --cut-dirs=6 \
     --reject "index.html*" --continue --show-progress \
     --execute robots=off \
     --directory-prefix="$OUTDIR" "$FTP_URL"


# ---------------- Unzip ----------------
TAR_FILE=$(find "$OUTDIR" -maxdepth 1 -type f -name "*.tar.gz" | head -n 1 || true)

if [[ -n "$TAR_FILE" ]]; then
    echo "["INFO"] Extracting archive: $(basename "$TAR_FILE")"
    tar -xzf "$TAR_FILE" -C "$OUTDIR"
    echo "["INFO] Cleaning up tar archive..."
    rm -f "$TAR_FILE"
else
    echo "["INFO] No .tar.gz file found in $OUTDIR."
fi


# ---------------- Summary ----------------
echo "[INFO] Files saved under: $OUTDIR"
