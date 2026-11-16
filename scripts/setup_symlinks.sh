#!/bin/bash
# Symlinks shared datasets into data/, so nothing large ever gets copied into the repo.
# Edit the SHARED_* paths below to match where datasets actually live on the remote machine,
# then run: bash scripts/setup_symlinks.sh

set -e

SHARED_PTBXL="/shared/datasets/ptbxl"                 # <-- EDIT to actual path
SHARED_PHYSIONET2016="/shared/datasets/physionet2016" # <-- EDIT to actual path
SHARED_CHAPMAN="/shared/datasets/chapman_ningbo"       # <-- EDIT to actual path
SHARED_CODE15="/shared/datasets/code15"                # <-- EDIT to actual path
SHARED_CIRCOR="/shared/datasets/circor_digiscope"      # <-- EDIT to actual path

DATA_DIR="$(dirname "$0")/../data"

link() {
    local src=$1
    local name=$2
    if [ ! -e "$src" ]; then
        echo "WARNING: $src does not exist, skipping $name"
        return
    fi
    if [ -L "$DATA_DIR/$name" ]; then
        echo "$name already linked, skipping"
        return
    fi
    ln -s "$src" "$DATA_DIR/$name"
    echo "Linked $name -> $src"
}

link "$SHARED_PTBXL" "ptbxl"
link "$SHARED_PHYSIONET2016" "physionet2016"
link "$SHARED_CHAPMAN" "chapman_ningbo"
link "$SHARED_CODE15" "code15"
link "$SHARED_CIRCOR" "circor_digiscope"

echo ""
echo "Done. Verify with: ls -la $DATA_DIR"