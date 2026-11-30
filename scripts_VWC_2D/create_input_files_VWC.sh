#!/bin/bash

# --- Configuration ---
FILES_DIR="/home/rossi/VWC/scripts_VWC_2D/input_files"
mkdir -p "$FILES_DIR"
LABEL_RUN="N_4_iterative"

POL="VV"
POL_MIN="vv"
BAND="L"

# Base search folder
SEARCH_BASE="/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06"

# --- Execution ---

echo "Listing file paths for Band: $BAND, Pol: $POL..."

# VWC start C+L
DIR_VEG_start="/home/rossi/VWC/AGRISAR/run_${LABEL_RUN}/VWC_outputs_${BAND}"

if [ -d "$DIR_VEG_start" ]; then
    find "$DIR_VEG_start" -name "*_${POL}_*.tif" -type f > "${FILES_DIR}/file_list_VWC_${BAND}_${POL}_${LABEL_RUN}.txt"
    echo "Created list for VWC start."
else
    echo "ERROR: Could not find directory: $DIR_VEG_start"
fi
