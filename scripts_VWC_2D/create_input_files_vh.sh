#!/bin/bash

# --- Configuration ---
FILES_DIR="/home/rossi/VWC/scripts_VWC_2D/input_files"
mkdir -p "$FILES_DIR"
LABEL_RUN="N_4"

POL="VH"
POL_MIN="vh"
BAND="C"

# Base search folder
SEARCH_BASE="/home/rossi/mnt/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06"

# --- Execution ---

echo "Listing file paths for Band: $BAND, Pol: $POL..."

# Sigma0
# CHECK: Does your folder on disk end in '_10m' or not? I have included it here.
DIR_SIGMA="${SEARCH_BASE}/Images_ESAR/Demmin_${BAND}_band_dates_sigma0_v1_10m"

if [ -d "$DIR_SIGMA" ]; then
    # -name "*${POL}*" ensures we only list files containing "VV"
    find "$DIR_SIGMA" -name "*${POL}*.dat" -type f > "${FILES_DIR}/file_list_sigma0_${BAND}_${POL}.txt"
    echo "Created list for Sigma0."
else
    echo "ERROR: Could not find directory: $DIR_SIGMA"
fi
