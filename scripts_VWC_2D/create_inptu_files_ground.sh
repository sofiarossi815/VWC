#!/bin/bash
FILES_DIR="/home/rossi/VWC/scripts_VWC_2D/input_files"
mkdir -p "$FILES_DIR"

DIR="/home/rossi/VWC/AGRISAR/ground"

if [ -d "$DIR" ]; then
    # -name "*${POL}*" ensures we only list files containing "VV"
    find "$DIR" -name "*.xlsx" -type f > "${FILES_DIR}/file_list_SSM.txt"
    echo "Created list for SSM."
else
    echo "ERROR: Could not find directory: $DIR"
fi

DIR="/home/rossi/VWC/AGRISAR/crop/biomass"

if [ -d "$DIR" ]; then
    # -name "*${POL}*" ensures we only list files containing "VV"
    find "$DIR" -name "*.xlsx" -type f > "${FILES_DIR}/file_list_VWC.txt"
    echo "Created list for VWC."
else
    echo "ERROR: Could not find directory: $DIR"
fi

DIR="/home/rossi/VWC/AGRISAR/remsens"

if [ -d "$DIR" ]; then
    # -name "*${POL}*" ensures we only list files containing "VV"
    find "$DIR" -name "*C*.xlsx" -type f > "${FILES_DIR}/file_list_remsens.txt"
    echo "Created list for sigma0."
else
    echo "ERROR: Could not find directory: $DIR"
fi


