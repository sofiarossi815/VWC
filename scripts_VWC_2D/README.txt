################# VERSIONE del codice per la stima di SSM su DEMMIN ############################
tutti gli script sono contenuti nella directory: /home/rossi/VWC/scripts_VWC_2D

- Generazione dei file di testo contenenti i file di input per gli script successivi -> create_input_files.sh
	i file .txt sono salvati nella directory /home/rossi/VWC/scripts_VWC_2D/input_files

- Generazione delle mappe di alpha^2 minimo -> alpha_min_maps.py
	le mappe sono poi salvate nella directory seguente per essere usate in SMOSAR /ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_Fields/DEMMIN_{band}_Band/

- Calcolo delle mappe di VWC con combinazione della banda C ed L -> main_VWC_C_L.py
	le mappe di VWC sono poi salvate nelle seguenti directory:
	/home/rossi/VWC/AGRISAR/run_{label_run}/VWC_outputs_start_C_L
	/home/rossi/VWC/AGRISAR/run_{label_run}/VWC_outputs_end_C_L

- Estrazione delle medie a scala di campo -> extract_stats_VWC.py
	i file .xlsx sono poi salvati in /home/rossi/VWC/AGRISAR/run_{label_run}/

- Scatter plot e plot nel tempo -> scatter_plot_simple.py










