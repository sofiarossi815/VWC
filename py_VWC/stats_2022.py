import os
import glob
import geopandas as gpd
import pandas as pd
from rasterstats import zonal_stats
import rasterio

# --- CONFIGURAZIONE PERCORSI ---
# Percorso del file vettoriale di input (es. Shapefile o GeoPackage)
percorso_vettore_input = "/ocean/projects/ASI_SARAGRI_multimission_multifrequency/ground_data/ApulianTavoliere/SARAGRI_campagna2022/2022_FRUMENTO/FRUMENTO.shp"

# Cartella contenente i file raster (es. formato .tif) della serie temporale
cartella_raster = "/home/rossi/VWC/output_VWC/ApulianTav/output_VWC_S1_D124_0.1/"

# Percorso di salvataggio del file Shapefile risultante
percorso_vettore_output = "/home/rossi/VWC/risultati_statistiche.shp"
# -------------------------------

# Definire l'anno di interesse per il filtraggio
anno_target = 2022
# --------------------------------

def elabora_serie_temporale_filtrata():
    print("Fase 1: Ricerca e catalogazione dei file raster...")

    # 1. Ricerca di tutti i file che rispettano il pattern specificato
    pattern_ricerca = os.path.join(cartella_raster, "VWC_*.tif")
    lista_file = glob.glob(pattern_ricerca)

    if not lista_file:
        print(f"Errore: Nessun file trovato con il pattern {pattern_ricerca}")
        return

    # 2. Creazione della struttura dati per la tabella
    dati_file = []

    for filepath in lista_file:
        # Estrazione del nome del file senza il percorso e senza l'estensione (.tif)
        nome_file = os.path.basename(filepath)
        nome_senza_est = os.path.splitext(nome_file)[0]

        # Estrazione della data (ultimi 8 caratteri: YYYYMMDD)
        data_str = nome_senza_est[-8:]

        # Estrazione di anno, mese e giorno tramite indicizzazione della stringa (slicing)
        anno = int(data_str[0:4])
        mese = int(data_str[4:6])
        giorno = int(data_str[6:8])

        # Aggiunta dei dati estratti alla lista
        dati_file.append({
            'anno': anno,
            'mese': mese,
            'giorno': giorno,
            'data': data_str,
            'filepath': filepath
        })

    # Creazione del DataFrame (tabella) tramite pandas
    df_raster = pd.DataFrame(dati_file)

    print(f"Trovati {len(df_raster)} file totali nella cartella.")

    # 3. Filtraggio e ordinamento della tabella
    print(f"Fase 2: Filtraggio dei dati per l'anno {anno_target} e ordinamento...")

    # Selezione dei soli record corrispondenti all'anno di interesse
    df_filtrato = df_raster[df_raster['anno'] == anno_target].copy()

    if df_filtrato.empty:
        print(f"Attenzione: Nessun file trovato per l'anno {anno_target}.")
        return
    print(df_filtrato)
    # Ordinamento cronologico basato sulla colonna 'data'
    df_ordinato = df_filtrato.sort_values(by='data').reset_index(drop=True)
    print(f"File selezionati per l'analisi: {len(df_ordinato)}")

    # 4. Lettura del vettore e calcolo delle statistiche
    print("Fase 3: Avvio dell'analisi spaziale...")
    gdf = gpd.read_file(percorso_vettore_input)

    # NOVITÀ: Estrazione del CRS e del valore NoData dal primo raster della lista
    percorso_primo_raster = df_ordinato.iloc[0]['filepath']
    with rasterio.open(percorso_primo_raster) as src:
        crs_raster = src.crs
        nodata_value = src.nodata

    print(f"Sistema di Riferimento del Raster: {crs_raster}")
    print(f"Sistema di Riferimento del Vettore: {gdf.crs}")

    # NOVITÀ: Controllo e Riproiezione del vettore se i CRS non coincidono
    if gdf.crs != crs_raster:
        print(f"Attenzione: CRS discordanti. Riproiezione del vettore in {crs_raster}...")
        gdf = gdf.to_crs(crs_raster)

    # Iterazione riga per riga sulla tabella filtrata e ordinata
    for indice, riga in df_ordinato.iterrows():
        percorso_corrente = riga['filepath']
        data_corrente = riga['data']

        # Definizione del nome della colonna (es. '20220307_m')
        nome_colonna = f"{data_corrente}_m"
        print(f"Calcolo statistiche per: VWC_{data_corrente} -> Colonna: {nome_colonna}")

        # Esecuzione della statistica zonale
        statistiche = zonal_stats(
            vectors=gdf,
            raster=percorso_corrente,
            stats="mean",
            geojson_out=False
        )

        # Assegnazione dei risultati al GeoDataFrame
        valori_medi = [elemento['mean'] for elemento in statistiche]

        gdf[nome_colonna] = valori_medi
    print(gdf)
    # 5. Esportazione del risultato finale
    print("\nFase 4: Salvataggio del file Shapefile...")
    gdf.to_file(percorso_vettore_output, driver="ESRI Shapefile")
    print(f"Operazione completata. File salvato in: {percorso_vettore_output}")

# Avvio dello script
if __name__ == "__main__":
    elabora_serie_temporale_filtrata()
