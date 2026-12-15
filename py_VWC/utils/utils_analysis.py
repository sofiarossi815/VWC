import os
import re
import sys
import time
import logging
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress, pearsonr, t, spearmanr
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
import sqlite3
import geopandas as gpd
import seaborn as sns
import plotly.express as px
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.interpolate import interp1d
import plotly.graph_objects as go
import plotly.express as px
import random
from scipy.stats import gaussian_kde

############################################
# -------------- FUNCTIONS -----------------
############################################


def get_crop_data(DB_NAME, site, year):
    conn = sqlite3.connect(DB_NAME)

    # --- DATAFRAME SHAPEFILE CROP (Filtro su Sito e Anno) ---
    query_shape = '''
        SELECT year, filepath, site
        FROM shape_crop
        WHERE site = ? AND year = ?
    '''
    df_shape = pd.read_sql_query(query_shape, conn, params=[site, year])

    # --- DATAFRAME RASTER CROP (Filtro su Sito e Anno) ---
    query_raster = '''
        SELECT year, filepath, site
        FROM raster_crop
        WHERE site = ? AND year = ?
    '''

    df_raster = pd.read_sql_query(query_raster, conn, params=[site, year])
    conn.close()
    return df_shape, df_raster


'''
Funzione per identificare i campi in cui la correlazione è statisticamente significativa e ricavare poi l'istogramma finale delle correlazioni su quei campi
'''

def analisi_statistica(df_results):
    print("--- ANALISI STATISTICA GLOBALE ---")

    # Rimuoviamo eventuali record con correlazioni nulle (es. dati insufficienti)
    df_valid = df_results.dropna(subset=['corr_standard', 'p_standard']).copy()

    totale_campi = len(df_valid)

    # Filtraggio per significatività (p-value < 0.05)
    soglia_p = 0.05
    df_sig = df_valid[df_valid['p_standard'] < soglia_p]
    campi_sig = len(df_sig)

    print(f"Campi analizzati con dati sufficienti: {totale_campi}")
    print(f"Campi con correlazione significativa (p < {soglia_p}): {campi_sig} ({(campi_sig/totale_campi)*100:.2f}%)")

    # Istogramma della distribuzione delle correlazioni
    plt.figure(figsize=(8, 5))
    sns.histplot(df_sig['corr_standard'], bins=20, kde=True, color='teal')
    plt.axvline(df_sig['corr_standard'].mean(), color='red', linestyle='--', label=f"Media: {df_sig['corr_standard'].mean():.2f}")
    plt.title('Distribuzione dei Coefficienti di Correlazione (Campi Significativi)')
    plt.xlabel('Correlazione (Pearson)')
    plt.ylabel('Frequenza')
    plt.legend()
    plt.tight_layout()
    plt.show()

    return df_sig # Restituisce solo i campi significativi per le analisi successive

'''
Funzione per valutare se la dimensione del campo ha un impatto sulla correlazione
'''

def analisi_sensibilita(df_sig):
    print("--- ANALISI DI SENSIBILITÀ ---")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Dimensione del campo vs Correlazione
    sns.scatterplot(data=df_sig, x='n_pixels', y='corr_standard', alpha=0.6, ax=axes[0], color='royalblue')
    axes[0].set_title('Impatto della Dimensione del Campo')
    axes[0].set_xlabel('Numero di Pixel')
    axes[0].set_ylabel('Correlazione VWC - VH/VV')
    # Aggiunta di una linea di tendenza
    sns.regplot(data=df_sig, x='n_pixels', y='corr_standard', scatter=False, ax=axes[0], color='darkorange')

    # Numero di date vs Correlazione
    sns.scatterplot(data=df_sig, x='n_dates', y='corr_standard', alpha=0.6, ax=axes[1], color='forestgreen')
    axes[1].set_title('Impatto della Disponibilità Temporale')
    axes[1].set_xlabel('Numero di Date Valide')
    axes[1].set_ylabel('Correlazione VWC - VH/VV')

    plt.tight_layout()
    plt.show()

'''
Funzione per l'analisi spaziale delle correlazioni
'''

def analisi_spaziale(df_results, gdf_shape):
    print("--- ANALISI SPAZIALE ---")

    # Merge tra le geometrie e i risultati di correlazione
    # Manteniamo 'left' per vedere anche i campi senza dati (che appariranno grigi)
    gdf_merged = gdf_shape.merge(df_results[['RASTER_ID', 'corr_standard', 'p_standard']],
                                 on='RASTER_ID',
                                 how='left')

    # Creiamo una colonna specifica per la mappa:
    # Nascondiamo le correlazioni non significative (impostandole a NaN)
    gdf_merged['corr_sig'] = np.where(gdf_merged['p_standard'] < 0.05, gdf_merged['corr_standard'], np.nan)

    # Plotting
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Disegniamo i campi di background (senza dati o non significativi)
    gdf_merged.plot(ax=ax, color='lightgrey', edgecolor='white', linewidth=0.5)

    # Disegniamo i campi con correlazione significativa
    # La colormap 'RdYlGn' mappa i valori negativi in rosso e positivi in verde
    gdf_merged.dropna(subset=['corr_sig']).plot(
        column='corr_sig',
        aspect='equal',
        ax=ax,
        cmap='RdYlGn',
        legend=True,
        legend_kwds={'label': "Correlazione VWC - VH/VV", 'orientation': "vertical"},
        edgecolor='black',
        linewidth=0.5
    )

    plt.title('Distribuzione Spaziale delle Correlazioni Significative')
    ax.set_axis_off() # Rimuove le coordinate degli assi per un aspetto più pulito
    plt.tight_layout()
    plt.show()


'''
Funzione per valutare l'influenza della SSM
'''

def plot_analisi_suolo(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # GRAFICO 1: Correlazione Standard vs Correlazione Parziale
    # Se i punti cadono sulla linea tratteggiata (1:1), il suolo non ha alcun effetto.
    # Se i punti scendono drasticamente verso lo zero, il suolo stava "drogando" il risultato.
    sns.scatterplot(data=df, x='corr_standard', y='corr_parziale', alpha=0.7, ax=axes[0], color='indigo')

    # Aggiungiamo la linea di identità (x=y)
    min_val = min(df['corr_standard'].min(), df['corr_parziale'].min())
    max_val = max(df['corr_standard'].max(), df['corr_parziale'].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Nessun effetto SSM (1:1)')

    axes[0].set_title('Robustezza al Suolo: Correlazione Standard vs Parziale')
    axes[0].set_xlabel('Correlazione Standard (Ignorando SSM)')
    axes[0].set_ylabel('Correlazione Parziale (Isolando VWC)')
    axes[0].legend()

    # GRAFICO 2: Chi domina il segnale radar? VWC vs SSM
    # Confrontiamo quanto il radar è sensibile alla pianta rispetto a quanto è sensibile al suolo
    sns.kdeplot(data=df['corr_standard'], fill=True, ax=axes[1], label='Sensibilità a VWC (Standard)', color='green')
    sns.kdeplot(data=df['corr_suolo'], fill=True, ax=axes[1], label='Sensibilità a SSM (Suolo)', color='saddlebrown')

    axes[1].set_title('Distribuzione: Influenza della Pianta vs Influenza del Suolo')
    axes[1].set_xlabel('Coefficiente di Correlazione di Pearson')
    axes[1].set_ylabel('Densità')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

def analizza_dinamiche_complesse(vwc_f, vhvv_f, date_f, id_campo, visualizza_isteresi=False):
    """
    Esegue l'analisi avanzata (Picchi, Lag, DTW, Isteresi) su un singolo campo.
    I dati in ingresso (vwc_f, vhvv_f, date_f) devono essere già filtrati e privi di NaN.
    """
    risultati = {'RASTER_ID': id_campo, 'n_punti': len(vwc_f)}

    # Se i dati sono troppo pochi, interrompiamo l'analisi per questo campo
    if len(vwc_f) < 5:
        return None

    # Normalizzazione Min-Max (Fondamentale per confrontare le forme con il DTW)
    vwc_norm = (vwc_f - np.min(vwc_f)) / (np.max(vwc_f) - np.min(vwc_f))
    vhvv_norm = (vhvv_f - np.min(vhvv_f)) / (np.max(vhvv_f) - np.min(vhvv_f))

    # ---------------------------------------------------------
    # 1. DISTANZA TEMPORALE TRA I PICCHI (Peak Shift)
    # ---------------------------------------------------------
    idx_max_vwc = np.argmax(vwc_f)
    idx_max_vhvv = np.argmax(vhvv_f)

    data_picco_vwc = pd.to_datetime(date_f[idx_max_vwc], format='%Y%m%d')
    data_picco_vhvv = pd.to_datetime(date_f[idx_max_vhvv], format='%Y%m%d')

    # Differenza in giorni: valori positivi = il radar (VH/VV) raggiunge il picco DOPO il VWC
    delta_giorni = (data_picco_vhvv - data_picco_vwc).days
    risultati['delta_picchi_giorni'] = delta_giorni

    # ---------------------------------------------------------
    # 2. CROSS-CORRELAZIONE (Time-Lagged Correlation)
    # ---------------------------------------------------------
    df_temp = pd.DataFrame({'VWC': vwc_f, 'VHVV': vhvv_f})
    correlazioni_lag = {}

    # Esploriamo uno shift da -4 a +4 acquisizioni (circa +/- un mese)
    for lag in range(-4, 5):
        corr = df_temp['VWC'].corr(df_temp['VHVV'].shift(lag))
        correlazioni_lag[lag] = corr

    # Rimuoviamo i NaN generati dallo shift prima di cercare il massimo
    correlazioni_lag = {k: v for k, v in correlazioni_lag.items() if not np.isnan(v)}
    if correlazioni_lag:
        best_lag = max(correlazioni_lag, key=correlazioni_lag.get)
        risultati['lag_ottimale_idx'] = best_lag
        risultati['corr_max_lag'] = correlazioni_lag[best_lag]
    else:
        risultati['lag_ottimale_idx'] = np.nan
        risultati['corr_max_lag'] = np.nan

    # ---------------------------------------------------------
    # 3. DYNAMIC TIME WARPING (DTW)
    # ---------------------------------------------------------
    # Utilizziamo le serie normalizzate per misurare la pura somiglianza della forma
    vwc_norm_2d = vwc_norm.reshape(-1, 1)
    vhvv_norm_2d = vhvv_norm.reshape(-1, 1)

    # Ora euclidean funzionerà perché riceverà array come [0.5] e [0.6] invece di 0.5 e 0.6
    distanza_dtw, percorso = fastdtw(vwc_norm_2d, vhvv_norm_2d, dist=euclidean)

    # Normalizziamo la distanza per la lunghezza della serie
    risultati['distanza_dtw_norm'] = distanza_dtw / len(vwc_norm)

    # ---------------------------------------------------------
    # 4. VISUALIZZAZIONE ISTERESI E ALLINEAMENTO (Opzionale)
    # ---------------------------------------------------------
    if visualizza_isteresi:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Analisi Dinamiche - Campo {id_campo}', fontsize=14)

        # Plot 1: Ciclo di Isteresi
        axes[0].plot(vwc_norm, vhvv_norm, marker='o', linestyle='-', color='teal', alpha=0.7)
        # Segnaliamo l'inizio e la fine della serie temporale
        axes[0].plot(vwc_norm[0], vhvv_norm[0], marker='s', color='green', markersize=10, label='Inizio')
        axes[0].plot(vwc_norm[-1], vhvv_norm[-1], marker='X', color='red', markersize=10, label='Fine')

        axes[0].set_title('Ciclo di Isteresi (Dati Normalizzati)')
        axes[0].set_xlabel('VWC Normalizzato')
        axes[0].set_ylabel('VH/VV Normalizzato')
        axes[0].legend()

        # Plot 2: Serie Temporali Sovrapposte
        asse_temporale = pd.to_datetime(date_f, format='%Y%m%d')
        axes[1].plot(asse_temporale, vwc_norm, label='VWC', color='blue', marker='.')
        axes[1].plot(asse_temporale, vhvv_norm, label='VH/VV', color='orange', marker='.')
        axes[1].set_title(f'Serie Temporali (Delta Picchi: {delta_giorni} gg)')
        axes[1].set_xlabel('Data')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].legend()

        plt.tight_layout()
        plt.show()

    return risultati

def plotta_isteresi(vwc_f, vhvv_f, id_campo, correlazione, out_dir=None):
    """
    Genera il ciclo di isteresi. Se out_dir è specificato, salva l'immagine invece di mostrarla.
    """
    plt.figure(figsize=(8, 6))

    # Array numerico per mappare i colori nel tempo
    tempi = np.arange(len(vwc_f))

    # 1. Linea di connessione (mostra il percorso continuo)
    plt.plot(vwc_f, vhvv_f, color='gray', linestyle='-', linewidth=1.5, alpha=0.5, zorder=1)

    # 2. Punti colorati in base al tempo (colormap 'viridis')
    scatter = plt.scatter(vwc_f, vhvv_f, c=tempi, cmap='viridis', s=60, edgecolor='black', zorder=2)

    # 3. Evidenziazione di Inizio e Fine
    plt.scatter(vwc_f[0], vhvv_f[0], color='red', marker='s', s=120, label='Inizio', edgecolor='white', zorder=3)
    plt.scatter(vwc_f[-1], vhvv_f[-1], color='darkorange', marker='X', s=150, label='Fine', edgecolor='white', zorder=3)

    # Aggiunta colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Avanzamento temporale (Numero acquisizione)')

    # Formattazione
    plt.title(f'Ciclo di Isteresi - Campo: {id_campo}\nCorrelazione di base: {correlazione:.2f}', fontsize=12)
    plt.xlabel('VWC (Acqua nella Pianta)', fontsize=11)
    plt.ylabel('Rapporto VH/VV (Struttura)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()

    # Salvataggio o Visualizzazione
    if out_dir:
        # Salva in background senza bloccare il codice
        plt.savefig(f"{out_dir}/Isteresi_{id_campo}.png", dpi=150)
        plt.close()
    else:
        # Mostra a schermo (ferma il loop finché non chiudi la finestra)
        plt.show()

'''
Funzione per la creazione di un grafico interattivo
'''
def create_interactive_plot(df, param=None, out_dir=None, connect_gaps = False):
# 1. Identificazione delle colonne temporali
# Controlli di sicurezza iniziali
    print(f"--- DEBUG: Righe in ingresso: {len(df)} ---")

    # 1. Identificazione delle colonne temporali
    date_cols = [c for c in df.columns if str(c).strip().isdigit() and len(str(c).strip()) == 8]
    print(f"--- DEBUG: Colonne temporali trovate: {len(date_cols)} ---")

    if len(df) == 0 or len(date_cols) == 0:
        print("ATTENZIONE: Operazione interrotta per assenza di dati validi in ingresso.")
        return
    # 2. Conversione degli ID in formato testuale
    df["RASTER_ID"] = df["RASTER_ID"].astype(str)

    # 3. Trasformazione in formato lungo
    df_long = pd.melt(
        df,
        id_vars=["RASTER_ID", "CROP", "n_pixels"],
        value_vars=date_cols,
        var_name="Date",
        value_name=param
    )

    # 4. IL PASSAGGIO RISOLUTIVO: Conversione esplicita in stringa prima del parsing della data
    df_long["Date"] = pd.to_datetime(df_long["Date"].astype(str), format="%Y%m%d", errors='coerce')

    # 5. Conversione in valori numerici dei dati VWC
    df_long[param] = pd.to_numeric(df_long[param], errors='coerce')

    # Eliminazione delle sole righe in cui la data non è valida, mantenendo intatti i NaN del VWC
    df_long = df_long.dropna(subset=["Date"])
    print(df_long)

    # 6. Generazione del grafico
    fig = px.line(
        df_long,
        x="Date",
        y=param,
        color="RASTER_ID",
        line_dash="CROP",
        title=f"Andamento Temporale {param}",
        markers=True
    )

    # Istruzione per interrompere il tratto della linea durante le fasi di suolo nudo (valori NaN)
    fig.update_traces(connectgaps=connect_gaps)

    # 7. Salvataggio del file interattivo
    fig.write_html(out_dir)


'''
Funzione per creare i violinplot nel tempo
'''

def create_violin_plot(df, param=None,crop = None, RON = None, bpp = None, anno = None,  out_dir=None):
    date_cols = [c for c in df.columns if str(c).strip().isdigit() and len(str(c).strip()) == 8]
    if len(df) == 0 or len(date_cols) == 0:
        print("ATTENZIONE: Operazione interrotta per assenza di dati validi.")
        return

    df["RASTER_ID"] = df["RASTER_ID"].astype(str)
    df_long = pd.melt(df, id_vars=["RASTER_ID", "CROP", "n_pixels"],
                      value_vars=date_cols, var_name="Date", value_name=param)
    df_long["Date"] = pd.to_datetime(df_long["Date"].astype(str), format="%Y%m%d", errors='coerce')
    df_long[param] = pd.to_numeric(df_long[param], errors='coerce')
    df_long = df_long.dropna(subset=["Date", param])

    n_fields = df_long["RASTER_ID"].nunique()
    fig = go.Figure()

    for date in sorted(df_long["Date"].unique()):
        group = df_long[df_long["Date"] == date]
        if len(group) < 5:
            continue
        fig.add_trace(go.Violin(
            x=[date] * len(group),
            y=group[param],
            name=str(pd.Timestamp(date).date()),
            legendgroup=f'{param}',
            box_visible=True,
            meanline_visible=True,
            points=False,
            showlegend=True,
            spanmode="hard",
            fillcolor="rgba(150, 180, 80, 0.5)",
            line_color="rgba(150, 180, 80, 0.5)",
            width=4 * 24 * 3600000
        ))

    #medians = df_long.groupby("Date")[param].median().reset_index().sort_values("Date")
    means = df_long.groupby("Date")[param].mean().reset_index().sort_values("Date")
    fig.add_trace(go.Scatter(
        x=means["Date"],
        y=means[param],
        mode="lines+markers",
        name=f"Mean {param}",
        line=dict(color="red", width=3, dash="dot"),
        marker=dict(size=5)
    ))

    fig.update_layout(
    title=dict(
        text=f"Distribuzione temporale {param} {n_fields} campi {crop} - {RON} - {bpp} - {anno}",
        font=dict(size=22)
    ),
    xaxis=dict(
        type="date",
        title="Data",
        title_font=dict(size=21),
        tickfont=dict(size=18),
        dtick="M1",           # un tick per ogni mese
        tickformat="%b %Y",   # es. "Gen 2024"
        tickangle=-45         # ruota le etichette per evitare sovrapposizioni
    ),
    yaxis=dict(
        title=param,
        title_font=dict(size=21),
        tickfont=dict(size=18)
    ),
    violingap=0.05,
    violinmode="overlay",
    hovermode="x unified",
    legend=dict(font=dict(size=18)))

    out_path = out_dir.replace(".html", "_violin.html")
    fig.write_html(out_path)
    print(f"Violin plot aggiornato in: {out_path}")

    out_path = out_dir.replace(".html", "_violin.html")
    fig.write_html(out_path)
    print(f"Violin plot salvato in: {out_path}")
    return fig

'''
Funzione per sovrapporre un secondo violin plot al primo
'''
def hold_on_violin_plot(fig, df, param=None,crop = None, RON = None, bpp = None, anno = None,  out_dir=None):
    date_cols = [c for c in df.columns if str(c).strip().isdigit() and len(str(c).strip()) == 8]
    if len(df) == 0 or len(date_cols) == 0:
        print("ATTENZIONE: Operazione interrotta per assenza di dati validi.")
        return

    # genera un colore casuale RGBA per questa chiamata
    r = random.randint(0, 255)
    g = random.randint(0, 255)
    b = random.randint(0, 255)
    fill_color = f"rgba({r}, {g}, {b}, 0.5)"
    line_color = f"rgba({r}, {g}, {b}, 1)"  # linea più opaca, opzionale

    candidate_ids = ["RASTER_ID", "CROP", "n_pixels"]
    id_vars = [c for c in candidate_ids if c in df.columns]
    df["RASTER_ID"] = df["RASTER_ID"].astype(str)
    df_long = pd.melt(df, id_vars=id_vars,
                      value_vars=date_cols, var_name="Date", value_name=param)
    df_long["Date"] = pd.to_datetime(df_long["Date"].astype(str), format="%Y%m%d", errors='coerce')
    df_long[param] = pd.to_numeric(df_long[param], errors='coerce')
    df_long = df_long.dropna(subset=["Date", param])

    n_fields = df_long["RASTER_ID"].nunique()

    for date in sorted(df_long["Date"].unique()):
        group = df_long[df_long["Date"] == date]
        if len(group) < 5:
            continue
        fig.add_trace(go.Violin(
            x=[date] * len(group),
            y=group[param],
            name=str(pd.Timestamp(date).date()),
            legendgroup=f'{param}',
            box_visible=True,
            meanline_visible=True,
            points=False,
            showlegend=True,
            spanmode="hard",
            fillcolor=fill_color,
            line_color=line_color,
            width=4 * 24 * 3600000
        ))

    #medians = df_long.groupby("Date")[param].median().reset_index().sort_values("Date")
    means = df_long.groupby("Date")[param].mean().reset_index().sort_values("Date")
    fig.add_trace(go.Scatter(
        x=means["Date"],
        y=means[param],
        mode="lines+markers",
        name= f"Mean {param}",
        line=dict(color=line_color, width=2, dash="dot"),
        marker=dict(size=7)
    ))

    fig.update_layout(

    xaxis=dict(
        type="date",
        title="Data",
        title_font=dict(size=21),
        tickfont=dict(size=18),
        dtick="M1",           # un tick per ogni mese
        tickformat="%b %Y",   # es. "Gen 2024"
        tickangle=-45         # ruota le etichette per evitare sovrapposizioni
    ),

    violingap=0.05,
    violinmode="overlay",
    hovermode="x unified",
    legend=dict(font=dict(size=18)))

    out_path = out_dir.replace(".html", "_violin.html")
    fig.write_html(out_path)
    print(f"Violin plot aggiornato in: {out_path}")

'''
Funzione per creare i boxplot nel tempo
'''

def create_boxplot(df, param=None, out_dir=None):
    date_cols = [c for c in df.columns if str(c).strip().isdigit() and len(str(c).strip()) == 8]
    if len(df) == 0 or len(date_cols) == 0:
        print("ATTENZIONE: Operazione interrotta per assenza di dati validi.")
        return

    # genera un colore casuale RGBA per questa chiamata
    r = random.randint(0, 255)
    g = random.randint(0, 255)
    b = random.randint(0, 255)
    fill_color = f"rgba({r}, {g}, {b}, 0.5)"
    line_color = f"rgba({r}, {g}, {b}, 1)"  # linea più opaca, opzionale

    df["RASTER_ID"] = df["RASTER_ID"].astype(str)
    df_long = pd.melt(df, id_vars=["RASTER_ID", "CROP", "n_pixels"],
                      value_vars=date_cols, var_name="Date", value_name=param)
    df_long["Date"] = pd.to_datetime(df_long["Date"].astype(str), format="%Y%m%d", errors='coerce')
    df_long[param] = pd.to_numeric(df_long[param], errors='coerce')
    df_long = df_long.dropna(subset=["Date", param])

    n_fields = df_long["RASTER_ID"].nunique()

    fig = px.box(
        df_long,
        x="Date",
        y=param,
        title=f"Distribuzione temporale {param}  {n_fields} campi",
        points=False,
        color_discrete_sequence=["rgba(99, 149, 207, 0.8)"]
    )

    medians = df_long.groupby("Date")[param].median().reset_index().sort_values("Date")
    fig.add_trace(go.Scatter(
        x=medians["Date"],
        y=medians[param],
        mode="lines+markers",
        name="Mediana",
        line=dict(color="red", width=2, dash="dot"),
        marker=dict(size=5)
    ))

    fig.update_layout(
        xaxis_title="Data",
        yaxis_title=param,
        xaxis=dict(type="date", tickformat="%Y-%m-%d", tickangle=45),
        hovermode="x unified",
        showlegend=True
    )

    out_path = out_dir.replace(".html", "_boxplot.html")
    fig.write_html(out_path)
    print(f"Boxplot salvato in: {out_path}")

def interpolate_vwc_dates(df_target, df_source, id_col='RASTER_ID'):
    # Identificazione delle colonne contenenti le date
    date_cols_target = [c for c in df_target.columns if str(c).isdigit() and len(str(c)) == 8]
    date_cols_source = [c for c in df_source.columns if str(c).isdigit() and len(str(c)) == 8]

    # Conversione in timestamp
    # secondi dal 1970, indipendenti dalla risoluzione interna di pandas (in pandas 3 .view('int64')
    # restituisce microsecondi per le date lette da stringa)
    epoch = pd.Timestamp("1970-01-01")
    x_target = ((pd.to_datetime(date_cols_target) - epoch) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)
    x_source = ((pd.to_datetime(date_cols_source) - epoch) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)

    # Allineamento degli indici
    df_target_idx = df_target.set_index(id_col)
    df_source_idx = df_source.set_index(id_col)
    # --- DEBUG ---
    print('DEBUG target index dtype:', df_target_idx.index.dtype, 'len:', len(df_target_idx))
    print('DEBUG source index dtype:', df_source_idx.index.dtype, 'len:', len(df_source_idx))
    common_ids = df_target_idx.index.intersection(df_source_idx.index)
    print('DEBUG common_ids len:', len(common_ids))
    print('DEBUG common_ids sample:', list(common_ids[:5]))
    # --- FINE DEBUG ---

    interpolated_data = pd.DataFrame(index=common_ids, columns=date_cols_target, dtype=float)


    # Interpolazione
    for row_id in common_ids:
        y_source = df_source_idx.loc[row_id, date_cols_source].values.astype(float)
        valid_mask = ~np.isnan(y_source)

        if valid_mask.sum() > 1:
            x_valid = x_source[valid_mask]
            y_valid = y_source[valid_mask]
            f_interp = interp1d(x_valid, y_valid, kind='linear', bounds_error=False, fill_value=np.nan)
            interpolated_data.loc[row_id] = f_interp(x_target)

    # Ricostruzione del DataFrame
    non_date_cols = [c for c in df_source.columns if c not in date_cols_source and c != id_col]
    result = df_source_idx.loc[common_ids, non_date_cols].join(interpolated_data).reset_index()

    # Modifica cruciale: restituisce SIA il dataframe SIA le colonne delle date
    return result, date_cols_target

def get_stats(df_mean_VWC, filename, sito):
    """Calcola statistiche riga per riga (media, std, min, max, picco, ecc.) e le salva."""
    col_to_excl = ['RASTER_ID', 'CROP', 'n_pixels', 'id']
    col_to_excl_presenti = [c for c in col_to_excl if c in df_mean_VWC.columns]
    col_VWC = df_mean_VWC.columns.drop(col_to_excl_presenti)

    if df_mean_VWC.empty:
        print("Avviso: il DataFrame è vuoto in questa fase dell'esecuzione.")
        return None, None, None

    stats = df_mean_VWC[col_VWC].agg(['mean', 'std', 'min', 'max'], axis=1)

    mask_all_na = df_mean_VWC[col_VWC].isna().all(axis=1)
    peak_date_str = pd.Series(index=df_mean_VWC.index, dtype=object)
    min_date_str = pd.Series(index=df_mean_VWC.index, dtype=object)

    peak_date_str.loc[~mask_all_na] = df_mean_VWC.loc[~mask_all_na, col_VWC].idxmax(axis=1)
    min_date_str.loc[~mask_all_na] = df_mean_VWC.loc[~mask_all_na, col_VWC].idxmin(axis=1)

    peak_dates_dt = pd.to_datetime(peak_date_str, format='%Y%m%d', errors='coerce')
    min_dates_dt = pd.to_datetime(min_date_str, format='%Y%m%d', errors='coerce')

    stats['peak_date'] = peak_date_str
    stats['peak_doy'] = peak_dates_dt.dt.dayofyear
    stats['min_date'] = min_date_str
    stats['min_doy'] = min_dates_dt.dt.dayofyear

    def prima_data_positiva(row):
        positivi = row[row > 0]
        return positivi.index[0] if not positivi.empty else pd.NA

    first_pos_date_str = df_mean_VWC[col_VWC].apply(prima_data_positiva, axis=1)
    first_pos_dates_dt = pd.to_datetime(first_pos_date_str, format='%Y%m%d', errors='coerce')
    stats['first_positive_date'] = first_pos_date_str
    stats['first_positive_doy'] = first_pos_dates_dt.dt.dayofyear

    col_escluse = df_mean_VWC.columns.drop(col_VWC)
    df_completo = df_mean_VWC[col_escluse].join(stats)
    df_completo.to_excel(f'/home/rossi/VWC/{sito}/stats_{filename}')

    mean_doy = stats['peak_doy'].mean()
    std_doy = stats['peak_doy'].std()

    anno_rif_series = peak_dates_dt.dt.year.dropna()
    if anno_rif_series.empty:
        print("Avviso: nessuna data di picco valida trovata, impossibile calcolare mean_peak_date.")
        return df_completo, mean_doy, std_doy

    anno_rif = anno_rif_series.iloc[0]
    mean_peak_date = pd.Timestamp(f'{int(anno_rif)}-01-01') + pd.Timedelta(days=mean_doy - 1)
    print(f"DOY medio del picco: {mean_doy:.1f} (± {std_doy:.1f} giorni) -> {mean_peak_date.date()}")
    return df_completo, mean_doy, std_doy


def load_fieldscale_group(base_dir, prefix, anno, orbita, track):
    """
    Carica in blocco i 4 file standard (mean/stds/nan/invalid) prodotti da
    get_field_scale_info_fast, per non ripetere 4 pd.read_excel per variabile.
    Ritorna un dict {'mean':df, 'stds':df, 'nan':df, 'invalid':df}.
    """
    out = {}
    for tag in ['mean', 'stds', 'nan', 'invalid']:
        path = f"{base_dir}/{prefix}_{tag}_fieldscale_{anno}_{orbita}{track}.xlsx"
        out[tag] = pd.read_excel(path)
    return out


def clean_and_order_df(df, df_pixels):
    """Rimuove colonne Unnamed, aggiunge n_pixels se manca, filtra n_pixels>5, riordina colonne."""
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    if 'n_pixels' not in df.columns:
        df = df.merge(df_pixels, on='RASTER_ID', how='left')

    df = df[df['n_pixels'] > 5]

    date_cols = sorted([c for c in df.columns if c.isdigit() and len(c) == 8])
    cols_base = ['RASTER_ID', 'CROP']
    new_order = cols_base + date_cols + ['n_pixels']

    return df[[c for c in new_order if c in df.columns]], date_cols


def density_plot_regression(x_raw, y_raw, xlabel, ylabel, title, out_path, n_bins=100):
    """
    Density scatter + regressione lineare con rimozione outlier.
    Ritorna (slope, intercept, r_value, rmse, bias, ubrmse) oppure None se i dati
    sono insufficienti (invece di far esplodere histogram2d/linregress su array vuoti).
    """
    x = pd.to_numeric(pd.Series(x_raw), errors='coerce').values.astype(np.float64)
    y = pd.to_numeric(pd.Series(y_raw), errors='coerce').values.astype(np.float64)

    mask_valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask_valid], y[mask_valid]

    if len(x) < 3:
        print(f"ATTENZIONE: dati insufficienti ({len(x)} punti validi) per il plot '{title}'. Salto.")
        return None

    fig2, ax2 = plt.subplots(figsize=(10, 8))

    counts, x_edges, y_edges = np.histogram2d(x, y, bins=n_bins)
    x_idx = np.clip(np.searchsorted(x_edges, x) - 1, 0, n_bins - 1)
    y_idx = np.clip(np.searchsorted(y_edges, y) - 1, 0, n_bins - 1)
    point_counts = counts[x_idx, y_idx]

    sort_idx = np.argsort(point_counts)
    x_sorted, y_sorted, counts_sorted = x[sort_idx], y[sort_idx], point_counts[sort_idx]

    sc = ax2.scatter(x_sorted, y_sorted, c=counts_sorted, s=10, cmap='viridis', alpha=0.7, linewidths=0)
    plt.colorbar(sc, ax=ax2, label='Conteggio punti')

    min_val, max_val = min(x.min(), y.min()), max(x.max(), y.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1.5, label='1:1')

    slope0, intercept0, _, _, _ = linregress(x, y)
    residuals0 = y - (slope0 * x + intercept0)
    sigma = np.std(residuals0)
    mask_inliers = np.abs(residuals0) <= 2 * sigma
    x_fit_data, y_fit_data = x[mask_inliers], y[mask_inliers]
    n_removed = np.sum(~mask_inliers)

    ax2.scatter(x[~mask_inliers], y[~mask_inliers], marker='x', color='red', s=40,
                linewidths=1.2, label=f'Outlier ({n_removed})', zorder=5)

    slope, intercept, r_value, p_value, std_err = linregress(x_fit_data, y_fit_data)
    x_fit = np.array([min_val, max_val])
    y_fit = slope * x_fit + intercept
    r_spear, p_spear = spearmanr(x_fit_data, y_fit_data)
    ax2.plot(x_fit, y_fit, 'k-', lw=2.5, label=f'Regressione (slope={slope:.2f})')

    residuals = y_fit_data - (slope * x_fit_data + intercept)
    rmse = np.sqrt(np.mean(residuals**2))
    bias = np.mean(y - x)
    ubrmse = np.sqrt(max(rmse**2 - bias**2, 0))

    stats_text = (
        f'$R$ = {r_value:.2f}\n$R_s$ = {r_spear:.2f}\nRMSE = {rmse:.2f}\n'
        f'Bias = {bias:.2f}\nubRMSE = {ubrmse:.2f}\nslope = {slope:.2f}\n'
        f'intercept = {intercept:.2f}\nN = {len(x_fit_data)} ({n_removed} outlier rimossi)'
    )
    ax2.text(0.95, 0.2, stats_text, transform=ax2.transAxes, fontsize=14,
              verticalalignment='bottom', horizontalalignment='right',
              bbox=dict(boxstyle='round', facecolor='white', alpha=1))

    ax2.set_xlabel(xlabel)
    ax2.set_ylabel(ylabel)
    ax2.set_title(title)
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    fig2.savefig(out_path)
    #plt.show()

    return dict(slope=slope, intercept=intercept, r_value=r_value,
                rmse=rmse, bias=bias, ubrmse=ubrmse, n=len(x_fit_data), n_removed=n_removed)


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress, spearmanr, gaussian_kde
from mpl_toolkits.axes_grid1 import make_axes_locatable


def density_plot_regression_no_outliers(x_raw, y_raw, xlabel, ylabel, title, out_path, n_bins=100,
                                        fontsize=24, axis_margin=0.08, side_gap=0.03,
                                        spine_width=2.5, tick_width=2.5, tick_length=8,
                                        marker_size=30, dpi=300):
    """
    Density scatter + linear regression with 2-sigma outlier removal.

    - All text (title, axis labels, ticks, legend, stats box) in English and bold.
    - Thick axes (spines), ticks and colorbar outline, controlled by
      spine_width / tick_width / tick_length.
    - Axis limits are computed on inliers only (after 2-sigma removal) plus a
      percentage margin, so the main data cloud stays readable.
    - Square plot (equal aspect) so the 1:1 line sits at 45 degrees.
    - Colorbar attached to the plot; legend and stats box are placed OUTSIDE the
      axes, in a side panel to the right of the colorbar, one above the other.

    n_bins is kept only for backward compatibility (density is computed with a KDE).
    Returns a dict with slope, intercept, r_value, rmse, bias, ubrmse, n, n_removed
    or None if there are fewer than 3 valid points.
    """
    x = pd.to_numeric(pd.Series(x_raw), errors='coerce').values.astype(np.float64)
    y = pd.to_numeric(pd.Series(y_raw), errors='coerce').values.astype(np.float64)

    mask_valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask_valid], y[mask_valid]

    if len(x) < 3:
        print(f"WARNING: not enough data ({len(x)} valid points) for plot '{title}'. Skipping.")
        return None

    # Bold text everywhere, including math text ($R$, $R_s$)
    style = {
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'mathtext.default': 'bf',
        'mathtext.fontset': 'dejavusans',
    }

    with plt.rc_context(style):
        # Layout: [plot | colorbar | side panel for legend + stats]
        # Square main plot; colorbar attached to it; side panel added after drawing
        fig2, ax2 = plt.subplots(figsize=(11, 9))
        ax2.set_aspect('equal', adjustable='box')
        cax = make_axes_locatable(ax2).append_axes('right', size='4%', pad=0.25)

        # --- Point density (KDE) ---
        xy = np.vstack([x, y])
        try:
            point_density = gaussian_kde(xy)(xy)
        except np.linalg.LinAlgError:
            # punti allineati o tutti uguali (es. x o y costanti): densità non stimabile, colore uniforme
            print("  [density] KDE non stimabile (dati degeneri): colore uniforme")
            point_density = np.ones(xy.shape[1])
        sort_idx = np.argsort(point_density)
        x_sorted, y_sorted, dens_sorted = x[sort_idx], y[sort_idx], point_density[sort_idx]

        sc = ax2.scatter(x_sorted, y_sorted, c=dens_sorted, s=marker_size, cmap='viridis',
                         alpha=0.8, linewidths=0)

        # --- Colorbar ---
        cbar = fig2.colorbar(sc, cax=cax)
        cbar.set_label('Density', fontsize=fontsize, fontweight='bold')
        cbar.ax.tick_params(labelsize=fontsize - 2, width=tick_width, length=tick_length)
        cbar.outline.set_linewidth(spine_width)
        plt.setp(cbar.ax.get_yticklabels(), fontweight='bold')

        # --- 2-sigma outlier removal ---
        slope0, intercept0, _, _, _ = linregress(x, y)
        residuals0 = y - (slope0 * x + intercept0)
        sigma = np.std(residuals0)
        mask_inliers = np.abs(residuals0) <= 2 * sigma
        x_fit_data, y_fit_data = x[mask_inliers], y[mask_inliers]
        n_removed = int(np.sum(~mask_inliers))

        # Axis limits from inliers only
        combined_inliers = np.concatenate([x_fit_data, y_fit_data])
        data_min, data_max = combined_inliers.min(), combined_inliers.max()
        span = data_max - data_min if data_max > data_min else 1.0
        min_val = data_min - axis_margin * span
        max_val = data_max + axis_margin * span

        # --- 1:1 line, outliers, regression ---
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2.5, label='1:1 line')

        ax2.scatter(x[~mask_inliers], y[~mask_inliers], marker='x', color='red', s=100,
                    linewidths=2, label=f'Outliers ({n_removed})', zorder=5)

        slope, intercept, r_value, p_value, std_err = linregress(x_fit_data, y_fit_data)
        r_spear, p_spear = spearmanr(x_fit_data, y_fit_data)
        x_fit = np.array([min_val, max_val])
        y_fit = slope * x_fit + intercept
        ax2.plot(x_fit, y_fit, 'k-', lw=3.5, label=f'Linear fit (slope = {slope:.2f})')

        # --- Metrics ---
        residuals = y_fit_data - (slope * x_fit_data + intercept)
        rmse = np.sqrt(np.mean(residuals**2))
        bias = np.mean(y - x)
        ubrmse = np.sqrt(max(rmse**2 - bias**2, 0))

        stats_text = (
            f'$R$ = {r_value:.2f}\n'
            f'$R_s$ = {r_spear:.2f}\n'
            f'RMSE = {rmse:.2f} kg/m²\n'
            f'Bias = {bias:.2f} kg/m²\n'
            f'ubRMSE = {ubrmse:.2f} kg/m²\n'
            f'Slope = {slope:.2f}\n'
            f'Intercept = {intercept:.2f} kg/m²\n'
            f'N = {len(x_fit_data)} ({n_removed} outliers removed)'
        )

        # --- Axes styling ---
        ax2.set_xlim(min_val, max_val)
        ax2.set_ylim(min_val, max_val)
        ax2.set_xlabel(xlabel, fontsize=fontsize, fontweight='bold', labelpad=10)
        ax2.set_ylabel(ylabel, fontsize=fontsize, fontweight='bold', labelpad=10)
        ax2.set_title(title, fontsize=fontsize + 2, fontweight='bold', pad=15)

        for spine in ax2.spines.values():
            spine.set_linewidth(spine_width)
            spine.set_color('black')

        ax2.tick_params(axis='both', which='major', labelsize=fontsize - 2,
                        width=tick_width, length=tick_length, direction='out')
        ax2.minorticks_on()
        ax2.tick_params(axis='both', which='minor',
                        width=tick_width * 0.6, length=tick_length * 0.5, direction='out')
        plt.setp(ax2.get_xticklabels(), fontweight='bold')
        plt.setp(ax2.get_yticklabels(), fontweight='bold')
        ax2.grid(True, which='major', linestyle='--', linewidth=1, alpha=0.4)

        # --- Side panel placed to the right of the colorbar (incl. its labels) ---
        fig2.canvas.draw()
        renderer = fig2.canvas.get_renderer()
        inv = fig2.transFigure.inverted()
        cbar_bb = cax.get_tightbbox(renderer).transformed(inv)
        ax_bb = ax2.get_position()
        ax_side = fig2.add_axes([cbar_bb.x1 + 0.04, ax_bb.y0, 0.45, ax_bb.height])
        ax_side.axis('off')

        # --- Legend at the top of the side panel ---
        handles, labels = ax2.get_legend_handles_labels()
        legend = ax_side.legend(handles, labels, loc='upper left', bbox_to_anchor=(0, 1),
                                fontsize=fontsize - 4, borderaxespad=0, frameon=True,
                                markerscale=1.5, handlelength=2.5)
        legend.get_frame().set_linewidth(spine_width * 0.8)
        legend.get_frame().set_edgecolor('black')
        plt.setp(legend.get_texts(), fontweight='bold')

        # --- Stats box right below the legend ---
        # A draw is needed to know the actual legend extent
        fig2.canvas.draw()
        leg_bbox = legend.get_window_extent().transformed(ax_side.transAxes.inverted())
        ax_side.text(0, leg_bbox.y0 - side_gap, stats_text, transform=ax_side.transAxes,
                     fontsize=fontsize - 4, fontweight='bold', linespacing=1.4,
                     verticalalignment='top', horizontalalignment='left',
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=1,
                               edgecolor='black', linewidth=spine_width * 0.8))

        # bbox_inches='tight' keeps legend/text from being cut off
        fig2.savefig(out_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig2)

    return dict(slope=slope, intercept=intercept, r_value=r_value,
                rmse=rmse, bias=bias, ubrmse=ubrmse, n=len(x_fit_data), n_removed=n_removed)

R_THRESHOLD = 0.5   # soglia minima di |r| per considerare "buona" la correlazione
P_THRESHOLD = 0.05  # soglia massima di p-value per considerarla significativa

def correlation_per_field(merged_df, col_x, col_y, min_points=3):
    """
    Calcola Pearson r, R^2, p-value, RMSE per ciascun RASTER_ID.
    Salta (con NaN) i campi con troppi pochi punti o varianza nulla in x o y,
    che altrimenti farebbero fallire linregress/np.cov.
    """
    rows = []
    for r_id, sub in merged_df.groupby('RASTER_ID'):
        sub = sub.dropna(subset=[col_x, col_y])
        n = len(sub)

        x = sub[col_x].to_numpy(dtype=float)
        y = sub[col_y].to_numpy(dtype=float)

        if n < min_points or np.std(x) == 0 or np.std(y) == 0:
            if n >= min_points:
                print(f"Campo {r_id}: escluso per varianza nulla (n={n}, std_x={np.std(x):.4f}, std_y={np.std(y):.4f})")
            rows.append(dict(RASTER_ID=r_id, n=n, r=np.nan, r2=np.nan,
                              p_value=np.nan, slope=np.nan, rmse=np.nan))
            continue

        try:
            slope, intercept, r_value, p_value, std_err = linregress(x, y)
        except Exception as e:
            print(f"ATTENZIONE: linregress fallita per RASTER_ID={r_id} (n={n}): {e}")
            rows.append(dict(RASTER_ID=r_id, n=n, r=np.nan, r2=np.nan,
                              p_value=np.nan, slope=np.nan, rmse=np.nan))
            continue

        residuals = y - (slope * x + intercept)
        rmse = np.sqrt(np.mean(residuals**2))
        rows.append(dict(RASTER_ID=r_id, n=n, r=r_value, r2=r_value**2,
                          p_value=p_value, slope=slope, rmse=rmse))
    return pd.DataFrame(rows)

def summarize_field_correlations(df_corr, r_threshold=R_THRESHOLD, p_threshold=P_THRESHOLD):
    """Riassunto: quanti campi hanno buona correlazione."""
    valid = df_corr.dropna(subset=['r'])
    good = valid[(valid['r'].abs() >= r_threshold) & (valid['p_value'] <= p_threshold)]
    summary = {
        'n_campi_totali': len(df_corr),
        'n_campi_validi': len(valid),
        'n_campi_buona_corr': len(good),
        'perc_campi_buona_corr': 100 * len(good) / len(valid) if len(valid) else np.nan,
        'r_medio': valid['r'].mean(),
        'r_mediano': valid['r'].median(),
        'soglia_r_usata': r_threshold,
        'soglia_p_usata': p_threshold,
    }
    return pd.DataFrame([summary]), good

def regression_by_date(merged_df, x_col, y_col, xlabel, ylabel, out_dir, out_prefix,
                        min_points=3, n_bins=20, title_prefix='VWC S1 vs CWC S2'):
    """
    Esegue una density_plot_regression separata per ciascuna data di acquisizione,
    confrontando tutti i campi disponibili in quella data.
    title_prefix: testo del titolo prima della data (es. 'VWC SAO1 vs Ottico').
    Ritorna un DataFrame riassuntivo con le statistiche di regressione per data.
    """
    results = []

    for date_val, sub in merged_df.groupby('Date'):
        sub_valid = sub.dropna(subset=[x_col, y_col])
        n = len(sub_valid)

        out_path = f'{out_dir}/{out_prefix}_{date_val}.png'
        stats = None
        if n >= min_points and sub_valid[x_col].nunique() < 2:
            # es. CWC = 0 su tutti i campi fuori stagione: la retta non è definita
            print(f"Data {date_val}: {x_col} uguale su tutti i {n} campi, plot saltato.")
        elif n >= min_points:
            try:
                stats = density_plot_regression_no_outliers(
                    sub_valid[x_col], sub_valid[y_col],
                    xlabel=xlabel, ylabel=ylabel,
                    title=f'{title_prefix} - {date_val}',
                    out_path=out_path, n_bins=n_bins
                )
            except ValueError as e:
                # x costante dopo la rimozione degli outlier
                if 'identical' not in str(e):
                    raise
                plt.close('all')
                print(f"Data {date_val}: {x_col} uguale su tutti i campi dopo gli outlier, plot saltato.")
        else:
            print(f"Data {date_val}: solo {n} punti validi (campi), plot saltato.")

        row = dict(date=date_val, n_points=n)
        row.update(stats if stats is not None else
                    dict(slope=np.nan, intercept=np.nan, r_value=np.nan,
                         rmse=np.nan, bias=np.nan, ubrmse=np.nan, n=n, n_removed=np.nan))
        results.append(row)

    return pd.DataFrame(results).sort_values('date').reset_index(drop=True)

def plot_correlation_map(gdf_shape, df_corr, id_col='RASTER_ID', r_col='r', p_col='p_value',
                          p_threshold=P_THRESHOLD,
                          title='Distribuzione spaziale correlazione VWC S1 vs CWC S2',
                          out_path=None, cmap='RdYlGn'):
    """
    Colora i poligoni dei campi in base a |r| (0=nessuna correlazione, 1=correlazione
    perfetta), da rosso (scarsa) a verde (forte), indipendentemente dal segno.
    I campi non significativi (p > p_threshold) o senza dati vengono mostrati in grigio.
    """
    gdf_shape = gdf_shape.copy()
    df_corr = df_corr.copy()
    gdf_shape[id_col] = gdf_shape[id_col].astype(str)
    df_corr[id_col] = df_corr[id_col].astype(str)

    gdf_merged = gdf_shape.merge(df_corr[[id_col, r_col, p_col]], on=id_col, how='left')
    gdf_merged['abs_r_sig'] = np.where(gdf_merged[p_col] <= p_threshold,
                                        gdf_merged[r_col].abs(), np.nan)

    fig, ax = plt.subplots(figsize=(10, 8))
    gdf_merged.plot(ax=ax, color='lightgrey', edgecolor='white', linewidth=0.5)

    gdf_sig = gdf_merged.dropna(subset=['abs_r_sig'])
    if not gdf_sig.empty:
        gdf_sig.plot(
            column='abs_r_sig', ax=ax, cmap=cmap, vmin=0, vmax=1,
            legend=True, legend_kwds={'label': "|r| (correlazione)", 'orientation': "vertical"},
            edgecolor='black', linewidth=0.5
        )
    else:
        print("ATTENZIONE: nessun campo con correlazione significativa da colorare sulla mappa.")

    n_sig = len(gdf_sig)
    n_tot = gdf_merged[id_col].nunique()
    ax.set_title(f'{title}\n({n_sig}/{n_tot} campi con p = {p_threshold})', fontsize=13)
    ax.set_axis_off()
    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

    return gdf_merged

def plot_field_metric_map(gdf_shape, df_metric, id_col='RASTER_ID', value_col='r', p_col=None,
                           p_threshold=P_THRESHOLD, title='', out_path=None,
                           cmap='RdYlGn', vmin=-1, vmax=1, cbar_label='r',
                           fontsize=20, cbar_shrink=0.5):
    """
    Colora i poligoni dei campi in base a value_col (es. 'r' con segno, o 'rmse').
    Se p_col è specificato, i campi non significativi (p > p_threshold) vengono
    mostrati in grigio; se p_col=None, mostra tutti i campi con dati disponibili.
    """
    gdf_shape = gdf_shape.copy()
    df_metric = df_metric.copy()
    gdf_shape[id_col] = gdf_shape[id_col].astype(str)
    df_metric[id_col] = df_metric[id_col].astype(str)

    cols_needed = [id_col, value_col] + ([p_col] if p_col else [])
    gdf_merged = gdf_shape.merge(df_metric[cols_needed], on=id_col, how='left')

    if p_col:
        gdf_merged['value_sig'] = np.where(gdf_merged[p_col] <= p_threshold, gdf_merged[value_col], np.nan)
    else:
        gdf_merged['value_sig'] = gdf_merged[value_col]

    fig, ax = plt.subplots(figsize=(10, 8))
    gdf_merged.plot(ax=ax, color='lightgrey', edgecolor='white', linewidth=0.5)

    gdf_sig = gdf_merged.dropna(subset=['value_sig'])
    if not gdf_sig.empty:
        gdf_sig.plot(
            column='value_sig', ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
            legend=True,
            legend_kwds={'label': cbar_label, 'orientation': 'vertical', 'shrink': cbar_shrink},
            edgecolor='black', linewidth=0.5
        )
        cbar = fig.axes[-1]
        cbar.set_ylabel(cbar_label, fontsize=fontsize, fontweight='bold')
        cbar.tick_params(labelsize=fontsize - 4)
        plt.setp(cbar.get_yticklabels(), fontweight='bold')
    else:
        print("ATTENZIONE: nessun campo con dati validi da colorare sulla mappa.")

    n_sig = len(gdf_sig)
    n_tot = gdf_merged[id_col].nunique()
    subtitle = f'({n_sig}/{n_tot} fields where p = {p_threshold})' if p_col else f'({n_sig}/{n_tot} fields with data)'
    ax.set_title(f'{title}\n{subtitle}', fontsize=fontsize, fontweight='bold')
    ax.set_axis_off()
    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

    return gdf_merged
