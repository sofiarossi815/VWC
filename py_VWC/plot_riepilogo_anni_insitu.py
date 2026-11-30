"""
Grafici riepilogativi su tutti gli anni, a partire dalla tabella coppie_insitu_vs_S1_*.csv
salvata da main_VWC_insitu_stazioni.py.

Per ogni variabile / fase / downsamp_wind produce:
  1) scatter cumulati (tutti gli anni, colori = anno): una figura per gruppo (e bpp),
     griglia righe = RON, colonne = n_pix
  1b) scatter a pannello singolo: una figura per gruppo / bpp / RON / n_pix
  2) metriche per anno (R, RMSE, bias, n): una figura per gruppo,
     righe = RON, colonne = metriche, una linea per n_pix (e stile per bpp)
  3) heatmap delle metriche cumulate (R, RMSE): righe = gruppo / RON, colonne = n_pix / bpp
più le tabelle Excel delle metriche per anno e cumulate.

Variabili (VARS): VWC, SSM, alpha2, alpha2_sm. Tutti i grafici usano lo stesso stile
(carattere, grassetto, cornice, griglia, simboli, unità nelle metriche), definito in STILE.

Uso:  python -m py_VWC.plot_riepilogo_anni_insitu      (legge tutti i CSV di DIR_INPUT/PATTERN_CSV)
      python -m py_VWC.plot_riepilogo_anni_insitu a.csv b.csv -o <cartella output>
oppure da un altro script:  plot_riepilogo(path_csv, out_dir)
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
import matplotlib.transforms
import matplotlib.pyplot as plt

# Configurazione per variabile:
#   x, y      colonne del CSV (in situ, S1)
#   xl, yl    etichette degli assi
#   unita     unità di misura (per le metriche nel riquadro; "" = adimensionale)
#   usa_bpp   True se y dipende da bpp
#   fasi      fasi da elaborare ("tutte", "bare", "att")
#   solo_pos  True -> scarta i valori < 0
VARS = {
    "VWC": dict(x="VWC", y="VWC_S1", xl="VWC from in situ SSM [kg/m²]", yl="VWC from SMOSAR SSM [kg/m²]",
                unita="kg/m²", usa_bpp=True, fasi=["att"], solo_pos=True),
    # SSM: colonne del CSV delle coppie salvate dal main: sm_insitu (in situ processata, m3/m3) e
    # SSM_S1 (finestra n x n, già divisa per 10000 -> m3/m3). Non dipende da bpp.
    "SSM": dict(x="sm_insitu", y="SSM_S1", xl="SSM in situ [m³/m³]", yl="SSM from S1 [m³/m³]",
                unita="m³/m³", usa_bpp=False, fasi=["tutte", "bare", "att"], solo_pos=True),
    "alpha2": dict(x="alpha2_insitu", y="alpha2_S1", xl="alpha2 from in situ SSM", yl="alpha2 from S1",
                   unita="", usa_bpp=False, fasi=["tutte", "bare", "att"], solo_pos=False),
    "alpha2_sm": dict(x="alpha2_insitu", y="alpha2_S1_sm", xl="alpha2 from in situ SSM",
                      yl="alpha2 from S1 smoothed",
                      unita="", usa_bpp=False, fasi=["tutte", "bare", "att"], solo_pos=False),
}
############################################
# ---------------- INPUT -------------------
############################################
# Cartella con i CSV delle coppie (uno per ogni run del main) e con le tabelle VWC_insitu_stazioni_*.xlsx
DIR_INPUT = "/home/rossi/VWC/VWC_from_insitu_data/riepilogo_down+smth_smooth_12D/ApulianTav/"
# Si leggono e uniscono TUTTI i file che corrispondono a questo pattern
PATTERN_CSV = "coppie_insitu_vs_S1_ApulianTav_*_down_smth_smooth_12D.csv"
# Cartella di output (None = grafici_riepilogo_anni[_rough_insitu] dentro DIR_INPUT)
DIR_OUTPUT = None

GRUPPO_TUTTE = "tutte"       # gruppo aggiuntivo con tutte le stazioni
# "Orbita" aggiuntiva con tutte le RON insieme (scatter, metriche, heatmap ed Excel); None = non la crea
RON_TUTTE = "all RON"

# Tiene solo i casi (stazione / anno / RON / n_pix / bpp / downsamp) in cui la roughness di riferimento
# è stata stimata dalla SSM in situ (rough_fonte == "in situ"); False = tiene anche quelli con roughness da mappa S1
SOLO_ROUGH_INSITU = True
NOTA_TITOLO = ""             # aggiunta ai titoli (impostata in plot_riepilogo)
METRICHE_ANNO = ["R", "bias", "n"]
METRICHE_HEAT = ["R"]

############################################
# ---------------- STILE -------------------
############################################
# Stile comune a tutti i grafici (applicato solo durante plot_riepilogo)
STILE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.weight": "bold",           # anche tick e legende in grassetto
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "figure.titleweight": "bold",
    "axes.linewidth": 2,             # cornice
    "xtick.major.width": 2, "ytick.major.width": 2,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "legend.framealpha": 0.85,
    "savefig.dpi": 150,
}
FS_SINGOLI = 18      # carattere degli scatter a pannello singolo
FS_PANNELLI = 12     # carattere delle figure a griglia (scatter cumulati, metriche per anno, heatmap)
FS_TITOLO = 14       # titolo generale delle figure a griglia
# Simboli degli scatter: stessi in tutte le figure (la dimensione cambia tra singoli e griglia)
PUNTI = dict(edgecolors="black", linewidths=0.3, alpha=0.85)
S_SINGOLI, S_PANNELLI = 40, 16
# Simbolo per orbita (assegnati in ordine alfabetico delle RON, uguali in tutte le figure)
SIMBOLI_ORBITE = ["o", "s", "^", "D", "v", "P", "X", "*"]
SIMBOLO_ORBITA = {}   # riempito in _plot_riepilogo
LINEA_11 = dict(color="black", ls="--", lw=1.5)
LINEA_REGR = dict(color="tab:red", ls="-", lw=2)    # retta di regressione (minimi quadrati, y su x)
BOX_TESTO = dict(boxstyle="round", fc="white", alpha=0.85)
H_SINGOLI = 7         # altezza (pollici) degli scatter singoli
GAP_FUORI = 0.03      # spazio tra riquadro metriche e legenda fuori dagli assi (frazione dell'altezza degli assi)


def metriche(x, y):
    """
    n, R, bias, RMSE, ubRMSE di y rispetto a x (stesse definizioni di scatter_compare),
    più pendenza e intercetta della retta di regressione. Tutto sugli stessi punti, quindi
    bias = <y> - <x> e RMSE² = bias² + ubRMSE².
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x[ok], float), np.asarray(y[ok], float)
    n = len(x)
    if n == 0:
        return {"n": 0, "R": np.nan, "bias": np.nan, "RMSE": np.nan, "ubRMSE": np.nan,
                "slope": np.nan, "intercept": np.nan}
    d = y - x                                   # stima - riferimento, punto per punto
    bias, rmse = d.mean(), np.sqrt((d ** 2).mean())
    r = np.corrcoef(x, y)[0, 1] if n > 2 and x.std() > 0 and y.std() > 0 else np.nan
    slope, intercept = np.polyfit(x, y, 1) if n > 2 and x.std() > 0 else (np.nan, np.nan)
    return {"n": n, "R": r, "bias": bias, "RMSE": rmse, "ubRMSE": np.sqrt(max(rmse ** 2 - bias ** 2, 0)),
            "slope": slope, "intercept": intercept}


def testo_metriche(m, var, intestazione=None):
    """Testo del riquadro metriche, uguale in tutti gli scatter (con l'unità della variabile)."""
    u = f" {VARS[var]['unita']}" if VARS[var]["unita"] else ""
    righe = [intestazione] if intestazione else []
    righe += [f"n = {m['n']}", f"R = {m['R']:.2f}"]
    if np.isfinite(m.get("slope", np.nan)):
        segno = "+" if m["intercept"] >= 0 else "-"
        righe.append(f"y = {m['slope']:.2f}x {segno} {abs(m['intercept']):.2f}")
    righe += [f"bias = {m['bias']:.2f}{u}", f"ubRMSE = {m['ubRMSE']:.2f}{u}"]
    return "\n".join(righe)


def retta_regressione(ax, m, lim):
    """Disegna la retta di regressione sull'intervallo lim (se calcolabile)."""
    if np.isfinite(m.get("slope", np.nan)):
        xx = np.asarray(lim, float)
        ax.plot(xx, m["slope"] * xx + m["intercept"], **LINEA_REGR)


def handles_linee():
    """Voci di legenda per la retta 1:1 e la retta di regressione."""
    return [plt.Line2D([], [], label="1:1", **LINEA_11),
            plt.Line2D([], [], label="regression", **LINEA_REGR)]


def colonne_presenti(df, var):
    """True se il CSV ha le colonne della variabile; altrimenti avvisa e la variabile viene saltata."""
    mancano = [c for c in (VARS[var]["x"], VARS[var]["y"]) if c not in df.columns]
    if mancano:
        print(f"ATTENZIONE: {var} saltata, colonne mancanti {mancano}. Colonne nel CSV: {list(df.columns)}")
        return False
    return True


def prepara(df, var):
    """Sottotabella della variabile: colonne x, y, fase, con i filtri della variabile e il gruppo 'tutte'."""
    cfg = VARS[var]
    d = df.copy()
    if not cfg["usa_bpp"]:   # una sola copia per stazione/data se la variabile non dipende da bpp
        d = d.drop_duplicates(subset=["anno", "RON", "n_pix", "downsamp_wind", "station", "time"])
        d["b_pp"] = "-"
    d = d.rename(columns={cfg["x"]: "x", cfg["y"]: "y"})[["anno", "RON", "n_pix", "b_pp", "downsamp_wind",
                                                          "gruppo", "station", "time", "phase", "x", "y"]]
    d["orbita"] = d["RON"]          # orbita originale, usata per il simbolo nei cumulati tra RON
    if cfg["solo_pos"]:
        d["x"] = d["x"].where(d["x"] >= 0)
        d["y"] = d["y"].where(d["y"] >= 0)
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["x", "y"])
    if RON_TUTTE:
        d = pd.concat([d, d.assign(RON=RON_TUTTE)], ignore_index=True)
    tutte = d.copy()
    tutte["gruppo"] = GRUPPO_TUTTE
    return pd.concat([d, tutte], ignore_index=True)


def salva(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def limiti(c):
    """Limiti uguali per x e y (assi isometrici) con un margine del 5%."""
    lo, hi = np.nanmin(c[["x", "y"]].values), np.nanmax(c[["x", "y"]].values)
    pad = 0.05 * (hi - lo) if hi > lo else 1
    return lo - pad, hi + pad


def ordina_ron(rons):
    """RON in ordine alfabetico, con il cumulato tra RON per ultimo."""
    return sorted(rons, key=lambda r: (r == RON_TUTTE, str(r)))


def nome_ron(ron, c):
    """Etichetta della RON: per il cumulato, le orbite presenti (es. 'A146 + D124')."""
    return " + ".join(sorted(c["orbita"].unique())) if ron == RON_TUTTE else str(ron)


def disegna_punti(ax, c, colori_anni, s):
    """Punti colorati per anno, simbolo per orbita."""
    for (anno, orb), ca in c.groupby(["anno", "orbita"]):
        ax.scatter(ca["x"], ca["y"], s=s, color=colori_anni[anno], marker=SIMBOLO_ORBITA.get(orb, "o"), **PUNTI)


def handles_orbite(orbite, size):
    """Voci di legenda per le orbite (simbolo grigio), solo se ce n'è più di una."""
    orbite = sorted(set(orbite))
    if len(orbite) < 2:
        return []
    return [plt.Line2D([], [], marker=SIMBOLO_ORBITA.get(o, "o"), ls="", color="lightgray", markeredgecolor="black",
                       markeredgewidth=0.3, markersize=size, label=o) for o in orbite]


def handles_anni(colori_anni, anni, size, orbite=None):
    """
    Voci di legenda per gli anni (colore). Se nella figura c'è una sola orbita si usa il suo simbolo,
    così legenda e punti coincidono; con più orbite cerchio (il simbolo è spiegato da handles_orbite).
    """
    orb = sorted(set(orbite)) if orbite is not None else []
    mk = SIMBOLO_ORBITA.get(orb[0], "o") if len(orb) == 1 else "o"
    return [plt.Line2D([], [], marker=mk, ls="", color=c, markeredgecolor="black", markeredgewidth=0.3,
                       markersize=size, label=str(a)) for a, c in colori_anni.items() if a in set(anni)]


def scatter_singoli(d, var, fase, dw, out_dir, colori_anni, fs=FS_SINGOLI):
    """
    1b) Scatter cumulati a pannello singolo: una figura per gruppo / bpp / RON / n_pix (1x1, 3x3, 5x5).
    Assi isometrici (stessi limiti e tick su x e y), retta 1:1 e retta di regressione.
    Metriche e legenda FUORI dagli assi, a destra: testo sopra la legenda, blocco centrato in verticale.
    """
    cfg = VARS[var]
    for (gr, bpp, ron, n), c in d.groupby(["gruppo", "b_pp", "RON", "n_pix"]):
        lim = limiti(c)
        m = metriche(c["x"], c["y"])
        fig, ax = plt.subplots(figsize=(H_SINGOLI, H_SINGOLI))
        disegna_punti(ax, c, colori_anni, S_SINGOLI)
        ax.plot(lim, lim, **LINEA_11)
        retta_regressione(ax, m, lim)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        # stessi tick su x e y
        tick = [t for t in matplotlib.ticker.MaxNLocator(nbins=6).tick_values(*lim) if lim[0] <= t <= lim[1]]
        ax.set_xticks(tick); ax.set_yticks(tick)
        ax.set_xlabel(cfg["xl"], fontsize=fs)
        ax.set_ylabel(cfg["yl"], fontsize=fs)
        ax.tick_params(axis="both", labelsize=fs)

        # Testo e legenda creati in posizione provvisoria, poi si misura l'altezza (in frazione degli
        # assi) e si riposizionano in un blocco centrato in verticale a destra degli assi
        handles = handles_anni(colori_anni, c["anno"], 9, c["orbita"]) + handles_orbite(c["orbita"], 9) + handles_linee()
        txt = ax.text(1.04, 0.5, testo_metriche(m, var, f"{n}x{n} px - {nome_ron(ron, c)}"), transform=ax.transAxes,
                      va="top", ha="left", fontsize=fs, bbox=BOX_TESTO)
        leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.04, 0.5), fontsize=fs,
                        ncols=2 if c["anno"].nunique() > 4 else 1, handletextpad=0.3, borderaxespad=0)
        fig.canvas.draw()
        r, inv = fig.canvas.get_renderer(), ax.transAxes.inverted()
        h_txt = txt.get_bbox_patch().get_window_extent(r).transformed(inv).height
        h_leg = leg.get_window_extent(r).transformed(inv).height
        top = 0.5 + (h_txt + GAP_FUORI + h_leg) / 2
        txt.set_y(top)
        leg.set_bbox_to_anchor((1.04, top - h_txt - GAP_FUORI), transform=ax.transAxes)

        nome_bpp = "" if bpp == "-" else f"_bpp{bpp}"
        salva(fig, os.path.join(out_dir, "scatter_singoli", var, fase,
                                f"{var}_{fase}_{dw}_{gr}_{str(ron).replace(' ', '_')}_{n}px{nome_bpp}.png"))


def scatter_cumulati(d, var, fase, dw, out_dir, colori_anni, fs=FS_PANNELLI):
    """1) Una figura per gruppo e bpp: righe = RON, colonne = n_pix; colori = anno."""
    cfg = VARS[var]
    rons, npix = ordina_ron(d["RON"].unique()), sorted(d["n_pix"].unique())
    for (gr, bpp), g in d.groupby(["gruppo", "b_pp"]):
        lim = limiti(g)
        fig, axes = plt.subplots(len(rons), len(npix), figsize=(4.6 * len(npix), 4.4 * len(rons)),
                                 squeeze=False, sharex=True, sharey=True)
        for i, ron in enumerate(rons):
            for j, n in enumerate(npix):
                ax = axes[i, j]
                c = g[(g["RON"] == ron) & (g["n_pix"] == n)]
                disegna_punti(ax, c, colori_anni, S_PANNELLI)
                m = metriche(c["x"], c["y"])
                ax.plot(lim, lim, **LINEA_11)
                retta_regressione(ax, m, lim)
                ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
                ax.text(0.03, 0.97, testo_metriche(m, var),
                        transform=ax.transAxes, va="top", fontsize=fs - 3, bbox=BOX_TESTO)
                ax.set_title(f"{nome_ron(ron, c)} - {n}x{n} px", fontsize=fs)
                ax.tick_params(axis="both", labelsize=fs - 2)
                if i == len(rons) - 1:
                    ax.set_xlabel(cfg["xl"], fontsize=fs)
                if j == 0:
                    ax.set_ylabel(cfg["yl"], fontsize=fs)
        fig.legend(handles=handles_anni(colori_anni, g["anno"], 8, g["orbita"]) + handles_orbite(g["orbita"], 8) + handles_linee(), fontsize=fs,
                   title_fontsize=fs, loc="center left", bbox_to_anchor=(1.0, 0.5))
        tit_bpp = "" if bpp == "-" else f" - bpp {bpp}"
        fig.suptitle(f"{var} cumulato {testo_anni(g['anno'].unique())} - stazioni {gr} - fase {fase} - "
                     f"downsamp {dw}{tit_bpp}{NOTA_TITOLO}", fontsize=FS_TITOLO)
        plt.tight_layout()
        nome_bpp = "" if bpp == "-" else f"_bpp{bpp}"
        salva(fig, os.path.join(out_dir, "scatter_cumulati", f"{var}_{fase}_{dw}_{gr}{nome_bpp}.png"))


def grafici_per_anno(m_anno, var, fase, dw, out_dir, fs=FS_PANNELLI):
    """2) Una figura per gruppo: righe = RON, colonne = metriche; colore = n_pix, stile = bpp."""
    u = VARS[var]["unita"]
    npix = sorted(m_anno["n_pix"].unique())
    bpps = sorted(m_anno["b_pp"].astype(str).unique())
    cmap = plt.get_cmap("viridis")
    col_n = {n: cmap(k / max(len(npix) - 1, 1)) for k, n in enumerate(npix)}
    stili = dict(zip(bpps, ["-", "--", ":", "-."] * 3))
    rons = ordina_ron(m_anno["RON"].unique())
    for gr, g in m_anno.groupby("gruppo"):
        fig, axes = plt.subplots(len(rons), len(METRICHE_ANNO), figsize=(3 * len(METRICHE_ANNO), 3 * len(rons)),
                                 squeeze=False, sharex=True)
        for i, ron in enumerate(rons):
            for j, met in enumerate(METRICHE_ANNO):
                ax = axes[i, j]
                for (n, bpp), c in g[g["RON"] == ron].groupby(["n_pix", g["b_pp"].astype(str)]):
                    c = c.sort_values("anno")
                    ax.plot(c["anno"], c[met], marker="o", markeredgecolor="black", markeredgewidth=0.3,
                            lw=2, color=col_n[n], ls=stili[bpp])
                if met == "bias":
                    ax.axhline(0, color="black", lw=1)
                tit_u = f" [{u}]" if u and met in ("RMSE", "bias") else ""
                ax.set_title(f"{ron} - {met}{tit_u}", fontsize=fs)
                ax.tick_params(axis="both", labelsize=fs - 2)
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
                if met == "n":
                    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
                if i == len(rons) - 1:
                    ax.set_xlabel("anno", fontsize=fs)
        handles = [plt.Line2D([], [], color=col_n[n], marker="o", markeredgecolor="black", markeredgewidth=0.3,
                              lw=2, label=f"{n}x{n} px") for n in npix]
        if bpps != ["-"]:
            handles += [plt.Line2D([], [], color="grey", lw=2, ls=stili[b], label=f"bpp {b}") for b in bpps]
        fig.legend(handles=handles, fontsize=fs, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.suptitle(f"{var} - metriche per anno - stazioni {gr} - fase {fase} - downsamp {dw}{NOTA_TITOLO}",
                     fontsize=FS_TITOLO)
        plt.tight_layout()
        salva(fig, os.path.join(out_dir, "metriche_per_anno", f"{var}_{fase}_{dw}_{gr}.png"))


def heatmap_cumulate(m_cum, var, fase, dw, out_dir, fs=FS_PANNELLI):
    """3) Heatmap: righe = gruppo / RON, colonne = n_pix / bpp; un pannello per metrica."""
    u = VARS[var]["unita"]
    t = m_cum.copy()
    t["riga"] = t["gruppo"] + " / " + t["RON"]
    t["colonna"] = t["n_pix"].astype(str) + "px" + np.where(t["b_pp"].astype(str) == "-", "", " / bpp " + t["b_pp"].astype(str))
    fig, axes = plt.subplots(1, len(METRICHE_HEAT), figsize=(1.4 * t["colonna"].nunique() * len(METRICHE_HEAT) + 3,
                                                             0.6 * t["riga"].nunique() + 2), squeeze=False)
    for ax, met in zip(axes[0], METRICHE_HEAT):
        p = t.pivot(index="riga", columns="colonna", values=met)
        cmap = "RdYlGn" if met == "R" else "RdYlGn_r"
        im = ax.imshow(p.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(p.shape[1]), p.columns, rotation=45, ha="right")
        ax.set_yticks(range(p.shape[0]), p.index)
        ax.tick_params(axis="both", labelsize=fs - 2)
        ax.grid(False)
        for (r, c), v in np.ndenumerate(p.values):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.2f}" if met == "R" else f"{v:.3f}", ha="center", va="center", fontsize=fs - 3)
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.ax.tick_params(labelsize=fs - 2)
        ax.set_title(met + (f" [{u}]" if u and met in ("RMSE", "bias") else ""), fontsize=fs)
    fig.suptitle(f"{var} - metriche cumulate su tutti gli anni - fase {fase} - downsamp {dw}{NOTA_TITOLO}",
                 fontsize=FS_TITOLO)
    plt.tight_layout()
    salva(fig, os.path.join(out_dir, "heatmap_cumulate", f"{var}_{fase}_{dw}.png"))


CHIAVI_RIGA = ["anno", "RON", "n_pix", "b_pp", "downsamp_wind", "station", "time"]
CHIAVI_CASO = ["station", "anno", "RON", "n_pix", "b_pp", "downsamp_wind"]


def _norm_chiavi(d):
    """Tipi uniformi per l'unione tra CSV delle coppie e tabella VWC (stazione testo, bpp arrotondato)."""
    d = d.copy()
    d["station"] = d["station"].astype(str).str.strip()
    d["b_pp"] = pd.to_numeric(d["b_pp"], errors="coerce").round(4)
    for c in ["anno", "n_pix"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    d["RON"] = d["RON"].astype(str)
    d["downsamp_wind"] = d["downsamp_wind"].astype(str)
    return d


def aggiungi_rough_fonte(d, path_csv):
    """
    Se il CSV delle coppie non ha la colonna rough_fonte (run precedenti), la prende dalla tabella
    VWC_insitu_stazioni_<stesso tag>.xlsx salvata dallo script principale nella stessa cartella.
    """
    if "rough_fonte" in d.columns and d["rough_fonte"].notna().any():
        return d
    nome = os.path.basename(path_csv).replace("coppie_insitu_vs_S1_", "VWC_insitu_stazioni_")
    path_vwc = os.path.join(os.path.dirname(path_csv), os.path.splitext(nome)[0] + ".xlsx")
    if not os.path.exists(path_vwc):
        raise FileNotFoundError(f"{path_csv} non ha la colonna rough_fonte e non trovo {path_vwc}: "
                                "impossibile sapere da dove viene la roughness (usa --anche-rough-s1 per non filtrare)")
    t = pd.read_excel(path_vwc)
    mancano = [c for c in CHIAVI_CASO + ["rough_fonte"] if c not in t.columns]
    if mancano:
        raise KeyError(f"{path_vwc}: colonne mancanti {mancano}")
    t = _norm_chiavi(t[CHIAVI_CASO + ["rough_fonte"]]).drop_duplicates(CHIAVI_CASO)
    d = _norm_chiavi(d.drop(columns=["rough_fonte"], errors="ignore")).merge(t, on=CHIAVI_CASO, how="left")
    print(f"  rough_fonte letta da {path_vwc}: {d['rough_fonte'].value_counts(dropna=False).to_dict()}")
    return d


def leggi_coppie(paths, solo_rough_insitu=SOLO_ROUGH_INSITU):
    """Legge uno o più CSV delle coppie (es. run separati per gruppi di anni), li unisce e toglie i doppioni."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    parti = []
    for p in paths:
        d = pd.read_csv(p, parse_dates=["time"])
        print(f"{p}: {len(d)} righe, anni {sorted(d['anno'].unique())}")
        if solo_rough_insitu:
            d = aggiungi_rough_fonte(d, p)
            n_casi = d.groupby(CHIAVI_CASO).ngroups
            escl = d.loc[d["rough_fonte"] != "in situ", CHIAVI_CASO].drop_duplicates()
            d = d[d["rough_fonte"] == "in situ"]
            print(f"  roughness in situ: tengo {n_casi - len(escl)} casi stazione/anno/RON/n_pix/bpp/downsamp "
                  f"su {n_casi}; escluse (almeno in un caso): {sorted(escl['station'].unique())}")
        parti.append(d)
    df = pd.concat(parti, ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates(subset=CHIAVI_RIGA, keep="last")   # se un anno è in più file tengo l'ultimo
    if len(df) < n0:
        print(f"Rimosse {n0 - len(df)} righe duplicate (anni presenti in più file)")
    return df


def testo_anni(anni):
    """[2016, 2017, 2018, 2019, 2021, 2022] -> '2016-2019, 2021-2022'."""
    anni, blocchi = sorted(int(a) for a in anni), []
    for a in anni:
        if blocchi and a == blocchi[-1][1] + 1:
            blocchi[-1][1] = a
        else:
            blocchi.append([a, a])
    return ", ".join(f"{i}" if i == f else f"{i}-{f}" for i, f in blocchi)


def plot_riepilogo(path_csv, out_dir=None, solo_rough_insitu=SOLO_ROUGH_INSITU):
    """path_csv: un percorso o una lista di percorsi di CSV delle coppie."""
    with plt.rc_context(STILE):
        _plot_riepilogo(path_csv, out_dir, solo_rough_insitu)


def _plot_riepilogo(path_csv, out_dir, solo_rough_insitu):
    global NOTA_TITOLO
    NOTA_TITOLO = " - solo roughness in situ" if solo_rough_insitu else ""
    primo = path_csv if isinstance(path_csv, (str, os.PathLike)) else path_csv[0]
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(primo)),
                                      "grafici_riepilogo_anni" + ("_rough_insitu" if solo_rough_insitu else ""))
    df = leggi_coppie(path_csv, solo_rough_insitu)
    if df.empty:
        print("Nessuna coppia rimasta dopo il filtro: grafici non prodotti")
        return
    anni = sorted(df["anno"].unique())
    print(f"Anni nel riepilogo: {testo_anni(anni)}")
    cmap = plt.get_cmap("tab10" if len(anni) <= 10 else "tab20")
    colori_anni = {a: cmap(k % cmap.N) for k, a in enumerate(anni)}
    SIMBOLO_ORBITA.clear()
    SIMBOLO_ORBITA.update({o: SIMBOLI_ORBITE[k % len(SIMBOLI_ORBITE)]
                           for k, o in enumerate(sorted(df["RON"].astype(str).unique()))})

    tab_anno, tab_cum = [], []
    chiavi = ["gruppo", "RON", "n_pix", "b_pp"]
    for var, cfg in VARS.items():
        if not colonne_presenti(df, var):
            continue
        d_var = prepara(df, var)
        for fase in cfg["fasi"]:
            d_f = d_var if fase == "tutte" else d_var[d_var["phase"] == fase]
            for dw, d in d_f.groupby("downsamp_wind"):
                print(f"{var} - fase {fase} - downsamp {dw}: {len(d)} coppie")
                m_anno = pd.DataFrame([{**dict(zip(chiavi + ["anno"], k)), **metriche(g["x"], g["y"])}
                                       for k, g in d.groupby(chiavi + ["anno"])])
                m_cum = pd.DataFrame([{**dict(zip(chiavi, k)), **metriche(g["x"], g["y"])}
                                      for k, g in d.groupby(chiavi)])
                if m_cum.empty:
                    continue
                for t, lista in [(m_anno, tab_anno), (m_cum, tab_cum)]:
                    lista.append(t.assign(variabile=var, unita=cfg["unita"], fase=fase, downsamp_wind=dw))

                scatter_cumulati(d, var, fase, dw, out_dir, colori_anni)
                scatter_singoli(d, var, fase, dw, out_dir, colori_anni)
                grafici_per_anno(m_anno, var, fase, dw, out_dir)
                heatmap_cumulate(m_cum, var, fase, dw, out_dir)

    os.makedirs(out_dir, exist_ok=True)
    ordine = ["variabile", "unita", "fase", "downsamp_wind"] + chiavi
    with pd.ExcelWriter(os.path.join(out_dir, "metriche_riepilogo_anni.xlsx"), engine="openpyxl") as w:
        if tab_cum:
            t = pd.concat(tab_cum, ignore_index=True)
            t[ordine + [c for c in t.columns if c not in ordine]].round(4).to_excel(w, sheet_name="cumulate", index=False)
        if tab_anno:
            t = pd.concat(tab_anno, ignore_index=True)
            t[ordine + ["anno"] + [c for c in t.columns if c not in ordine + ["anno"]]].round(4) \
                .to_excel(w, sheet_name="per_anno", index=False)
    print(f"Grafici riepilogativi salvati in {out_dir}")


if __name__ == "__main__":
    import argparse
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description="Grafici riepilogativi su tutti gli anni dai CSV delle coppie in situ / S1")
    ap.add_argument("csv", nargs="*",
                    help="file coppie_insitu_vs_S1_*.csv da unire (se omessi: tutti quelli di DIR_INPUT/PATTERN_CSV)")
    ap.add_argument("-o", "--out", default=DIR_OUTPUT, help="cartella di output (default: DIR_OUTPUT)")
    ap.add_argument("--anche-rough-s1", action="store_true",
                    help="non filtra: tiene anche le stazioni con roughness di riferimento dalla mappa S1")
    args = ap.parse_args()

    files = args.csv or sorted(glob.glob(os.path.join(DIR_INPUT, PATTERN_CSV)))
    if not files:
        sys.exit(f"Nessun file trovato: {os.path.join(DIR_INPUT, PATTERN_CSV)}")
    print(f"File in ingresso ({len(files)}):")
    for f in files:
        print(f"  {f}")
    plot_riepilogo(files, args.out, solo_rough_insitu=not args.anche_rough_s1)
