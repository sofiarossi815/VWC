"""
Simulazione a larga scala di regole att2vol alternative (solo analisi, l'algoritmo non cambia).

Domanda: con una regola meno rigida sui frame di volume DOPO l'inizio, quanti pixel in più passano alla fase
di volume nella barbabietola (Rur) e nel pomodoro (Tavoliere)? E nel grano, dove un att2vol è indesiderato
(V18: VWC esplosivo su fasi attenuate lunghe, SENSAGRI 2018), quanto peggiorerebbe?

Regola V18 (run_dynamic_att2vol_V2 come chiamata in main_VWC_V11): per ogni ciclo, prima data t > bare2veg con
  - prima: 3 frame t-3..t-1 di classe 1 (non volume; classe 0/NaN non conta, ATT2VOL_NODATA_NOT_NONVOL),
  - dopo:  3 frame t..t+2 di classe 2 (volume),
  - salto: VH(t) - ultimo VH valido prima di t <= 5 dB (ATT2VOL_JUMP_MAX_DB),
  ripiego (solo pixel senza att2vol): almeno 2 dei 3 frame prima non volume; att2vol = frame t-1.
Varianti: cambia solo la condizione "dopo" (prima, ripiego e salto invariati):
  - '2 consecutivi': t, t+1 volume
  - '2 su 3':        t volume e almeno 2 di t..t+2 volume
  - '3 su 5':        t volume e almeno 3 di t..t+4 volume
Asse dei tempi: date del VV (nov anno-1 -> ott anno, come il ciclo 1 di main), classe e VH allineati alle date
del VV (data senza classe = NaN). bare2veg di ciclo 1 e 2 dalle mappe V18 (DOY).
Validazione: la regola V18 simulata viene confrontata con mappa_att2vol_DOY del run (per ciclo).

    python analysis_att2vol_rule_largescale.py Cologne
    python analysis_att2vol_rule_largescale.py ApulianTav
"""
import os
import sys
import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import textwrap

sys.path.insert(0, '/home/rossi/VWC/py_VWC/utils')
from utils_SQLite_quaries import get_filtered_data, get_masking_data   # stesse query di main_VWC_V11


def concat_and_dedup(df_prec=None, df_curr=None):
    """Copia di utils.concat_and_dedup (utils.py importa moduli non necessari qui): primo file per data."""
    df = pd.concat([df_prec, df_curr], ignore_index=True) if df_prec is not None else df_curr
    return df.drop_duplicates(subset=['date'], keep='first').sort_values('date').reset_index(drop=True)

############################################
# -------------- PARAMETERS ----------------
############################################
DB = '/home/rossi/PySQLite/sentinel1_metadata.db'
SITO = sys.argv[1] if len(sys.argv) > 1 else 'Cologne'
V = 18
JUMP_MAX_DB = 5.0
DR = '/home/rossi/mnt/hav/soil/work/data_SR'
CFG = {
    'Cologne': dict(ANNI=[2021, 2022, 2023, 2024, 2025], RONS=['D37', 'A88', 'D139', 'A15'],
                    COLTURE={'Sugar beet': 'barbabietola', 'Winter soft wheat': 'grano tenero'}, LUOGO='Rur'),
    'ApulianTav': dict(ANNI=list(range(2017, 2026)), RONS=['D124', 'A146', 'A44'],
                       COLTURE={'Tomato': 'pomodoro', 'Winter cereals': 'cereali vernini (grano duro)'},
                       LUOGO='Tavoliere'),
}
globals().update(CFG[SITO])
MAPS = f'{DR}/VWC/roughness_V{V}/{SITO}/mappe_per_VWC_{{a}}_S1_{{r}}/mappa_{{m}}_DOY_{SITO}_10_{{c}}.tif'
LU_SHP = f'{DR}/{SITO}/shapefiles/landuse_upd_{{a}}.shp'
LU_TIF = f'{DR}/{SITO}/rasters/landuse_upd_{{a}}.tif'
OUT = f'/home/rossi/VWC/{SITO}/att2vol_rule_largescale_V{V}'
os.makedirs(OUT, exist_ok=True)

# (nome, n frame dopo da guardare, minimo di frame di volume nella finestra; il frame t deve essere volume)
REGOLE = [('V18 (3 consecutivi)', 3, 3), ('2 consecutivi', 2, 2), ('2 su 3', 3, 2), ('3 su 5', 5, 3)]

FS = 17
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
COL_REGOLA = ['#191919', '#257de0', '#f47230', '#00b894']   # V18 in nero (riferimento), varianti in ordine di palette
LS_REGOLA = ['-', '--', '--', '--']


############################################
# ------------- LETTURA DATI ---------------
############################################
def pixel_colture(anno):
    """Indici piatti dei pixel delle colture e RASTER_ID/coltura per pixel, sulla griglia della carta colturale."""
    shp = gpd.read_file(LU_SHP.format(a=anno), ignore_geometry=True)
    shp = shp[shp['CROP'].isin(COLTURE)]
    crop_by_id = dict(zip(shp['RASTER_ID'].astype(int), shp['CROP']))
    with rasterio.open(LU_TIF.format(a=anno)) as r:
        lu = r.read(1)
        tr, shape = r.transform, r.shape
    flat = np.flatnonzero(np.isin(lu, list(crop_by_id)))
    rid = lu.ravel()[flat]
    crop = np.array([crop_by_id[i] for i in rid])
    return flat, rid, crop, tr, shape


def lettore(flat, tr, shape):
    def leggi(f, fill=0):
        with rasterio.open(f) as r:
            if r.shape == shape and r.transform.almost_equals(tr, precision=1e-7):
                a = r.read(1)
            else:
                if abs(r.res[0] - tr.a) > 1e-9 or abs(r.res[1] + tr.e) > 1e-9:
                    raise ValueError(f'risoluzione diversa dalla carta colturale: {f}')
                c0 = round((tr.c - r.transform.c) / tr.a)
                r0 = round((tr.f - r.transform.f) / tr.e)
                a = r.read(1, window=rasterio.windows.Window(c0, r0, shape[1], shape[0]),
                           boundless=True, fill_value=fill)
            return a.ravel()[flat].astype(np.float32)
    return leggi


def doy_a_data(doy, anno):
    d = np.full(doy.shape, np.datetime64('NaT'), dtype='datetime64[D]')
    ok = np.isfinite(doy) & (doy != -9999)
    d[ok] = np.datetime64(f'{anno - 1}-12-31') + doy[ok].astype(int)
    return d


def carica(anno, ron):
    """Stack (T, N) di classe e VH sui pixel delle colture, date del VV, mappe bare2veg/att2vol per ciclo."""
    cache = f'{OUT}/dati_{anno}_{ron}.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    o, t = ron[0], ron[1:]
    flat, rid, crop, tr, shape = pixel_colture(anno)
    leggi = lettore(flat, tr, shape)
    df_vv, df_vh, *_ = get_filtered_data(DB, SITO, anno, 1, 10, o, t, 0, 'S1')
    df_vv_p, df_vh_p, *_ = get_filtered_data(DB, SITO, anno - 1, 11, 12, o, t, 0, 'S1')
    df_cl = get_masking_data(DB, SITO, anno, 1, 10, o, t, 2, 'S1')
    df_cl_p = get_masking_data(DB, SITO, anno - 1, 11, 12, o, t, 2, 'S1')
    vv = concat_and_dedup(df_vv_p, df_vv)
    vh = concat_and_dedup(df_vh_p, df_vh).set_index('date')['filepath']
    cl = concat_and_dedup(df_cl_p, df_cl).set_index('date')['filepath']
    date = pd.to_datetime(vv['date'].astype(str)).values.astype('datetime64[D]')
    vh.index = pd.to_datetime(vh.index.astype(str)); cl.index = pd.to_datetime(cl.index.astype(str))
    T, N = len(date), len(flat)
    C = np.full((T, N), np.nan, np.float32)
    H = np.full((T, N), np.nan, np.float32)
    for i, d in enumerate(pd.to_datetime(date)):
        if d in cl.index:
            C[i] = leggi(cl[d], fill=0)
        if d in vh.index:
            h = leggi(vh[d], fill=0)
            H[i] = np.where(h > 0, h, np.nan)
    out = dict(date=date, rid=rid, crop=crop, C=C, H=H)
    for c in ['cycle1', 'cycle2']:
        for m in ['bare2veg', 'att2vol']:
            f = MAPS.format(a=anno, r=ron, m=m, c=c)
            out[f'{m}_{c}'] = doy_a_data(leggi(f, fill=-9999), anno) if os.path.exists(f) else \
                np.full(N, np.datetime64('NaT'), dtype='datetime64[D]')
    np.savez_compressed(cache, **out)
    print(f'letto {anno} {ron}: {T} date, {N} pixel')
    return out


############################################
# --------------- SIMULAZIONE --------------
############################################
def salto_ok(H):
    """(T, N): True dove VH(t) - ultimo VH valido prima di t <= JUMP_MAX_DB (NaN -> True), come _vh_jump_ok."""
    db = np.where(H > 0, 10 * np.log10(H), np.nan)
    ok = np.ones(H.shape, bool)
    last = np.full(H.shape[1], np.nan, np.float32)
    for t in range(H.shape[0]):
        if t > 0:
            ok[t] = ~((db[t] - last) > JUMP_MAX_DB)
        last = np.where(np.isfinite(db[t]), db[t], last)
    return ok


def simula(C, jump_ok, b2v_idx, n_dopo, min_vol, before=3, fallback=2):
    """Indice del frame att2vol (t-1) per pixel; -1 = nessuno. b2v_idx: indice del bare2veg (-1 = assente)."""
    T, N = C.shape
    vol = C == 2
    nonvol = C == 1
    res = np.full(N, -1, np.int32)
    has_b2v = b2v_idx >= 0
    for passata in ('standard', 'ripiego'):
        for t in range(before, T - 1):          # finestre "dopo" troncate alla fine della serie: servono min_vol frame
            dopo = vol[t:t + n_dopo]
            if dopo.shape[0] < min_vol:
                break
            n_prima = nonvol[t - before:t].sum(axis=0)
            prima_ok = n_prima == before if passata == 'standard' else n_prima >= fallback
            if n_dopo == min_vol:
                dopo_ok = dopo.all(axis=0) if dopo.shape[0] == n_dopo else np.zeros(N, bool)
            else:
                dopo_ok = vol[t] & (dopo.sum(axis=0) >= min_vol)
            m = prima_ok & dopo_ok & jump_ok[t] & has_b2v & (t > b2v_idx) & (res < 0)
            res[m] = t - 1
    return res


def indice(date_px, date):
    """Data per pixel -> indice nell'asse dei tempi (-1 se NaT o data non presente)."""
    idx = np.full(date_px.shape, -1, np.int32)
    ok = ~np.isnat(date_px)
    pos = np.searchsorted(date, date_px[ok])
    pos = np.clip(pos, 0, len(date) - 1)
    trovato = date[pos] == date_px[ok]
    tmp = np.full(ok.sum(), -1, np.int32)
    tmp[trovato] = pos[trovato]
    idx[ok] = tmp
    return idx


def analizza(anno, ron):
    d = carica(anno, ron)
    date, C, H = d['date'], d['C'], d['H']
    jump = salto_ok(H)
    righe_px = {}
    val = []
    for c in ['cycle1', 'cycle2']:
        b2v = indice(d[f'bare2veg_{c}'], date)
        a2v_run = indice(d[f'att2vol_{c}'], date)
        for k, (nome, n_dopo, min_vol) in enumerate(REGOLE):
            r = simula(C, jump, b2v, n_dopo, min_vol)
            righe_px[(c, nome)] = r
            if k == 0:   # validazione V18 sui pixel con bare2veg nella finestra simulata
                ok = b2v >= 0
                run_ha, sim_ha = (a2v_run >= 0) & ok, (r >= 0) & ok
                val.append(dict(anno=anno, RON=ron, ciclo=c, n_px_b2v=int(ok.sum()),
                                stesso_esito=round(float(np.mean((run_ha == sim_ha)[ok])), 3),
                                stessa_data=round(float(np.mean((r == a2v_run)[run_ha & sim_ha])), 3)
                                if (run_ha & sim_ha).any() else np.nan,
                                run_con_a2v=round(float(run_ha[ok].mean()), 3),
                                sim_con_a2v=round(float(sim_ha[ok].mean()), 3),
                                date_b2v_fuori_asse=int((~np.isnat(d[f'bare2veg_{c}']) & (b2v < 0)).sum())))
    # per pixel: att2vol in almeno un ciclo e prima data (tra i cicli) per regola
    px = pd.DataFrame(dict(rid=d['rid'], crop=d['crop']))
    for nome, *_ in REGOLE:
        i1, i2 = righe_px[('cycle1', nome)], righe_px[('cycle2', nome)]
        ha = (i1 >= 0) | (i2 >= 0)
        first = np.where(i1 >= 0, i1, i2)
        first = np.where((i1 >= 0) & (i2 >= 0), np.minimum(i1, i2), first)
        px[f'a2v_{nome}'] = ha
        px[f'doy_{nome}'] = np.where(ha, pd.DatetimeIndex(date[np.clip(first, 0, None)]).dayofyear, np.nan)
        px.loc[ha & (pd.DatetimeIndex(date[np.clip(first, 0, None)]).year < anno), f'doy_{nome}'] -= 365
    agg = {f'a2v_{n}': 'mean' for n, *_ in REGOLE}
    agg.update({f'doy_{n}': 'median' for n, *_ in REGOLE})
    campi = px.groupby(['rid', 'crop']).agg(agg).reset_index().assign(anno=anno, RON=ron)
    campi['n_pixel'] = px.groupby(['rid', 'crop']).size().values
    return campi, pd.DataFrame(val)


############################################
# ----------------- FIGURA -----------------
############################################
def figura(campi):
    colture = list(COLTURE)
    rons = [r for r in RONS if (campi['RON'] == r).any()]
    fig, axes = plt.subplots(len(colture), len(rons), figsize=(6.5 * len(rons), 5.2 * len(colture)),
                             sharex=True, sharey=True, squeeze=False)
    for i, cr in enumerate(colture):
        for j, ron in enumerate(rons):
            ax = axes[i, j]
            g = campi[(campi['crop'] == cr) & (campi['RON'] == ron)]
            for k, (nome, *_) in enumerate(REGOLE):
                s = g.groupby('anno')[f'a2v_{nome}'].median() * 100
                ax.plot(s.index, s.values, color=COL_REGOLA[k], ls=LS_REGOLA[k], lw=2.4 if k == 0 else 1.8,
                        marker='o', ms=6, label=nome)
            ax.set_ylim(-3, 103)
            ax.set_xticks(ANNI)
            ax.set_xticklabels([str(a)[2:] for a in ANNI])
            ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
            for s_ in ['top', 'right']:
                ax.spines[s_].set_visible(False)
            ax.tick_params(colors=TXT2, labelsize=FS - 2)
            if i == 0:
                ax.set_title(ron, color=TXT, fontsize=FS + 1, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{COLTURE[cr]}\n% pixel con att2vol', color=TXT, fontsize=FS - 1)
            if i == len(colture) - 1:
                ax.set_xlabel('anno', color=TXT, fontsize=FS - 1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(l), frameon=False, fontsize=FS - 1,
               bbox_to_anchor=(0.5, 0.965), labelcolor=TXT, title='regola att2vol (frame di volume dopo l\'inizio)',
               title_fontsize=FS - 1)
    fig.suptitle(f'{LUOGO}: quota di pixel con att2vol per campo (mediana tra i campi) con regole diverse',
                 fontsize=FS + 3, fontweight='bold', color=TXT, y=1.0)
    testo = ('Simulazione sui pixel dei campi della carta colturale (bare2veg delle mappe V18, cicli 1 e 2, asse nov-ott). '
             'Tutte le regole: 3 frame non volume prima (ripiego 2 su 3) e salto di VH <= 5 dB; cambia solo la condizione '
             'dopo l\'inizio. Nel grano un att2vol è indesiderato (fase di volume con b ridotto su fasi attenuate lunghe).')
    fs = FS - 3
    fig.text(0.5, 0.005, textwrap.fill(testo, int(fig.get_figwidth() * 72 / (fs * 0.55))),
             ha='center', va='bottom', fontsize=fs, color=TXT2)
    fig.tight_layout(rect=[0, 0.06, 1, 0.88])
    out = f'{OUT}/att2vol_regole_{SITO}_V{V}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvato', out)


if __name__ == '__main__':
    L, VAL = [], []
    for a in ANNI:
        for ron in RONS:
            try:
                c, v = analizza(a, ron)
            except Exception as e:
                print(f'[SALTO] {a} {ron}: {e}')
                continue
            L.append(c); VAL.append(v)
            print(v.to_string(index=False, header=False))
    campi = pd.concat(L, ignore_index=True)
    val = pd.concat(VAL, ignore_index=True)
    campi.to_csv(f'{OUT}/att2vol_regole_per_campo_{SITO}_V{V}.csv.gz', index=False)
    figura(campi)
    # riepilogo: per coltura, anno, orbita: mediana tra i campi della quota di pixel con att2vol e data mediana
    righe = []
    for (cr, a, ron), g in campi.groupby(['crop', 'anno', 'RON']):
        r = dict(coltura=cr, anno=a, RON=ron, n_campi=len(g))
        for nome, *_ in REGOLE:
            r[f'quota_{nome}'] = round(100 * g[f'a2v_{nome}'].median(), 1)
            r[f'campi>=50%_{nome}'] = round(100 * (g[f'a2v_{nome}'] >= 0.5).mean(), 1)
            r[f'doy_{nome}'] = g[f'doy_{nome}'].median()
        righe.append(r)
    tab = pd.DataFrame(righe)
    with pd.ExcelWriter(f'{OUT}/att2vol_regole_riepilogo_{SITO}_V{V}.xlsx') as w:
        tab.to_excel(w, sheet_name='riepilogo', index=False)
        val.to_excel(w, sheet_name='validazione_V18', index=False)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
    print(val.to_string(index=False))
    print(tab.groupby(['coltura', 'anno'])[[c for c in tab.columns if c.startswith('quota_')]].median().round(1))
