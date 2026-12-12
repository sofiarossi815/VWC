"""
SARSense 2019 (Cologne): confronto tra VWC SAR a 250 m nei pixel delle ESU e VWC misurato per campo.

Le misure di SARSense sono disponibili solo come valore medio per campo (SARSENSE_VWC_org_agg.xlsx),
ma le posizioni delle ESU di campionamento sono note (geojson per le due date). Quindi:
  1. ESU di ogni data -> campo che le contiene (point-in-polygon con lo shapefile dei campi);
     controllo che il campo coincida con quello delle tabelle di laboratorio;
  2. per ogni orbita: data SAR più vicina alla data di campionamento entro T_DAYS;
  3. pixel della mappa TYPE (default 250m_sm_avg) che contiene ogni ESU; i pixel ripetuti nello
     stesso campo (più ESU nello stesso pixel) sono contati una volta sola;
  4. VWC del campo = media dei pixel unici con stima (NaN esclusi e contati, zeri = suolo nudo inclusi);
  5. confronto con la misura di campo: scatter e metriche per orbita, per data e complessive.
"""
import os
import re
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))       # /home/rossi/VWC
for p in (root_dir, current_dir):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np
import pandas as pd
import geopandas as gpd

from py_VWC.utils.utils_SQLite_quaries import get_VWC_data
import explore_insitu_pixel_250m as px      # pixel_index, read_pixel, metrics, plot_scatter

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SITO = 'Cologne'
SENS = 'S1'
V = 18
version = f'_V{V}'
TYPE = '250m_sm_avg'
ANNO = 2019
RONs = ['D37', 'A88', 'D139', 'A15']
bpp_list = [0.12]
T_DAYS = 5
# classi CROP dello shapefile usate in grafici e metriche (come sel_crops di explore_SARSENSE_ICOS_rur)
SEL_CROPS = ['Winter cereals', 'Spring cereals']

ESU_DIR = ('/home/rossi/mnt/ocean/projects/SARSense/data_campaigns/SARSense Campaign 2019/'
           'from_Carsten_&_David/SARSense2019/Data/Plant_measurements_geoloc/Data')
ESU_FILES = {pd.Timestamp('2019-06-25'): f'{ESU_DIR}/plant_sampling_20190625.geojson',
             pd.Timestamp('2019-08-07'): f'{ESU_DIR}/plant_sampling_20190807.geojson'}
LAB_FILES = {pd.Timestamp('2019-06-25'): f'{ESU_DIR}/SarSense_SEL_Juni2019_A.xlsx',
             pd.Timestamp('2019-08-07'): f'{ESU_DIR}/Ergebnisse_SarSense_07_08_2019_SEL_VG_August2019.xlsx'}
FIELDS_SHP = '/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp'
MEAS_FILE = '/home/rossi/VWC/SARSense/SARSENSE_VWC_org_agg.xlsx'    # VWC medio per campo (come explore_SARSENSE)

OUT_DIR = f'/home/rossi/VWC/SARSense/insitu_pixel{version}_{TYPE}'
px.TYPE = TYPE


############################################
# -------------- FUNCTIONS -----------------
############################################
def load_esu():
    """ESU di tutte le date con il campo che le contiene (Field_ID) e la classe dello shapefile."""
    fields = gpd.read_file(FIELDS_SHP)[['Field_ID', 'CROP', 'geometry']].rename(columns={'CROP': 'CROP_shp'})
    out = []
    for date, f in ESU_FILES.items():
        p = gpd.read_file(f).to_crs(fields.crs)
        j = gpd.sjoin(p, fields, how='left', predicate='within')
        n_dup = int(j.index.duplicated().sum())
        n_out = int(j['Field_ID'].isna().sum())
        print(f"[{date:%Y-%m-%d}] {len(p)} ESU, {n_out} fuori dai campi, {n_dup} in più campi")
        j = j[~j.index.duplicated()]
        out.append(pd.DataFrame({'date_biom': date, 'ESU': j['point_ID'].astype(str).str.strip(),
                                 'Field_ID': j['Field_ID'], 'CROP_shp': j['CROP_shp'],
                                 'lon': j.geometry.x, 'lat': j.geometry.y}))
    return pd.concat(out, ignore_index=True)


def check_lab(esu):
    """Confronta il campo da point-in-polygon con il FID delle tabelle di laboratorio (Feldmessungen)."""
    rows = []
    for date, f in LAB_FILES.items():
        x = pd.read_excel(f, sheet_name='Feldmessungen')
        x.columns = [str(c).strip() for c in x.columns]
        x = x[['Plant species', 'FID', 'Sample No.']].ffill().dropna()
        x = x.assign(ESU=x['Sample No.'].astype(str).str.strip(), FID_lab=x['FID'].astype(str).str.strip(),
                     date_biom=date)[['date_biom', 'ESU', 'FID_lab', 'Plant species']].drop_duplicates()
        rows.append(x)
    lab = pd.concat(rows, ignore_index=True)
    m = esu.merge(lab, on=['date_biom', 'ESU'], how='outer', indicator=True)
    m['check'] = np.select([m['_merge'] == 'left_only', m['_merge'] == 'right_only',
                            m['Field_ID'] != m['FID_lab']],
                           ['solo geojson', 'solo laboratorio', 'campo diverso'], 'ok')
    bad = m[m['check'] != 'ok']
    print(f"Controllo ESU-campo con le tabelle di laboratorio: {int((m['check'] == 'ok').sum())} ok"
          + ('' if bad.empty else f", da verificare:\n{bad[['date_biom', 'ESU', 'Field_ID', 'FID_lab', 'check']].to_string(index=False)}"))
    return m.drop(columns='_merge')


def load_measurements():
    """VWC misurato per campo e data (formato lungo: FID, CROP, date_biom, biom_value)."""
    a = pd.read_excel(MEAS_FILE)
    a = a.melt(id_vars=['CROP', 'FID'], var_name='date_biom', value_name='biom_value')
    a['date_biom'] = pd.to_datetime(a['date_biom'])
    a['FID'] = a['FID'].astype(str).str.strip()
    return a


def field_pixels(esu, ron, bpp):
    """Valori dei pixel delle ESU alla data SAR più vicina e media per campo (pixel unici)."""
    orb, trk = re.match(r'([A-Z])(\d+)', ron).groups()
    df_vwc = get_VWC_data(DB_NAME, SITO, ANNO, 1, 12, orb, trk, bpp, SENS, V, TYPE)
    if df_vwc is None or df_vwc.empty:
        print(f"  [{ron} bpp {bpp}] nessuna mappa VWC {TYPE} V{V}: salto")
        return None, None
    sar = (df_vwc.sort_values('date').drop_duplicates('date')[['date', 'filepath']]
           .rename(columns={'date': 'date_vwc'}))

    e = esu.copy()
    e['row'], e['col'] = px.pixel_index(e, sar['filepath'].iloc[0])
    e = pd.merge_asof(e.sort_values('date_biom'), sar, left_on='date_biom', right_on='date_vwc',
                      direction='nearest', tolerance=pd.Timedelta(days=T_DAYS))
    e = e.dropna(subset=['row', 'date_vwc'])
    e['VWC'] = [px.read_pixel(p, r, c) for p, r, c in zip(e['filepath'], e['row'], e['col'])]
    e['RON'], e['bpp'] = ron, bpp
    e['days_difference'] = (e['date_vwc'] - e['date_biom']).dt.days.abs()

    # pixel unici per campo e data
    u = e.drop_duplicates(['date_biom', 'Field_ID', 'row', 'col'])
    f = (u.groupby(['date_biom', 'date_vwc', 'days_difference', 'Field_ID'])
         .agg(VWC=('VWC', 'mean'), VWC_std=('VWC', 'std'), n_pixel=('VWC', 'size'),
              n_pixel_valid=('VWC', lambda v: int(v.notna().sum())),
              n_pixel_zero=('VWC', lambda v: int((v == 0).sum())), CROP_shp=('CROP_shp', 'first'))
         .reset_index())
    f = f.merge(e.groupby(['date_biom', 'Field_ID'])['ESU']
                .agg(n_ESU='size', ESU=lambda s: ', '.join(sorted(s))).reset_index(),
                on=['date_biom', 'Field_ID'])
    f['RON'], f['bpp'] = ron, bpp
    print(f"  [{ron} bpp {bpp}] {len(e)} ESU con data SAR entro {T_DAYS} giorni, "
          f"{len(f)} campo-data, {int((f['n_pixel_valid'] < f['n_pixel']).sum())} con pixel NaN, "
          f"{int(f['VWC'].isna().sum())} campi senza stima")
    return e.drop(columns='filepath'), f


############################################
# ----------------- MAIN -------------------
############################################
if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    esu = load_esu()
    check = check_lab(esu)
    meas = load_measurements()

    esu_all, fld_all = [], []
    for ron in RONs:
        for bpp in bpp_list:
            e, f = field_pixels(esu, ron, bpp)
            if e is not None:
                esu_all.append(e)
                fld_all.append(f)
    if not fld_all:
        sys.exit("Nessuna mappa trovata.")
    esu_pix = pd.concat(esu_all, ignore_index=True)
    fld = pd.concat(fld_all, ignore_index=True)

    pairs = fld.merge(meas, left_on=['Field_ID', 'date_biom'], right_on=['FID', 'date_biom'], how='left')
    n_nomeas = int(pairs['biom_value'].isna().sum())
    print(f"\n{len(pairs)} campo-data-orbita, {n_nomeas} senza misura di campo "
          f"({', '.join(sorted(pairs.loc[pairs['biom_value'].isna(), 'Field_ID'].unique()))})")
    pairs = pairs[['bpp', 'RON', 'date_biom', 'date_vwc', 'days_difference', 'Field_ID', 'CROP', 'CROP_shp',
                   'n_ESU', 'ESU', 'n_pixel', 'n_pixel_valid', 'n_pixel_zero', 'biom_value', 'VWC', 'VWC_std']]
    pairs['data'] = pairs['date_biom'].dt.strftime('%Y-%m-%d')
    pairs['selezionato'] = pairs['CROP_shp'].isin(SEL_CROPS)
    print(f"Campi nelle classi {SEL_CROPS}: {', '.join(sorted(pairs.loc[pairs['selezionato'], 'Field_ID'].unique()))}")

    rows = []
    for bpp in bpp_list:
        pb = pairs[(pairs['bpp'] == bpp) & pairs['selezionato']]
        title = f'SARSense {ANNO} cereals - VWC {TYPE}, mean of ESU pixels - bpp {bpp} - {T_DAYS} days'
        kw = dict(xlabel='in situ VWC (field)', ylabel='VWC from S1, ESU pixels')
        px.plot_scatter(pb, 'CROP', 'RON', title,
                        f'{OUT_DIR}/ESUpixel_vs_field_{TYPE}_{ANNO}_bpp_{bpp}_{T_DAYS}d_cereals.png', **kw)
        px.plot_scatter(pb, 'CROP', 'data', title,
                        f'{OUT_DIR}/ESUpixel_vs_field_{TYPE}_{ANNO}_bpp_{bpp}_{T_DAYS}d_cereals_per_data.png', **kw)
        for ron, d in pb.groupby('RON'):
            rows.append(px.metrics(d, f'{ron} bpp {bpp}'))
        for dt, d in pb.groupby('data'):
            rows.append(px.metrics(d, f'{dt} tutte le orbite bpp {bpp}'))
        rows.append(px.metrics(pb, f'tutte le date e orbite bpp {bpp}'))

    out_xlsx = f'{OUT_DIR}/ESUpixel_vs_field_{TYPE}_{ANNO}_{T_DAYS}d_cereals.xlsx'
    with pd.ExcelWriter(out_xlsx) as w:
        pd.DataFrame(rows).to_excel(w, sheet_name='metriche', index=False)
        pairs.to_excel(w, sheet_name='campi', index=False)
        esu_pix.to_excel(w, sheet_name='ESU_pixel', index=False)
        check.to_excel(w, sheet_name='ESU_campo_check', index=False)
        pd.DataFrame([dict(SITO=SITO, ANNO=ANNO, TYPE=TYPE, V=V, T_DAYS=T_DAYS, MEAS_FILE=MEAS_FILE,
                           bpp=', '.join(map(str, bpp_list)), RONs=', '.join(RONs), SEL_CROPS=', '.join(SEL_CROPS))]) \
            .to_excel(w, sheet_name='parametri', index=False)
    print(f"\nSalvato: {out_xlsx}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pairs[pairs['selezionato']][['RON', 'data', 'Field_ID', 'CROP', 'CROP_shp', 'n_ESU', 'n_pixel', 'n_pixel_valid', 'biom_value', 'VWC']]
          .round(2).to_string(index=False))
