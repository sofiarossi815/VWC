import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def fix_italian_number(s):
    s = str(s).strip()
    if s.count('.') > 1:
        s = s.replace('.', '')
    try:
        return float(s)
    except ValueError:
        return np.nan

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = 'ApulianTav'
ANNO = 2022
dir_EASICROM = f'/ocean/work/data_SR/{SITO}/simulation_results_Forcing_20260702'
pathlist = os.listdir(dir_EASICROM)

rows = []
all_data = {}

for filename in pathlist:
    if filename.endswith('.csv'):
        filepath = os.path.join(dir_EASICROM, filename)

        with open(filepath, 'r', encoding='utf-8-sig') as f:
            first_line = f.readline()
        sep = ';' if first_line.count(';') > first_line.count(',') else ','

        df_ESICROM = pd.read_csv(filepath, sep=sep, encoding='utf-8-sig')
        df_ESICROM.columns = df_ESICROM.columns.str.strip()

        if 'Date' not in df_ESICROM.columns:
            print(f"??  Colonna 'Date' non trovata, salto {filename}")
            continue

        for col in df_ESICROM.columns:
            if col != 'Date':
                df_ESICROM[col] = df_ESICROM[col].apply(fix_italian_number)
        def parse_date(s):
            s = str(s).strip()
            # Formato DD/MM/YYYY
            if '/' in s:
                return pd.to_datetime(s, format='%d/%m/%Y')
            # Formato YYYY-MM-DD
            elif '-' in s:
                return pd.to_datetime(s, format='%Y-%m-%d')
            return pd.NaT

        df_ESICROM['Date'] = df_ESICROM['Date'].apply(parse_date)

        #df_ESICROM['Date'] = pd.to_datetime(df_ESICROM['Date'], format='mixed', dayfirst=True)

        raster_id = re.findall(r'\d+', filename)[0]
        date_keys = df_ESICROM['Date'].dt.strftime('%Y%m%d').tolist()
        pwc_converted = df_ESICROM['PWC adj (kg/ha)'].values / 10000

        s = pd.Series(pwc_converted, index=date_keys, name=raster_id)
        rows.append(s)
        all_data[raster_id] = (df_ESICROM['Date'], pwc_converted)

if not rows:
    print("??  Nessun file letto correttamente!")
else:
    # Unione di tutte le date e allineamento
    all_dates = sorted(set().union(*[s.index for s in rows]))
    print(f"Date totali: {len(all_dates)} | {all_dates[0]} ? {all_dates[-1]}")

    rows_aligned = [s.reindex(all_dates) for s in rows]

    df_out = pd.concat(rows_aligned, axis=1).T
    df_out.index.name = 'RASTER_ID'
    df_out = df_out.reset_index()
    df_out.columns = ['RASTER_ID'] + all_dates  # all_dates è già ordinato
    df_out.rename(columns={'RASTER_ID': 'id'}, inplace=True)

    print(df_out.shape)
    print(df_out)
    df_out.to_excel(f'/home/rossi/{SITO}/EASICROM_LAI_forcing_{ANNO}.xlsx', index=False)
    print("Salvato!")

############################################
# -------------- GRAFICO -------------------
############################################
fig, ax = plt.subplots(figsize=(14, 5))
for raster_id, (dates, pwc_converted) in all_data.items():
    ax.plot(dates, pwc_converted, linewidth=0.8, alpha=0.6, label=f'ID {raster_id}')

ax.set_title(f'PWC adj  {SITO} {ANNO}', fontsize=13)
ax.set_xlabel('Data')
ax.set_ylabel('PWC adj (kg/m²)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator())
plt.xticks(rotation=45)
if len(all_data) <= 20:
    ax.legend(fontsize=7, ncol=2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
out_plot = f'/home/rossi/{SITO}/EASICROM_PWC_{ANNO}.png'
plt.savefig(out_plot, dpi=150)
plt.show()
print(f"Grafico salvato in: {out_plot}")
