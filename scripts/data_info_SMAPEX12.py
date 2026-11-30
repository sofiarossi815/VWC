import pandas as pd
from dbfread import DBF
import os
import numpy as np


# -------------- READ DATAFRAMES---------------
site_id_df = pd.read_excel('/home/rossi/VWC/SMAPVEX12/Field_Sites.xlsx')
biomass_df = pd.read_excel('/home/rossi/VWC/SMAPVEX12/Crop_Biomass.xlsx')
SSM_df = pd.read_excel('/home/rossi/VWC/SMAPVEX12/Soil_Moisture_Handheld.xlsx')

# -------------- Field_Sites.xlsx -------------
field_df = site_id_df[site_id_df['Site_ID'].str.endswith('-1')]
field_id = field_df['Site_ID'].str.split('-').str[0].values
crop_count= field_df['Crop_Type'].value_counts()

print(field_id)
print(crop_count)

results_vwc = []

# -------------- Crop_Biomass.xlsx -------------
for id in field_id:
    crop = site_id_df[site_id_df['Site_ID'] == f'{id}-1']['Crop_Type'].iloc[0]
    biomass_id_df = biomass_df[biomass_df['Site_ID'].str.startswith(f'{id}-')]
    n_punti = biomass_id_df['Site_ID'].str.split('-').str[-1].nunique()
    biomass_id_tot_df = biomass_id_df[biomass_id_df['Crop_Part']== 'Total']
    date = biomass_id_tot_df['Sample_Dat'].unique()
    numero_date = date.shape[0]
    results_vwc.append({
        'ID': id,
        'CROP': crop,
        'DATES': numero_date,
        'POINTS': n_punti
    })
    print(f' crop: {crop}, id: {id}, n° sample dates : {numero_date}, n° sample points : {n_punti},')

results_vwc_df = pd.DataFrame(results_vwc)
results_VWC_df = results_vwc_df[results_vwc_df['DATES']>0].copy()
results_vwc_df.to_excel('/home/rossi/VWC/SMAPVEX12/count_VWC_points.xlsx')


# -------------- Soil_Moisture_Handheld.xlsx -------------
results_SSM = []
for id in field_id:
    crop = site_id_df[site_id_df['Site_ID'] == f'{id}-1']['Crop_Type'].iloc[0]
    SSM_id_df = SSM_df[SSM_df['Site_ID'].str.startswith(f'{id}-')]
    n_punti = SSM_id_df['Site_ID'].str.split('-').str[-1].nunique()
    date = SSM_id_df['Sample_Dat'].unique()
    numero_date = date.shape[0]
    n_daily_SSM =[]
    for d in date:
        n_daily_SSM.append(SSM_id_df[SSM_id_df['Sample_Dat']==d].shape[0])
    mean_daily_SSM = np.mean(n_daily_SSM)
    std_daily_SSM = np.std(n_daily_SSM)
    results_SSM.append({
        'ID': id,
        'CROP': crop,
        'DATES': numero_date,
        'POINTS': n_punti,
        'N_daily_meas':mean_daily_SSM
    })


results_ssm_df = pd.DataFrame(results_SSM)
results_ssm_df = results_ssm_df[results_ssm_df['DATES']>0].copy()
results_ssm_df.to_excel('/home/rossi/VWC/SMAPVEX12/count_SSM_points.xlsx')



