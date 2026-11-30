import pandas as pd
from dbfread import DBF
import os
import numpy as np


# -------------- READ DATAFRAMES---------------
biomass_df = pd.read_csv('/home/rossi/VWC/SMAPVEX16/CropBiomass_Vers2.csv', sep=',')
SSM_df     = pd.read_csv('/home/rossi/VWC/SMAPVEX16/SoilMoistureHandheld_Vers2.csv', sep=',')

print(SSM_df.columns)
print(biomass_df.columns)
field_df = SSM_df[SSM_df['SITE_ID'].str.endswith('-1')]
field_id = np.unique(field_df['SITE_ID'].str.split('-').str[0].values)

results_vwc = []

# -------------- Crop_Biomass.xlsx -------------
for id in field_id:


    biomass_id_df = biomass_df[biomass_df['SITE_ID'].str.startswith(f'{id}-')]
    if biomass_id_df.shape[0] > 0:
        crop = biomass_id_df['CROP'].iloc[0]
    n_punti = biomass_id_df['SITE_ID'].str.split('-').str[-1].nunique()
    biomass_id_tot_df = biomass_id_df#[biomass_id_df['Crop_Part']== 'Total']
    date = biomass_id_tot_df['DATE'].unique()
    numero_date = date.shape[0]
    results_vwc.append({
        'ID': id,
        'CROP': crop,
        'DATES': numero_date,
        'POINTS': n_punti
    })
    #print(f' crop: {crop}, id: {id}, n° sample dates : {numero_date}, n° sample points : {n_punti},')

results_vwc_df = pd.DataFrame(results_vwc)
results_VWC_df = results_vwc_df[results_vwc_df['DATES']>0].copy()
results_vwc_df.to_excel('/home/rossi/VWC/SMAPVEX16/count_VWC_points.xlsx')
crop_count= results_vwc_df['CROP'].value_counts()
print(crop_count)



# -------------- Soil_Moisture_Handheld.xlsx -------------
results_SSM = []
for id in field_id:
    biomass_id_df = biomass_df[biomass_df['SITE_ID'].str.startswith(f'{id}-')]
    if biomass_id_df.shape[0] > 0:
        crop = biomass_id_df['CROP'].iloc[0]
    SSM_id_df = SSM_df[SSM_df['SITE_ID'].str.startswith(f'{id}-')]
    n_punti = SSM_id_df['SITE_ID'].str.split('-').str[-1].nunique()
    date = pd.to_datetime(SSM_id_df['TIMESTAMP']).dt.date.unique()
    numero_date = date.shape[0]
    n_daily_SSM =[]
    for d in date:
        n_daily_SSM.append(SSM_id_df[SSM_id_df['TIMESTAMP'].dt.date==d].shape[0])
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
results_ssm_df.to_excel('/home/rossi/VWC/SMAPVEX16/count_SSM_points.xlsx')
