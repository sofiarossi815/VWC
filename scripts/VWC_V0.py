import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from Halli import alpha2mv_VV_Halli, alpha2mv_HH_Halli, mv2alpha_Halli
from Dobson import alpha2mv_VV_Dobs, alpha2mv_HH_Dobs, mv2alpha_Dobs

bb_HH_C=0.075
bb_VV_C=0.1


bb_HH_L=0.0
bb_VV_L=0.05

df_rough = pd.read_excel('/home/rossi/VWC/AGRISAR/SMOSAR_3/plot_roughness/rough_start.xlsx')

rough_VV_l = df_rough['rough_VV']
rough_HH_l = df_rough['rough_HH']

for i in range(df_rough.shape[0]):
	filepath = df_rough['filenames'].iloc[i]
	rough_VV = rough_VV_l.mean()
	rough_HH = rough_HH_l.mean()
	df_SMOS = pd.read_excel(filepath)
	filename = os.path.split(filepath)[1]
	doy = df_SMOS['doy'].values
	VV = df_SMOS['VV'].values
	VH_VV = df_SMOS['VH_VV'].values
	HH = df_SMOS['HH'].values
	#VV = VV[::-1]
	#HH = HH[::-1]
	
	sa = 0.68
	ca = 0.07
	ssm_VV_p = df_SMOS['mean_VV'].values
	ssm_HH_p = df_SMOS['mean_HH'].values
	#ssm_VV_p = ssm_VV_p[::-1]
	#ssm_HH_p = ssm_HH_p[::-1]
	fileparts = filename.split("_")
	print(fileparts)
	
	crop = fileparts[1]
	field_id = fileparts[3]
	band = fileparts[2]
	ang_comp = fileparts[4]
	ang = ang_comp.replace('.xlsx','')
	theta_rad = np.deg2rad(float(ang))
	print(crop,field_id,band,ang)
	if crop == 'wheat' or crop == 'barley':
		if field_id == '221':
			df_biomass = pd.read_excel(f'/home/rossi/VWC/AGRISAR/crop/biomass/wheat_230_.xlsx')
		else:
			df_biomass = pd.read_excel(f'/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx')
		doy_b = df_biomass['DOY'].values
		print(df_biomass.columns)
		id_gt = np.where(np.isin(doy,doy_b))[0]

		biomass = df_biomass['VWC'].values

		if band == 'C':
			fr = 5.3e9
			#eps_s_re, eps_s_im, alpha_HH, alpha_VV
			alpha_VV_retr = mv2alpha_Halli(ssm_VV_p,fr,sa,ca,theta_rad)[3]

			alpha_HH_retr = mv2alpha_Halli(ssm_HH_p,fr,sa,ca,theta_rad)[2]
			print(rough_VV)
			print(rough_HH)
			print(alpha_VV_retr)
			print(alpha_HH_retr)
			tau_VV =  VV/((alpha_VV_retr**2)*rough_VV)
			tau_HH =  HH/((alpha_HH_retr**2)*rough_HH)
			print(tau_VV)
			print(tau_HH)
			
			#gt_tau_VV = np.exp(-bb_VV_C*biomass*(1/np.cos(theta_rad)))
			#gt_tau_HH = np.exp(-bb_HH_C*biomass*(1/np.cos(theta_rad)))
					
			
			VWC_VV = np.log(1/tau_VV)/(2*bb_VV_C*(1/np.cos(theta_rad)))
			VWC_HH = np.log(1/tau_HH)/(2*bb_HH_C*(1/np.cos(theta_rad)))
			VOD_VV = -np.log(tau_VV)*np.cos(theta_rad)
			VOD_HH = -np.log(tau_HH)*np.cos(theta_rad)
			print(VWC_VV)
			print(VWC_HH)
			fig, ax = plt.subplots(1,2,figsize=[12,5])
			ax[0].plot(doy,VWC_VV,label = 'VWC_VV')
			ax[0].plot(doy,VWC_HH,label = 'VWC_HH')
			ax[0].plot(doy_b,biomass,label = 'VWC [kg/m^2]')
			ax[1].plot(doy,VOD_HH,label = 'VOD_HH')
			ax[1].plot(doy,VOD_VV,label = 'VOD_VV')		
			ax[1].plot(doy_b,biomass,label = 'VWC [kg/m^2]')
			
			ax[0].legend()
			ax[1].legend()
			plt.suptitle(f'{crop} {field_id} {band} {ang} start')
			plt.show()
			fig.savefig(f'/home/rossi/VWC/AGRISAR/SMOSAR_3/plot_VWC/VWC_v0_{crop}_{field_id}_{band}_{ang}_start.png')
		'''elif band == 'L':
			fr = 1.3e9
			#eps_s_re, eps_s_im, alpha_HH, alpha_VV
			alpha_VV_retr = mv2alpha_Dobs(ssm_VV_p,fr,sa,ca,theta_rad)[3]

			alpha_HH_retr = mv2alpha_Dobs(ssm_HH_p,fr,sa,ca,theta_rad)[2]

			tau_VV =  np.sqrt(VV/((alpha_VV_retr**2)*rough_VV))
			VWC_VV = np.log(1/tau_VV)/(bb_VV_L*(1/np.cos(theta_rad)))
			tau_HH =  np.sqrt(HH/((alpha_HH_retr**2)*rough_HH))
			VWC_HH = np.log(1/tau_HH)/(bb_HH_L*(1/np.cos(theta_rad)))
			VOD_VV = -np.log(tau_VV)*np.cos(theta_rad)
			VOD_HH = -np.log(tau_HH)*np.cos(theta_rad)
			
			fig, ax = plt.subplots(1,2,figsize=[12,5])
			ax[0].plot(doy,VWC_VV,label = 'VWC_VV')
			ax[0].plot(doy,VWC_HH,label = 'VWC_HH')
			ax[0].plot(doy_b,biomass,label = 'VWC [kg/m^2]')
			ax[1].plot(doy,VOD_HH,label = 'VOD_HH')
			ax[1].plot(doy,VOD_VV,label = 'VOD_VV')		
			ax[1].plot(doy_b,biomass,label = 'VWC [kg/m^2]')
			ax[0].legend
			ax[1].legend()
			plt.suptitle(f'{crop} {field_id} {band} {ang}')
			plt.show()
		#plt.savefig()'''
		
		
