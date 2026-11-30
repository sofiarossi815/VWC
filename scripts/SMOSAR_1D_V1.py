import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime,date
from alpha_to_mv_VV import alpha2mv_VV
from alpha_to_mv_HH import alpha2mv_HH
from mv_to_alpha import mv2alpha_Halli

import statistics

# Parameters
N = 11
crop = ['wheat','barley']
# Sand and Clay
sa = 0.68
ca = 0.07
fr = 5.4e9
alpha_min = pd.read_excel('/home/rossi/VWC/AGRISAR/alpha_min.xlsx')
alpha_min = alpha_min[alpha_min['crop'].isin(crop)]


for i in range(alpha_min.shape[0]):
	df_out = pd.DataFrame(columns=['doy','alpha_VV_calc', 'SSM_VV', 'p_SSM_VV','std_SMM_VV','alpha_HH_calc', 'SSM_HH', 'p_SSM_HH','std_SMM_HH'])
	res_alpha = []
	df_remsens = pd.read_excel(alpha_min['remsens_file'].iloc[i])
	filename = os.path.basename(alpha_min['remsens_file'].iloc[i])
	print(filename)
	alpha_min_VV = alpha_min['alpha_min_VV'].iloc[i]
	alpha_min_HH = alpha_min['alpha_min_HH'].iloc[i]
	# Convert from Beta [dB] to sigma
	VV_dB = df_remsens['VV_dB'].values
	HH_dB = df_remsens['HH_dB'].values
	theta_rad = np.deg2rad(float(alpha_min['theta'].iloc[i]))
	print(alpha_min['theta'].iloc[i])
	cs = np.cos(theta_rad)
	sn = np.sin(theta_rad)
	VV = 10**((VV_dB+60)/20)*np.sin(theta_rad)
	HH = 10**((HH_dB+60)/20)*np.sin(theta_rad)
	
	# Iterazione sulle triplette 
	for j in range(0,len(VV)+1-N):
		doy = df_remsens['DOY'].iloc[j:j+N].values
		print(doy)
		#VV pol
		N_VV = VV[j:j+N]		
		#S_iN_VV = np.array([np.sqrt(N_VV[0]/N_VV[2]), np.sqrt(N_VV[1]/N_VV[2]), np.sqrt(N_VV[2]/N_VV[2])]) 	
		S_iN_VV = np.sqrt(N_VV/N_VV[N-1])
		lamb_VV = alpha_min_VV/np.min(S_iN_VV)		
		alpha_N_VV = lamb_VV*S_iN_VV
		print(alpha_N_VV)
		# HH pol
		N_HH = HH[j:j+N]		
		#S_iN_HH = np.array([np.sqrt(N_HH[0]/N_HH[2]), np.sqrt(N_HH[1]/N_HH[2]), np.sqrt(N_HH[2]/N_HH[2])]) 	
		S_iN_HH = np.sqrt(N_HH/N_HH[N-1])
		lamb_HH = alpha_min_HH/np.min(S_iN_HH)		
		alpha_N_HH = lamb_HH*S_iN_HH
		doy_alpha = np.array([doy,alpha_N_VV,alpha_N_HH])
		res_alpha.append(doy_alpha)
		
	res_alpha = np.array(res_alpha)

	# Find alpha values obtained in the same doy
	for doy in df_remsens['DOY'].values:		
		matching_columns = []		
		for s in range(res_alpha.shape[0]):
			for r in range(res_alpha.shape[2]):
				if res_alpha[s, 0, r] == doy:
				    matching_columns.append(res_alpha[s, :, r])

		alpha_doy = np.array(matching_columns)
		
		mv_VV = alpha2mv_VV(alpha_doy[:,1],theta_rad,cs,sn,fr,sa*100,ca*100)
		mv_HH = alpha2mv_HH(alpha_doy[:,2],theta_rad,cs,sn,fr,sa*100,ca*100)
		mean_mv_VV_doy = np.mean(mv_VV)
		mean_mv_HH_doy = np.mean(mv_HH)
		if len(mv_VV) > 1:
			std_mv_VV_doy = statistics.stdev(mv_VV)
			std_mv_HH_doy = statistics.stdev(mv_HH)
		else:
			std_mv_VV_doy = 0
			std_mv_HH_doy = 0
		eps_real, eps_im, alpha_HH_ig, alpha_VV = mv2alpha_Halli(mv_VV,fr,sa,ca,theta_rad)
		eps_real, eps_im, alpha_HH, alpha_VV_ig = mv2alpha_Halli(mv_HH,fr,sa,ca,theta_rad)
		'''print('VV')
		print(alpha_doy[:,1])
		print(alpha_VV)
		print('HH')
		print(alpha_doy[:,2])
		print(alpha_HH)		'''
		
		df_out_res_path = f"/home/rossi/VWC/AGRISAR/SMOSAR_{str(N)}/results_{filename}"
		df_out = df_out._append({'doy':doy,'alpha_VV_calc':alpha_doy[:,1],'SSM_VV': mv_VV, 'p_SSM_VV':mean_mv_VV_doy,'std_SMM_VV':std_mv_VV_doy,'alpha_HH_calc':alpha_doy[:,2],'SSM_HH': mv_HH, 'p_SSM_HH':mean_mv_HH_doy,'std_SMM_HH':std_mv_HH_doy}, ignore_index=True)
	
	df_out['sigma_VV'] = VV
	df_out['sigma_HH'] = HH
	df_out.to_excel(df_out_res_path)
	

