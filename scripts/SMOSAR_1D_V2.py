import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime,date
from Halli import alpha2mv_VV_Halli, alpha2mv_HH_Halli, mv2alpha_Halli
from Dobson import alpha2mv_VV_Dobs, alpha2mv_HH_Dobs, mv2alpha_Dobs
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import statistics

# USE: SSM_pred, rmse, correlation, coefficients = regr_SSM(SSM_pp,mv)
def regr_SSM(SSM_pp,mv):	
	coefficients = np.polyfit(mv, SSM_pp, 1)
	slope, intercept = coefficients

	# Predict y values using the regression line
	SSM_pred = slope * mv + intercept

	# Calculate RMSE
	rmse = np.sqrt(mean_squared_error(SSM_pp, mv))

	# Calculate correlation coefficient
	correlation, _ = pearsonr(mv, SSM_pp)
	return SSM_pred, rmse, correlation, coefficients
	
# USE: 	df_doy_mv = mv_SMOSAR(pp,alpha_pp,N,PP,theta_rad,cs,sn,fr,sa,ca,doy)
# Sentinel-1 soil moisture at 1 km resolution: a validation study, A. Balenzano et al, 2021

def mv_SMOSAR_C(pp,alpha_pp,N,PP,theta_rad,cs,sn,fr,sa,ca,doy):
	df_doy_mv = pd.DataFrame()
	
	doy_alpha = []
	for i in range(len(VV)-N+1):
		alpha_min = np.min(alpha_pp[i:i+N])
		#print(alpha_pp[i:i+N])
		#print(alpha_min)
		doy_N = doy[i:i+N]
		#print(doy_N)
		pp_N = pp[i:i+N]
		SiN = np.sqrt(pp_N/pp_N[-1])
		SiN_int = SiN/np.min(SiN)
		#print(SiN_int)
		alpha_retr_N = alpha_min*SiN_int 	
		#print(alpha_retr_N)	

		if PP == 'VV':
			mv_pp_retr = alpha2mv_VV_Halli(alpha_retr_N,theta_rad,cs,sn,fr,sa,ca)	
				
		elif PP == 'HH':
			mv_pp_retr = alpha2mv_HH_Halli(alpha_retr_N,theta_rad,cs,sn,fr,sa,ca)
		doy_alpha_N = np.array([np.array(doy_N,dtype=int),np.array(mv_pp_retr)])
		doy_alpha.append(doy_alpha_N)	

	doy_alpha = np.array(doy_alpha)
	
	for d in doy:	
			
		matching_columns = []		
		for s in range(doy_alpha.shape[0]):
			for r in range(doy_alpha.shape[2]):
				if doy_alpha[s, 0, r] == d:
					matching_columns.append(doy_alpha[s, :, r])
		matching_columns = np.array(matching_columns)
		mean_mv = np.mean(matching_columns[:,1])
		

		
		mv_values = matching_columns[:, 1]
		print(mv_values)
		mv_values_filtered = mv_values[~np.isnan(mv_values)]
		print(mv_values_filtered)
		if mv_values_filtered.size >= 2 :
			std_mv = statistics.stdev(mv_values_filtered.tolist())
		else:
			std_mv = 0.0

		df_doy_mv = df_doy_mv._append({'doy':d, f'mv_{PP}':matching_columns[:,1],f'mean_{PP}':mean_mv,f'std_{PP}': std_mv},ignore_index=True)
	
	return df_doy_mv
	
def mv_SMOSAR_L(pp,alpha_pp,N,PP,theta_rad,cs,sn,fr,sa,ca,doy):
	print(PP)
	df_doy_mv = pd.DataFrame()
	
	doy_alpha = []
	for i in range(len(VV)-N+1):
		print(i)
		alpha_min = np.min(alpha_pp[i:i+N])
		print('alpha_pp',alpha_pp[i:i+N])
		print('alpha_min',alpha_min)
		doy_N = doy[i:i+N]
		print('doy_N',doy_N)
		pp_N = pp[i:i+N]
		SiN = np.sqrt(pp_N/pp_N[-1])
		SiN_int = SiN*np.max(alpha_min/SiN)
		print('SiN_int',SiN_int)
		alpha_retr_N = SiN_int 	#*SiN_int
		print('alpha_retr',alpha_retr_N)

		if PP == 'VV':
			mv_pp_retr = alpha2mv_VV_Dobs(alpha_retr_N,theta_rad,cs,sn,fr,sa,ca)	
				
		elif PP == 'HH':
			mv_pp_retr = alpha2mv_HH_Dobs(alpha_retr_N,theta_rad,cs,sn,fr,sa,ca)
		print('mv', mv_pp_retr)
		doy_alpha_N = np.array([np.array(doy_N,dtype=int),np.array(mv_pp_retr)])
		doy_alpha.append(doy_alpha_N)	

	doy_alpha = np.array(doy_alpha)
	
	for d in doy:	
			
		matching_columns = []		
		for s in range(doy_alpha.shape[0]):
			for r in range(doy_alpha.shape[2]):
				if doy_alpha[s, 0, r] == d:
					matching_columns.append(doy_alpha[s, :, r])
		matching_columns = np.array(matching_columns)
		mean_mv = np.mean(matching_columns[:,1])

		mv_values = matching_columns[:, 1]
		print(mv_values)
		mv_values_filtered = mv_values[~np.isnan(mv_values)]
		print(mv_values_filtered)
		if mv_values_filtered.size >= 2 :
			std_mv = statistics.stdev(mv_values_filtered.tolist())
		else:
			std_mv = 0.0
		df_doy_mv = df_doy_mv._append({'doy':d, f'mv_{PP}':matching_columns[:,1],f'mean_{PP}':mean_mv,f'std_{PP}': std_mv},ignore_index=True)
	
	return df_doy_mv
	
	
# Parameters
N = 4
crops = ['wheat','barley','rape','maize','beet']
# Sand and Clay
sa = 0.68
ca = 0.07



for crop in crops:
	dir_remsens = f'/home/rossi/VWC/AGRISAR/remsens/{crop}/'
	list_remsens = os.listdir(dir_remsens)
	print(list_remsens)
	for filename in list_remsens[:]:
		print(filename)
		df_out = pd.DataFrame()
		
		filepath = os.path.join(dir_remsens,filename)
		fileparts = filename.split("_")
		crop = fileparts[0]
		field_id = fileparts[2]
		band = fileparts[1]
		ang = fileparts[3]
		if field_id == '221':
			field_id = '230'
		elif field_id == '110':
			field_id = '101'			
		df_remsens = pd.read_excel(filepath)
		df_ground = pd.read_excel(f'/home/rossi/VWC/AGRISAR/ground/{crop}_{field_id}_.xlsx')
		doy = df_remsens['DOY'].values
		rmse_VV_list = []
		rmse_HH_list = []
		
		VV_dB = df_remsens['VV_dB'].values
		HH_dB = df_remsens['HH_dB'].values
		VH_dB = df_remsens['VH_dB'].values
		theta_rad = np.deg2rad(float(ang))


		mv = df_ground['0_5_cm'].values/100 
		
		cs = np.cos(theta_rad)
		sn = np.sin(theta_rad)
		VV = 10**((VV_dB+60)/20)*np.sin(theta_rad)
		HH = 10**((HH_dB+60)/20)*np.sin(theta_rad)
		VH = 10**((VH_dB+60)/20)*np.sin(theta_rad)
		VH_VV = VV/HH
		if band == 'C':
			fr = 5.3e9

			eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Halli(mv,fr,sa,ca,theta_rad)
			

			#SSM retrieval C band
			df_doy_mv_VV = mv_SMOSAR_C(VV,alpha_VV,N,'VV',theta_rad,cs,sn,fr,sa,ca,doy)
			df_doy_mv_HH = mv_SMOSAR_C(HH,alpha_HH,N,'HH',theta_rad,cs,sn,fr,sa,ca,doy)
		if band == 'L' :
			print(filename)
			print(ang)
			fr = 1.3e9
			print(mv)
			eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Dobs(mv,fr,sa,ca,theta_rad)
			print(alpha_VV)

			#SSM retrieval L band
			df_doy_mv_VV = mv_SMOSAR_L(VV,alpha_VV,N,'VV',theta_rad,cs,sn,fr,sa,ca,doy)
			df_doy_mv_HH = mv_SMOSAR_L(HH,alpha_HH,N,'HH',theta_rad,cs,sn,fr,sa,ca,doy)			
		print(df_doy_mv_VV)
		print(df_doy_mv_HH)
		
		#df_doy_mv_HH = df_doy_mv_HH.drop('doy', axis=1)
		df_out = pd.concat([df_doy_mv_VV, df_doy_mv_HH], axis=1)
		mv_VV_retr = df_doy_mv_VV['mean_VV'].values
		mv_HH_retr = df_doy_mv_HH['mean_HH'].values



		# linear regression
		not_nan_id_VV = np.where(~np.isnan(mv_VV_retr))[0]
		not_nan_id_HH = np.where(~np.isnan(mv_HH_retr))[0]
		SSM_pred_VV, rmse_VV, correlation_VV, coefficients_VV = regr_SSM(mv_VV_retr[not_nan_id_VV],mv[not_nan_id_VV])
		SSM_pred_HH, rmse_HH, correlation_HH, coefficients_HH = regr_SSM(mv_HH_retr[not_nan_id_HH],mv[not_nan_id_HH])
		rmse_VV_list.append(rmse_VV)
		rmse_HH_list.append(rmse_HH)
			
		
		fig , ax = plt.subplots(1,2,figsize= [12,5])

		ax[0].scatter(mv[not_nan_id_VV],mv_VV_retr[not_nan_id_VV])
		ax[0].plot(mv[not_nan_id_VV], SSM_pred_VV, color='red', label='Regression')
		ax[0].text(0.1, 0.4, f"RMSE = {rmse_VV:.2f} \n R = {correlation_VV:.2f} \n y = x*{coefficients_VV[0]:.2f}+{coefficients_VV[1]:.2f}", fontsize=10)
		ax[0].set_xlabel('measured mv')
		ax[0].set_ylabel('retrieved mv')
		ax[0].set_xlim([0, 0.5])
		ax[0].set_ylim([0, 0.5])
		ax[0].set_title('VV')

		ax[1].scatter(mv[not_nan_id_HH], mv_HH_retr[not_nan_id_HH])
		ax[1].plot(mv[not_nan_id_HH], SSM_pred_HH, color='red', label='Regression')
		ax[1].text(0.1, 0.4, f"RMSE = {rmse_HH:.2f} \n R = {correlation_HH:.2f} \n y = x*{coefficients_HH[0]:.2f}+{coefficients_HH[1]:.2f}", fontsize=10)
		ax[1].set_xlabel('measured mv')
		ax[1].set_ylabel('retrieved mv')
		ax[1].set_xlim([0, 0.5])
		ax[1].set_ylim([0, 0.5])
		ax[1].set_title('HH')
		plt.suptitle(f"{crop} {band} {field_id} {ang} \n N={str(N)}")
		plt.show()
		fig.savefig(f"/home/rossi/VWC/AGRISAR/SMOSAR_4/plots/VV_HH_{str(N)}_{crop}_{band}_{field_id}_{ang}.png")
		plt.close()
		
		df_out[f'VV'] = VV
		df_out[f'HH'] = HH
		df_out[f'VH_VV'] = VH_VV
		df_out[f'mv_measured'] = mv
		df_out.to_excel(f'/home/rossi/VWC/AGRISAR/SMOSAR_4/SMOSAR_{crop}_{band}_{field_id}_{ang}.xlsx')



