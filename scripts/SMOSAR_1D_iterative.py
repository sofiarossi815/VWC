import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from Halli import alpha2mv_HH_Halli , alpha2mv_VV_Halli, mv2alpha_Halli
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
	
# USE: 	mv_pp_retr = mv_recursive(pp,alpha_pp2,L,PP,theta_rad,cs,sn,fr,sa,ca)
# Sentinel-1 Sensitivity to Soil Moisture at High Incidence Angle and the Impact on Retrieval Over Seasonal Crops D.Palmisano et al 2021
def mv_recursive_C(pp,alpha_pp2,L,PP,theta_rad,cs,sn,fr,sa,ca):
	alpha_pp2_retr = np.zeros(alpha_pp2.shape)
	for i in range(len(VV)-1):
		if i%L==0:			
			alpha_ref = alpha_pp2[i]
			alpha_pp2_retr[i] = alpha_ref
		alpha_pp2_retr[i+1] = alpha_pp2_retr[i]*(pp[i+1]/pp[i])
	if PP == 'VV':
		mv_pp_retr = alpha2mv_VV_Halli(np.sqrt(alpha_pp2_retr),theta_rad,cs,sn,fr,sa,ca)
	elif PP == 'HH':
		mv_pp_retr = alpha2mv_HH_Halli(np.sqrt(alpha_pp2_retr),theta_rad,cs,sn,fr,sa,ca)
	return mv_pp_retr
	
def mv_recursive_L(pp,alpha_pp2,L,PP,theta_rad,cs,sn,fr,sa,ca):
	alpha_pp2_retr = np.zeros(alpha_pp2.shape)
	for i in range(len(VV)-1):
		print(i)
		if i%L==0:			
			alpha_ref = alpha_pp2[i]
			alpha_pp2_retr[i] = alpha_ref
		alpha_pp2_retr[i+1] = alpha_pp2_retr[i]*(pp[i+1]/pp[i])
	print(alpha_pp2_retr)
	if PP == 'VV':
		mv_pp_retr = alpha2mv_VV_Dobs(np.sqrt(alpha_pp2_retr),theta_rad,cs,sn,fr,sa,ca)
	elif PP == 'HH':
		mv_pp_retr = alpha2mv_HH_Dobs(np.sqrt(alpha_pp2_retr),theta_rad,cs,sn,fr,sa,ca)
	print(mv_pp_retr)
	return mv_pp_retr	
	
# Parameters
L = 4
crops = ['wheat','barley','rape']
# Sand and Clay
sa = 0.68
ca = 0.07



for crop in crops:
	dir_remsens = f'/home/rossi/VWC/AGRISAR/remsens/{crop}/'
	list_remsens = os.listdir(dir_remsens)
	for filename in list_remsens:
		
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
		doy = df_remsens['DOY']
		df_ground = pd.read_excel(f'/home/rossi/VWC/AGRISAR/ground/{crop}_{field_id}_.xlsx')
		df_out = pd.DataFrame()
		rmse_VV_list = []
		rmse_HH_list = []

		VV_dB = df_remsens['VV_dB'].values
		HH_dB = df_remsens['HH_dB'].values
		theta_rad = np.deg2rad(float(ang))


		mv = df_ground['0_5_cm'].values/100 
		cs = np.cos(theta_rad)
		sn = np.sin(theta_rad)
		VV = 10**((VV_dB+60)/20)*np.sin(theta_rad)
		HH = 10**((HH_dB+60)/20)*np.sin(theta_rad)
		
		if band == 'C':
			fr = 5.3e9		
			for L in range(3,11):
				eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Halli(mv,fr,sa,ca,theta_rad)

				alpha_VV2 = alpha_VV**2
				alpha_HH2 = alpha_HH**2

				#SSM retrieval

				mv_VV_retr = mv_recursive_C(VV,alpha_VV2,L,'VV',theta_rad,cs,sn,fr,sa,ca)
				mv_HH_retr = mv_recursive_C(HH,alpha_HH2,L,'HH',theta_rad,cs,sn,fr,sa,ca)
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
				ax[1].plot(mv[not_nan_id_HH], SSM_pred_HH[not_nan_id_HH], color='red', label='Regression')
				ax[1].text(0.1, 0.4, f"RMSE = {rmse_HH:.2f} \n R = {correlation_HH:.2f} \n y = x*{coefficients_HH[0]:.2f}+{coefficients_HH[1]:.2f}", fontsize=10)
				ax[1].set_xlabel('measured mv')
				ax[1].set_ylabel('retrieved mv')
				ax[1].set_xlim([0, 0.5])
				ax[1].set_ylim([0, 0.5])
				ax[1].set_title('HH')
				plt.suptitle(f"{crop} {band} {field_id} {ang} \n L={str(L)}")
				fig.savefig(f"/home/rossi/VWC/AGRISAR/SMOSAR_recursive/plots/VV_HH_{str(L)}_{crop}_{band}_{field_id}_{ang}.png")
				plt.close()
				df_out[f'mv_VV_{str(L)}_{band}'] = mv_VV_retr
				df_out[f'mv_HH_{str(L)}_{band}'] = mv_HH_retr
				
			df_out['doy'] = doy	
			df_out[f'mv_measured'] = mv
			df_out.to_excel(f'/home/rossi/VWC/AGRISAR/SMOSAR_recursive/SMOSAR_{crop}_{band}_{field_id}_{ang}.xlsx')
			plt.figure()
			
			plt.plot(np.arange(3,11),rmse_VV_list,label= 'VV')
			plt.plot(np.arange(3,11),rmse_HH_list,label= 'HH')
			plt.ylim([0.01,0.3])
			plt.xlabel('L')
			plt.xlabel('RMSE')
			plt.legend()
			plt.title(f"{crop} {band} {field_id} {ang} ")
			plt.savefig(f"/home/rossi/VWC/AGRISAR/SMOSAR_recursive/plots/RMSE_{crop}_{band}_{field_id}_{ang}.png")
			
			plt.close()
		if band == 'L':
			print(filename)
			print(mv)
			print(crop,field_id,band,ang )
			fr = 1.3e9
			for L in range(4,5):
				eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Dobs(mv,fr,sa,ca,theta_rad)

				alpha_VV2 = alpha_VV**2
				alpha_HH2 = alpha_HH**2
				mv_VV_retr = mv_recursive_L(VV,alpha_VV2,L,'VV',theta_rad,cs,sn,fr,sa,ca)
				mv_HH_retr = mv_recursive_L(HH,alpha_HH2,L,'HH',theta_rad,cs,sn,fr,sa,ca)
				print(mv_VV_retr)
				print(mv_HH_retr)
				#SSM retrieval
				not_nan_id_VV = np.where(~np.isnan(mv_VV_retr))[0]
				print(not_nan_id_VV)
				not_nan_id_HH = np.where(~np.isnan(mv_HH_retr))[0]
				print(not_nan_id_HH)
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
				plt.suptitle(f"{crop} {band} {field_id} {ang} \n L={str(L)}")
				fig.savefig(f"/home/rossi/VWC/AGRISAR/SMOSAR_recursive/plots/VV_HH_{str(L)}_{crop}_{band}_{field_id}_{ang}.png")
				#plt.show()
				plt.close()
				df_out[f'mv_VV_{str(L)}_{band}'] = mv_VV_retr
				df_out[f'mv_HH_{str(L)}_{band}'] = mv_HH_retr
				
			df_out['doy'] = doy	
			df_out[f'mv_measured'] = mv
			df_out['VV'] = VV
			df_out['HH'] = HH
			df_out.to_excel(f'/home/rossi/VWC/AGRISAR/SMOSAR_recursive/SMOSAR_{crop}_{band}_{field_id}_{ang}.xlsx')
			'''plt.figure()
			
			plt.plot(np.arange(3,11),rmse_VV_list,label= 'VV')
			plt.plot(np.arange(3,11),rmse_HH_list,label= 'HH')
			plt.ylim([0.01,0.3])
			plt.xlabel('L')
			plt.xlabel('RMSE')
			plt.legend()
			plt.title(f"{crop} {band} {field_id} {ang} ")'''
			plt.savefig(f"/home/rossi/VWC/AGRISAR/SMOSAR_recursive/plots/RMSE_{crop}_{band}_{field_id}_{ang}.png")
			#plt.show()
			plt.close()

