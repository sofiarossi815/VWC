import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from Halli import alpha2mv_VV_Halli, alpha2mv_HH_Halli, mv2alpha_Halli
from Dobson import alpha2mv_VV_Dobs, alpha2mv_HH_Dobs, mv2alpha_Dobs
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr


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
	
	
bb_HH_C=0.075
bb_VV_C=0.1


bb_HH_L=0.0
bb_VV_L=0.05

df_rough = pd.read_excel('/home/rossi/VWC/AGRISAR/SMOSAR_3/plot_roughness/rough.xlsx')

rough_VV_l = df_rough['rough_VV']
rough_HH_l = df_rough['rough_HH']
sa = 0.68
ca = 0.07
for i in range(df_rough.shape[0]):
	filepath = df_rough['filenames'].iloc[i]
	rough_VV_bare = rough_VV_l.iloc[i]
	rough_HH_bare = rough_HH_l.iloc[i]
	df_SMOS = pd.read_excel(filepath)
	filename = os.path.split(filepath)[1]
	doy = df_SMOS['doy'].values
	VV = df_SMOS['VV'].values
	VH_VV = df_SMOS['VH_VV'].values
	HH = df_SMOS['HH'].values
	#VV = VV[::-1]
	#HH = HH[::-1]

	ssm_VV_p = df_SMOS['mean_VV'].values
	ssm_HH_p = df_SMOS['mean_HH'].values
	mv_meas = df_SMOS['mv_measured'].values

	fileparts = filename.split("_")
	print(fileparts)
	crop = fileparts[1]
	field_id = fileparts[3]
	band = fileparts[2]
	ang_comp = fileparts[4]
	ang = ang_comp.replace('.xlsx','')
	theta_rad = np.deg2rad(float(ang))
	print(crop,field_id,band,ang)
	# read biomass file
	if field_id == '221':
		df_biomass = pd.read_excel(f'/home/rossi/VWC/AGRISAR/crop/biomass/wheat_230_.xlsx')
	else:
		df_biomass = pd.read_excel(f'/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx')
			
	doy_b = df_biomass['DOY'].values
	id_gt = np.where(np.isin(doy,doy_b))[0]
	biomass = df_biomass['FB TOT (kg/m^2)'].values

	biomass = biomass[id_gt]
	VV = VV[id_gt]
	HH = HH[id_gt]
	if band == 'C':
		fr = 5.3e9
		# retrieve alpha from SMOSAR mv
		alpha_VV_retr = mv2alpha_Halli(ssm_VV_p,fr,sa,ca,theta_rad)[3]
		alpha_VV_retr = alpha_VV_retr[id_gt]
		alpha_HH_retr = mv2alpha_Halli(ssm_HH_p,fr,sa,ca,theta_rad)[2]
		alpha_HH_retr = alpha_HH_retr[id_gt]
		# retrieve alpha from measures of mv
		alpha_VV_gt = mv2alpha_Halli(mv_meas,fr,sa,ca,theta_rad)[3]
		alpha_VV_gt = alpha_VV_gt[id_gt]
		alpha_HH_gt = mv2alpha_Halli(mv_meas,fr,sa,ca,theta_rad)[2]
		alpha_HH_gt = alpha_HH_gt[id_gt]
		# evaluate tau using biomass
		gt_tau_VV = np.exp(-bb_VV_C*biomass*(1/np.cos(theta_rad)))
		gt_tau_HH = np.exp(-bb_HH_C*biomass*(1/np.cos(theta_rad)))	
		# VWC based on measures
		gt_VWC_VV = np.log(1/gt_tau_VV)/(bb_VV_C*(1/np.cos(theta_rad)))
		gt_VWC_HH = np.log(1/gt_tau_HH)/(bb_HH_C*(1/np.cos(theta_rad)))
		# F() derived from measures
		gt_F_VV = VV/(alpha_VV_gt**2) #* gt_tau_VV)
		gt_F_HH = HH/(alpha_HH_gt**2) #* gt_tau_HH)
		# F() from formula
		rough_VV = VV/(alpha_VV_retr**2)
		rough_HH = HH/(alpha_HH_retr**2)

		
		#plot of gt_F vs rough
		y = [0,max(gt_F_HH)]
		fig, ax = plt.subplots(2,2,figsize = [12,12])
		ax[0,0].plot(doy[id_gt], rough_VV,label='from formula')
		ax[0,0].plot(doy[id_gt], gt_F_VV,label='from measures')
		ax[0,0].set_xlabel('DOY')
		ax[0,0].set_ylabel('F()')
		ax[0,0].legend()
		ax[0,0].set_title('VV')
		ax[0,1].scatter(gt_F_VV, rough_VV)
		ax[0,1].plot(y, y)
		ax[0,1].set_xlabel('from measures')
		ax[0,1].set_ylabel('from formula')
		ax[0,1].set_title('VV')
		ax[1,0].plot(doy[id_gt], rough_HH,label='from formula')
		ax[1,0].plot(doy[id_gt], gt_F_HH,label='from measures')
		ax[1,0].set_xlabel('DOY')
		ax[1,0].set_ylabel('F()')
		ax[1,0].legend()
		ax[1,0].set_title('HH')
		ax[1,1].scatter(gt_F_VV, rough_HH)
		ax[1,1].plot(y, y)
		ax[1,1].set_xlabel('from measures')
		ax[1,1].set_ylabel('from formula')
		ax[1,1].set_title('HH')
		plt.suptitle(f'{crop} {field_id} {band} {ang}')
		plt.show()
		plt.figure()

		alpha_ratio = alpha_VV_retr**2/alpha_VV_gt**2
		#print(alpha_ratio)
		
		tolerance = 0.05

		# Trova gli elementi quasi uguali a 1
		ratio_close_to_one = alpha_ratio[np.abs(alpha_ratio - 1) < tolerance]
		id_one = np.where(np.isin(alpha_ratio,ratio_close_to_one))[0]
		tau2_VV_smos = ((gt_tau_VV[id_one])**2 * gt_F_VV[id_one])/rough_VV[id_one]
		plt.plot(doy[id_one],tau2_VV_smos/rough_VV_bare,marker='^')
		print(tau2_VV_smos/rough_VV_bare)
		plt.plot(doy[id_one],rough_VV[id_one],marker='^',alpha = 0.5)
		plt.show()
		
	elif band == 'L':
		fr = 1.3e9
		#eps_s_re, eps_s_im, alpha_HH, alpha_VV
		alpha_VV_retr = mv2alpha_Dobs(ssm_VV_p,fr,sa,ca,theta_rad)[3]
		alpha_VV_retr = alpha_VV_retr[id_gt]
		alpha_HH_retr = mv2alpha_Dobs(ssm_HH_p,fr,sa,ca,theta_rad)[2]
		alpha_HH_retr = alpha_HH_retr[id_gt]
		# retrieve alpha from measures of mv
		alpha_VV_gt = mv2alpha_Dobs(mv_meas,fr,sa,ca,theta_rad)[3]
		alpha_VV_gt = alpha_VV_gt[id_gt]
		alpha_HH_gt = mv2alpha_Dobs(mv_meas,fr,sa,ca,theta_rad)[2]
		alpha_HH_gt = alpha_HH_gt[id_gt]
		# evaluate tau using biomass
		gt_tau_VV = np.exp(-bb_VV_C*biomass*(1/np.cos(theta_rad)))
		gt_tau_HH = np.exp(-bb_HH_C*biomass*(1/np.cos(theta_rad)))	
		# VWC based on measures
		gt_VWC_VV = np.log(1/gt_tau_VV)/(bb_VV_C*(1/np.cos(theta_rad)))
		gt_VWC_HH = np.log(1/gt_tau_HH)/(bb_HH_C*(1/np.cos(theta_rad)))
		# F() derived from measures
		gt_F_VV = VV/(alpha_VV_gt**2) #* gt_tau_VV)
		gt_F_HH = HH/(alpha_HH_gt**2) #* gt_tau_HH)
		# F() from formula
		rough_VV = VV/(alpha_VV_retr**2)
		rough_HH = HH/(alpha_HH_retr**2)

		# Scatter plot of gt_VWC vs biomass
		'''x = [0,8]
		plt.figure()
		plt.plot(x,x)
		plt.scatter(gt_VWC_VV,biomass)
		plt.scatter(gt_VWC_HH,biomass)	
		plt.title(f'{crop} {field_id} {band} {ang}')	
		plt.show()'''
		
		#plot of gt_F vs rough
		y = [0,max(gt_F_HH)]
		fig, ax = plt.subplots(2,2,figsize = [12,12])
		ax[0,0].plot(doy[id_gt], rough_VV,label='from formula')
		ax[0,0].plot(doy[id_gt], gt_F_VV,label='from measures')
		ax[0,0].set_xlabel('DOY')
		ax[0,0].set_ylabel('F()')
		ax[0,0].legend()
		ax[0,0].set_title('VV')
		ax[0,1].scatter(gt_F_VV, rough_VV)
		ax[0,1].plot(y, y)
		ax[0,1].set_xlabel('from measures')
		ax[0,1].set_ylabel('from formula')
		ax[0,1].set_title('VV')
		ax[1,0].plot(doy[id_gt], rough_HH,label='from formula')
		ax[1,0].plot(doy[id_gt], gt_F_HH,label='from measures')
		ax[1,0].set_xlabel('DOY')
		ax[1,0].set_ylabel('F()')
		ax[1,0].legend()
		ax[1,0].set_title('HH')
		ax[1,1].scatter(gt_F_VV, rough_HH)
		ax[1,1].plot(y, y)
		ax[1,1].set_xlabel('from measures')
		ax[1,1].set_ylabel('from formula')
		ax[1,1].set_title('HH')
		plt.suptitle(f'{crop} {field_id} {band} {ang}')
		plt.show()
		
