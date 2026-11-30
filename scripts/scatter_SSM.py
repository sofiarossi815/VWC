import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr


def regr_SSM(SSM_pp,mv):
	
	coefficients = np.polyfit(mv, SSM_pp, 1)
	slope, intercept = coefficients

	# Predict y values using the regression line
	SSM_pred = slope * mv + intercept

	# Calculate RMSE
	rmse = np.sqrt(mean_squared_error(SSM_pp, SSM_pred))

	# Calculate correlation coefficient
	correlation, _ = pearsonr(mv, SSM_pp)
	return SSM_pred, rmse, correlation, coefficients

N = 3
dir_SMOSAR = f"/home/rossi/VWC/AGRISAR/SMOSAR_{str(N)}/"
list_SMOSAR = os.listdir(dir_SMOSAR)

for filename in list_SMOSAR:
	filepath = os.path.join(dir_SMOSAR,filename)
	print(filename)
	fileparts = filename.split("_")
	print(fileparts)
	crop = fileparts[1]
	field_id = fileparts[3]
	if field_id == '221':
		field_id = '230'
	elif field_id == '110':
		field_id = '101'		
	mv_filepath = f"/home/rossi/VWC/AGRISAR/ground/{crop}_{field_id}_.xlsx"
	df_SMOSAR = pd.read_excel(filepath)
	df_ground = pd.read_excel(mv_filepath)
	SSM_VV = df_SMOSAR['p_SSM_VV']
	SSM_HH = df_SMOSAR['p_SSM_HH']
	mv = df_ground['0_5_cm'].values/100
	SSM_pred_VV, RMSE_VV, correlation_VV, coefficients_VV = regr_SSM(SSM_VV,mv)
	SSM_pred_HH, RMSE_HH, correlation_HH, coefficients_HH = regr_SSM(SSM_HH,mv)
	# Plot VV vs HH
	fig,ax = plt.subplots(1,2,figsize=[12,5])
	
	ax[0].scatter(mv,SSM_VV)
	ax[0].plot(mv, SSM_pred_VV, color='red', label='Regression')
	ax[0].text(0.1, 0.4, f"RMSE = {RMSE_VV:.2f} \n R = {correlation_VV:.2f} \n y = x*{coefficients_VV[0]:.2f}+{coefficients_VV[1]:.2f}", fontsize=10)
	ax[0].set_xlabel('measured mv')
	ax[0].set_ylabel('retrieved mv')
	ax[0].set_xlim([0, 0.5])
	ax[0].set_ylim([0, 0.5])
	ax[0].set_title('VV')
	
	ax[1].scatter(mv,SSM_HH)
	ax[1].plot(mv, SSM_pred_HH, color='red', label='Regression')
	ax[1].text(0.1, 0.4, f"RMSE = {RMSE_HH:.2f} \n R = {correlation_HH:.2f} \n y = x*{coefficients_HH[0]:.2f}+{coefficients_HH[1]:.2f}", fontsize=10)
	ax[1].set_xlabel('measured mv')
	ax[1].set_ylabel('retrieved mv')
	ax[1].set_xlim([0, 0.5])
	ax[1].set_ylim([0, 0.5])
	ax[1].set_title('HH')
	plt.suptitle(f"{filename} \n N={str(N)}")
	fig.savefig(f"")
	plt.show()
	
	
