import numpy as np
import os
import pandas as pd
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from mv_to_alpha import mv2alpha_Halli

sa = 0.68
ca = 0.07
freq = 5.3e9
ground_dir = '/home/rossi/VWC/AGRISAR/ground'

ground_files = os.listdir(ground_dir)


doy_min_VV = []
doy_min_HH = []
file_remsens = []
alpha_min_VV = []
alpha_min_HH = []
alpha_glob_VV = []
alpha_glob_HH = []
theta = []
crops = []

for filename in ground_files[:]:
	filepath = os.path.join(ground_dir,filename)
	print(filename)
	ground_df = pd.read_excel(filepath)
	doy = ground_df['DOY']
	partfile = filename.split('_')
	crop = partfile[0]
	n_field = partfile[1]
	targ = f'{crop}_C_{n_field}_'
	rem_path = f'/home/rossi/VWC/AGRISAR/remsens/{crop}/'
	rem_dir = os.listdir(rem_path)
	matching_files = [f for f in rem_dir if targ in f]
	if matching_files:
		theta_deg = matching_files[0].split('_')[3]
		sm = ground_df['0_5_cm'].values/100
		print(matching_files)
		theta_rad = np.deg2rad(float(theta_deg))


		
		eps_s_re, eps_s_im, alpha_HH, alpha_VV = mv2alpha_Halli(sm,freq,sa*100,ca*100,theta_rad)
		alpha_glob_VV.extend(alpha_VV)
		alpha_glob_HH.extend(alpha_HH)
		index_ssm_0 = np.where(sm>0)
		min_val_VV = np.min(alpha_VV[index_ssm_0])
		min_val_HH = np.min(alpha_HH[index_ssm_0])
		index_min_VV = np.where(alpha_VV == min_val_VV)[0][0]
		index_min_HH = np.where(alpha_HH == min_val_HH)[0][0]
		
		doy_min_VV.append(doy[index_min_VV])
		doy_min_HH.append(doy[index_min_HH])
		file_remsens.append(os.path.join(rem_path,matching_files[0]))
		alpha_min_VV.append(alpha_VV[index_min_VV])
		alpha_min_HH.append(alpha_HH[index_min_HH])
		theta.append(theta_deg)
		crops.append(crop)
	
df_alphamin = pd.DataFrame({'remsens_file':file_remsens,
			'doy_VV':doy_min_VV,			
			'alpha_min_VV':alpha_min_VV,
			'doy_HH':doy_min_HH,
			'alpha_min_HH':alpha_min_HH,			
			'crop':crops,
			'theta':theta})
print(df_alphamin)
df_alphamin.to_excel('/home/rossi/VWC/AGRISAR/alpha_min.xlsx')

