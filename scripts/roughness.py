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
import math
# Import precipitation info
prec_df = pd.read_excel('/home/rossi/VWC/AGRISAR/precipitations.xlsx')
prec_df['year'] = pd.to_datetime(prec_df['year'])
print(prec_df['year'])
startdate = datetime(2006, 4, 19)
enddate = datetime(2006, 8, 2)
prec_df = prec_df.loc[(prec_df['year'] >= startdate) & (prec_df['year'] <= enddate)]
dates1 = pd.to_datetime(prec_df['year']).dt.strftime('%Y-%m-%d')
date_objs1 = [datetime.strptime(date1, "%Y-%m-%d") for date1 in dates1]
doy1 = [date_obj1.timetuple().tm_yday for date_obj1 in date_objs1]



dir_SMOS = '/home/rossi/VWC/AGRISAR/SMOSAR_3/'
list_SMOS = os.listdir(dir_SMOS)

rough_HH_start_C = []
rough_VV_start_C = []
rough_HH_end_C = []
rough_VV_end_C = []
rough_HH_mean_C = []
rough_VV_mean_C = []
filenames_C = []
rough_HH_start_L = []
rough_VV_start_L = []
rough_HH_end_L = []
rough_VV_end_L = []
rough_HH_mean_L = []
rough_VV_mean_L = []
filenames_L = []

for filename in list_SMOS:
	if filename.endswith('.xlsx'):
		filepath = os.path.join(dir_SMOS,filename)

		df_SMOS = pd.read_excel(filepath)
		print(df_SMOS.columns)
		doy = df_SMOS['doy'].values
		sa = 0.68
		ca = 0.07


		fileparts = filename.split("_")
		print(fileparts)
		crop = fileparts[1]
		field_id = fileparts[3]
		band = fileparts[2]
		ang_comp = fileparts[4]
		ang = ang_comp.replace('.xlsx','')
		theta_rad = np.deg2rad(float(ang))
		print(crop,field_id,band,ang)
		ssm_VV_p = df_SMOS[f'mean_VV'].values
		ssm_HH_p = df_SMOS[f'mean_HH'].values
		mv = df_SMOS[f'mv_measured'].values
		# Derive alpha from estimated SSM
		if os.path.exists(f"/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx"):
			df_biomass = pd.read_excel(f"/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx")	
			

		if band == 'C' :
			fr = 5.3e9
			print(crop,field_id,band,ang)
			VV_C = df_SMOS['VV'].values		
			HH_C = df_SMOS['HH'].values
			HH_VV_C = HH_C/VV_C
			# alpha**2 enaf F() from observed ssm
			alpha_VV_retr_C = mv2alpha_Halli(ssm_VV_p,fr,sa,ca,theta_rad)[3]
			alpha_HH_retr_C = mv2alpha_Halli(ssm_HH_p,fr,sa,ca,theta_rad)[2]
			F_obs_C_VV = VV_C/(alpha_VV_retr_C**2)
			F_obs_C_HH = HH_C/(alpha_HH_retr_C**2)
			# alpha**2 enaf F() from insitu ssm
			alpha_VV_situ_C = mv2alpha_Halli(mv,fr,sa,ca,theta_rad)[3]
			alpha_HH_situ_C = mv2alpha_Halli(mv,fr,sa,ca,theta_rad)[2]
			F_situ_C_VV = VV_C/(alpha_VV_situ_C**2)
			F_situ_C_HH = HH_C/(alpha_HH_situ_C**2)
			
			filenames_C.append(filepath)
			rough_HH_start_C.append(F_obs_C_HH[0])
			rough_VV_start_C.append(F_obs_C_VV[0])
			rough_HH_end_C.append(F_obs_C_HH[-1])
			rough_VV_end_C.append(F_obs_C_VV[-1])
			id_bare = np.where(HH_VV_C>1)
			if len(id_bare) > 0:
				rough_HH_mean_C.append(np.mean(F_obs_C_HH[id_bare]))
				rough_VV_mean_C.append(np.mean(F_obs_C_VV[id_bare]))
			else:
				rough_HH_mean_C.append(0)
				rough_VV_mean_C.append(0)
			
			
			#Plop section
			fig, ax = plt.subplots(1,1,figsize=[12,8])
			ax3 = ax.twinx()
			
			p1= ax.plot(doy,F_obs_C_VV,linewidth=3,marker='s',color='green',label='F() obs VV',zorder=15)
			p2 = ax.plot(doy,F_obs_C_HH,linewidth=3,marker='s',color='red',label='F() obs HH',zorder=15)
			p3 = ax.plot(doy,F_situ_C_VV,linewidth=3,marker='s',color='purple',label='F() situ VV',zorder=15)
			p4 = ax.plot(doy,F_situ_C_HH,linewidth=3,marker='s',color='orange',label='F() situ HH',zorder=15)
			ax.tick_params(axis='y', labelsize = 12)
			ax.set_ylabel('', fontsize = 12)
			ax.set_xticks(doy)
			ax.tick_params(axis='x', labelsize = 12)
			ax2 = ax.twinx()
			p5 = ax2.plot(doy,mv,linewidth=3,linestyle='--',marker='^',color='blue',label='in situ SSM',zorder=10)
			ax2.tick_params(axis='y', labelsize = 12)
			ax2.set_ylabel('m^3/m^3', fontsize = 12,color='blue',fontweight='bold')
			p6 = ax3.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
			ax3.set_ylabel('[mm/day]', fontsize = 12,color = 'turquoise',fontweight='bold')
			ax3.tick_params(axis='y', labelsize = 12,color = 'turquoise' )
			ax3.spines['right'].set_position(('outward', 60))
			ax4 = ax.twinx()
			p7 = ax4.plot(df_biomass['DOY'],df_biomass['VWC'],linewidth=3,linestyle='--',marker='^',color='lime',label='in situ VWC',zorder=5)
			ax4.set_ylabel('kg/m^2', fontsize = 12,color='lime',fontweight='bold')
			ax4.tick_params(axis='y', labelsize = 12,color='lime')
			ax4.spines['right'].set_position(('outward', 120))
			lines = p1 + p2 + p3 + p4 + p5 + p7
			labels = [line.get_label() for line in lines]
			ax.xaxis.grid
			ax.yaxis.grid
			# Place legend outside the plot with increased spacing
			ax.legend(lines, labels, loc='center left', bbox_to_anchor=(1.3, 0.5), fontsize=12)
			ax.set_title(f'F() {crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
			fig.savefig(f"/home/rossi/VWC/AGRISAR/plots17102025/F()_{crop}_{field_id}_{ang}_{band}.png", bbox_inches='tight')
		elif band == 'L':
			fr = 1.3e9
			VV_L = df_SMOS['VV'].values		
			HH_L = df_SMOS['HH'].values
			
			HH_VV_L = HH_L/VV_L
			# alpha**2 enaf F() from observed ssm
			alpha_VV_retr_L = mv2alpha_Dobs(ssm_VV_p,fr,sa,ca,theta_rad)[3]
			alpha_HH_retr_L = mv2alpha_Dobs(ssm_HH_p,fr,sa,ca,theta_rad)[2]
			F_obs_L_VV = VV_L/(alpha_VV_retr_L**2)
			F_obs_L_HH = HH_L/(alpha_HH_retr_L**2)
			# alpha**2 enaf F() from insitu ssm
			alpha_VV_situ_L = mv2alpha_Dobs(mv,fr,sa,ca,theta_rad)[3]
			alpha_HH_situ_L = mv2alpha_Dobs(mv,fr,sa,ca,theta_rad)[2]
			F_situ_L_VV = VV_L/(alpha_VV_situ_L**2)
			F_situ_L_HH = HH_L/(alpha_HH_situ_L**2)
			
			filenames_L.append(filepath)
			rough_HH_start_L.append(F_obs_L_HH[0])
			rough_VV_start_L.append(F_obs_L_VV[0])
			rough_HH_end_L.append(F_obs_L_HH[-1])
			rough_VV_end_L.append(F_obs_L_VV[-1])
			id_bare = np.where(HH_VV_L<1)
			if len(id_bare) > 0:
				rough_HH_mean_L.append(np.mean(F_obs_L_HH[id_bare]))
				rough_VV_mean_L.append(np.mean(F_obs_L_VV[id_bare]))
			else:
				rough_HH_mean_L.append(0)
				rough_VV_mean_L.append(0)
				
			#Plot section
			fig, ax = plt.subplots(1,1,figsize=[12,8])
			ax3 = ax.twinx()	
			p1= ax.plot(doy,F_obs_L_VV,linewidth=3,marker='s',color='green',label='F() obs VV',zorder=15)
			p2 = ax.plot(doy,F_obs_L_HH,linewidth=3,marker='s',color='red',label='F() obs HH',zorder=15)
			p3 = ax.plot(doy,F_situ_L_VV,linewidth=3,marker='s',color='purple',label='F() situ VV',zorder=15)
			p4 = ax.plot(doy,F_situ_L_HH,linewidth=3,marker='s',color='orange',label='F() situ HH',zorder=15)
			ax.tick_params(axis='y', labelsize = 12)
			ax.set_ylabel('', fontsize = 12)
			ax.set_xticks(doy)
			ax.tick_params(axis='x', labelsize = 12)
			ax2 = ax.twinx()
			p5 = ax2.plot(doy,mv,linewidth=3,linestyle='--',marker='^',color='blue',label='in situ SSM',zorder=10)
			ax2.tick_params(axis='y', labelsize = 12)
			ax2.set_ylabel('m^3/m^3', fontsize = 12,color='blue',fontweight='bold')
			p6 = ax3.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
			ax3.set_ylabel('[mm/day]', fontsize = 12,color = 'turquoise',fontweight='bold')
			ax3.tick_params(axis='y', labelsize = 12,color = 'turquoise' )
			ax3.spines['right'].set_position(('outward', 60))
			ax4 = ax.twinx()
			p7 = ax4.plot(df_biomass['DOY'],df_biomass['VWC'],linewidth=3,linestyle='--',marker='^',color='lime',label='in situ VWC',zorder=5)
			ax4.set_ylabel('kg/m^2', fontsize = 12,color='lime',fontweight='bold')
			ax4.tick_params(axis='y', labelsize = 12,color='lime')
			ax4.spines['right'].set_position(('outward', 120))
			lines = p1 + p2 + p3 + p4 + p5 + p7
			labels = [line.get_label() for line in lines]
			ax.xaxis.grid
			ax.yaxis.grid
			# Place legend outside the plot with increased spacing
			ax.legend(lines, labels, loc='center left', bbox_to_anchor=(1.3, 0.5), fontsize=12)
			ax.set_title(f'F() {crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
			fig.savefig(f"/home/rossi/VWC/AGRISAR/plots17102025/F()_{crop}_{field_id}_{ang}_{band}.png", bbox_inches='tight')
			

	

	
df_rough_C = pd.DataFrame({'filenames_C':filenames_C,
			'rough_HH_start_C':rough_HH_start_C,
			'rough_VV_start_C':rough_VV_start_C,
			'rough_HH_end_C':rough_HH_end_C,
			'rough_VV_end_C':rough_VV_end_C,
			'rough_HH_mean_C':rough_HH_mean_C,
			'rough_VV_mean_C':rough_VV_mean_C
			})
			
df_rough_C.to_excel('/home/rossi/VWC/AGRISAR/SMOSAR_3/plot_roughness/roughness_C.xlsx')


df_rough_L = pd.DataFrame({'filenames_L':filenames_L,
			'rough_HH_start_L':rough_HH_start_L,
			'rough_VV_start_L':rough_VV_start_L,
			'rough_HH_end_L':rough_HH_end_L,
			'rough_VV_end_L':rough_VV_end_L,
			'rough_HH_mean_L':rough_HH_mean_L,
			'rough_VV_mean_L':rough_VV_mean_L
			})
			


df_rough_L.to_excel('/home/rossi/VWC/AGRISAR/SMOSAR_3/plot_roughness/roughness_L.xlsx')



