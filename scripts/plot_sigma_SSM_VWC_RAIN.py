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

rough_HH = []
rough_VV = []
filenames = []
sa = 0.68
ca = 0.07

for filename in list_SMOS:
	if filename.endswith('.xlsx'):
		filepath = os.path.join(dir_SMOS,filename)

		df_SMOS = pd.read_excel(filepath)
		print(df_SMOS.columns)
		doy = df_SMOS['doy'].values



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
			

		if band == 'C':
			fr = 5.3e9
			print(crop,field_id,band,ang)
			VV_C = df_SMOS['VV'].values		
			HH_C = df_SMOS['HH'].values
			VH_VV_C = df_SMOS['VH_VV'].values
			HH_VV_C = HH_C/VV_C
			#eps_s_re, eps_s_im, alpha_HH, alpha_VV
			alpha_VV_retr_C = mv2alpha_Halli(ssm_VV_p,fr,sa,ca,theta_rad)[3]
			#print(alpha_VV_retr)
			alpha_HH_retr_C = mv2alpha_Halli(ssm_HH_p,fr,sa,ca,theta_rad)[2]
			#print(alpha_HH_retr)
			VV_alpha2VV_C = VV_C/(alpha_VV_retr_C**2)
			#print('VV/alphaVV^2',VV_alpha2VV)
			HH_alpha2HH_C = HH_C/(alpha_HH_retr_C**2)
			#print('HH/alphaHH^2',HH_alpha2HH)
			
			fig, ax = plt.subplots(1,1,figsize=[8,8])
			ax3 = ax.twinx()
			p6 = ax3.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
			ax3.set_ylabel(r'$mm/day$', fontsize = 14,color = 'turquoise',fontweight='bold')
			ax3.tick_params(axis='y', labelsize = 14,color = 'turquoise' )
			ax3.spines['right'].set_position(('outward', 60))
			#p1= ax.plot(doy,20*np.log10(VV_C)-60,linewidth=3,marker='s',color='green',label=r"$\sigma_{VV}$",zorder=15)
			p2 = ax.plot(doy,20*np.log10(HH_C)-60,linewidth=3,marker='s',color='red',label=r"$\sigma_{HH}$",zorder=15)
			#p3 = ax.plot(doy,20*np.log10(VH_VV_C),linewidth=3,marker='s',color='purple',label='VH/VV',zorder=15)
			#p4 = ax.plot(doy,20*np.log10(HH_VV_C),linewidth=3,marker='s',color='orange',label='HH/VV',zorder=15)
			ax.tick_params(axis='x', labelsize = 12,rotation=45)
			
			ax.set_ylabel('dB', fontsize = 12,fontweight='bold')
			ax.set_xlabel('DOY', fontsize = 12,fontweight='bold')
			
			
			for label in ax.get_xticklabels() + ax.get_yticklabels():
			    label.set_fontweight('bold')
			    
			

			for label in ax3.get_xticklabels() + ax3.get_yticklabels():
			    label.set_fontweight('bold')
			
			for spine in ax.spines.values():
			    spine.set_linewidth(3)  # Set thickness to 3

			ax.set_xticks(doy)
			ax.tick_params(axis='x', labelsize = 12)
			ax2 = ax.twinx()
			p5 = ax2.plot(doy,mv,linewidth=3,linestyle='--',marker='^',color='blue',label='SSM',zorder=10)
			ax2.tick_params(axis='y', labelsize = 12)
			ax2.set_ylabel(r'$m^3/m^3$', fontsize = 12,color='blue',fontweight='bold')
			for label in ax2.get_xticklabels() + ax2.get_yticklabels():
			    label.set_fontweight('bold')
			
			'''ax4 = ax.twinx()
			p7 = ax4.plot(df_biomass['DOY'],df_biomass['VWC'],linewidth=3,linestyle='--',marker='^',color='lime',label='Fresh biomass',zorder=5)
			ax4.set_ylabel(r'$kg/m^2$', fontsize = 14,color='lime',fontweight='bold')
			ax4.tick_params(axis='y', labelsize = 14,color='lime')
			ax4.spines['right'].set_position(('outward', 120))'''
			lines = p2 +  p5 
			labels = [line.get_label() for line in lines]
			ax.xaxis.grid
			ax.yaxis.grid
			for spine in ax3.spines.values():
			    spine.set_linewidth(3)  # Set thickness to 3


			# Place legend outside the plot with increased spacing
			ax.legend(lines, labels, loc='center left', bbox_to_anchor=(1.3, 0.5), fontsize=12)
			ax.set_title(f'{crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
			fig.savefig(f"/home/rossi/VWC/AGRISAR/plots17102025/{crop}_{field_id}_{ang}_{band}.png", bbox_inches='tight')
		elif band == 'L':
			fr = 1.3e9
			VV_L = df_SMOS['VV'].values		
			HH_L = df_SMOS['HH'].values
			VH_VV_L = df_SMOS['VH_VV'].values
			HH_VV_L = HH_L/VV_L
			#eps_s_re, eps_s_im, alpha_HH, alpha_VV
			alpha_VV_retr_L = mv2alpha_Dobs(ssm_VV_p,fr,sa,ca,theta_rad)[3]
			#print(alpha_VV_retr)
			alpha_HH_retr_L = mv2alpha_Dobs(ssm_HH_p,fr,sa,ca,theta_rad)[2]
			#print(alpha_HH_retr)
			VV_alpha2VV_L = VV_L/(alpha_VV_retr_L**2)
			#print('VV/alphaVV^2',VV_alpha2VV)
			HH_alpha2HH_L = HH_L/(alpha_HH_retr_L**2)
			#print('HH/alphaHH^2',HH_alpha2HH)
			fig, ax = plt.subplots(1,1,figsize=[12,8])
			
			p1= ax.plot(doy,20*np.log10(VV_L)-60,linewidth=3,marker='s',color='green',label='VV')
			p2 = ax.plot(doy,20*np.log10(HH_L)-60,linewidth=3,marker='s',color='red',label='HH')
			p3 = ax.plot(doy,20*np.log10(VH_VV_L),linewidth=3,marker='s',color='purple',label='VH/VV')
			p4 = ax.plot(doy,20*np.log10(HH_VV_L),linewidth=3,marker='s',color='orange',label='HH/VV')
			ax.tick_params(axis='y', labelsize = 12)
			ax.set_ylabel('dB', fontsize = 12)
			ax.set_xticks(doy)
			ax.tick_params(axis='x', labelsize = 12)
			ax2 = ax.twinx()
			p5 = ax2.plot(doy,mv,linewidth=3,linestyle='--',marker='^',color='blue',label='in situ SSM')
			ax2.tick_params(axis='y', labelsize = 12)
			ax2.set_ylabel('m^3/m^3', fontsize = 12,color='blue',fontweight='bold')
			ax3 = ax.twinx()
			p6 = ax3.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
			ax3.set_ylabel('[mm/day]', fontsize = 12,color = 'turquoise',fontweight='bold')
			ax3.tick_params(axis='y', labelsize = 12,color = 'turquoise' )
			ax3.spines['right'].set_position(('outward', 60))
			ax4 = ax.twinx()
			p7 = ax4.plot(df_biomass['DOY'],df_biomass['VWC'],linewidth=3,linestyle='--',marker='^',color='lime',label='in situ VWC')
			ax4.set_ylabel('kg/m^2', fontsize = 12,color='lime',fontweight='bold')
			ax4.tick_params(axis='y', labelsize = 12,color='lime')
			ax4.spines['right'].set_position(('outward', 120))
			lines = p1 + p2 + p3 + p4 + p5 + p7
			labels = [line.get_label() for line in lines]
			ax.xaxis.grid
			ax.yaxis.grid
			# Place legend outside the plot with increased spacing
			ax.legend(lines, labels, loc='center left', bbox_to_anchor=(1.3, 0.5), fontsize=12)
			ax.set_title(f'{crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
			fig.savefig(f"/home/rossi/VWC/AGRISAR/plots17102025/{crop}_{field_id}_{ang}_{band}.png", bbox_inches='tight')

		
df_rough = pd.DataFrame({'filenames':filenames,
						'rough_HH':rough_HH,
						'rough_VV':rough_VV})



