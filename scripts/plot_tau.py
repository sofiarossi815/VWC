import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from Halli import alpha2mv_VV_Halli, alpha2mv_HH_Halli, mv2alpha_Halli
from Dobson import alpha2mv_VV_Dobs, alpha2mv_HH_Dobs, mv2alpha_Dobs



def extract_lines(obj):
    if isinstance(obj, list):
        return obj
    elif isinstance(obj, tuple):
        # Appiattisce la tupla in una lista
        return [item for item in obj if hasattr(item, 'get_label')]
    elif hasattr(obj, 'lines'):
        return obj.lines
    else:
        return [obj]


        
bb_HH_C=0.075
bb_VV_C=0.1

bb_HH_L=0.0
bb_VV_L=0.05


sa = 0.68
ca = 0.07
band = 'L'



if band == 'C':
	fr = 5.3e9
	df_rough = pd.read_excel('/home/rossi/VWC/AGRISAR/SMOSAR_3/plot_roughness/roughness_C.xlsx')
	filenames = df_rough['filenames_C'].values
	for i in range(df_rough.shape[0]):
		filepath = filenames[i]
		df_SMOS = pd.read_excel(filepath)
		
		filename= os.path.split(filepath)[1]
		fileparts = filename.split("_")
		print(fileparts)
		crop = fileparts[1]
		field_id = fileparts[3]
		band = fileparts[2]
		ang_comp = fileparts[4]
		ang = ang_comp.replace('.xlsx','')
		theta_rad = np.deg2rad(float(ang))
		if os.path.exists(f"/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx"):
			df_biomass = pd.read_excel(f"/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx")
		doy = df_SMOS['doy'].values	
		VV_C = df_SMOS['VV'].values		
		HH_C = df_SMOS['HH'].values
		VH_VV_C = df_SMOS['VH_VV'].values
		ssm_VV_p = df_SMOS[f'mean_VV'].values
		ssm_HH_p = df_SMOS[f'mean_HH'].values
		mv = df_SMOS[f'mv_measured'].values
		# alpha**2 enaf F() from observed ssm
		alpha_VV_retr_C = mv2alpha_Halli(ssm_VV_p,fr,sa,ca,theta_rad)[3]
		alpha_HH_retr_C = mv2alpha_Halli(ssm_HH_p,fr,sa,ca,theta_rad)[2]
		print(alpha_VV_retr_C)
		print(alpha_HH_retr_C)
		# evalaute tau^2 with F()(t0)
		rough_HH_start_C = df_rough['rough_HH_start_C'].iloc[i]
		rough_VV_start_C = df_rough['rough_VV_start_C'].iloc[i]
		tau_VV_start_C =  VV_C/((alpha_VV_retr_C**2)*rough_VV_start_C)
		tau_HH_start_C =  HH_C/((alpha_HH_retr_C**2)*rough_HH_start_C)
		VWC_HH_start_C = np.log(1/tau_HH_start_C)/(2*bb_HH_C*(1/np.cos(theta_rad)))
		VWC_VV_start_C = np.log(1/tau_VV_start_C)/(2*bb_VV_C*(1/np.cos(theta_rad)))
		
		# evalaute tau^2 with F()(tN)
		rough_HH_end_C = df_rough['rough_HH_end_C'].iloc[i]
		rough_VV_end_C = df_rough['rough_VV_end_C'].iloc[i]
		tau_VV_end_C =  VV_C/((alpha_VV_retr_C**2)*rough_VV_end_C)
		tau_HH_end_C =  HH_C/((alpha_HH_retr_C**2)*rough_HH_end_C)
		VWC_HH_end_C = np.log(1/tau_HH_end_C)/(2*bb_HH_C*(1/np.cos(theta_rad)))
		VWC_VV_end_C = np.log(1/tau_VV_end_C)/(2*bb_VV_C*(1/np.cos(theta_rad)))
		
		# evalaute tau^2 with F()(mean(t_HH/VV<1))
		rough_HH_mean_C = df_rough['rough_HH_mean_C'].iloc[i]
		rough_VV_mean_C = df_rough['rough_VV_mean_C'].iloc[i]
		if rough_HH_mean_C != 0 and rough_VV_mean_C != 0:
			tau_VV_mean_C =  VV_C/((alpha_VV_retr_C**2)*rough_VV_mean_C)
			tau_HH_mean_C =  HH_C/((alpha_HH_retr_C**2)*rough_HH_mean_C)
			VWC_HH_mean_C = np.log(1/tau_HH_mean_C)/(2*bb_HH_C*(1/np.cos(theta_rad)))
			VWC_VV_mean_C = np.log(1/tau_VV_mean_C)/(2*bb_VV_C*(1/np.cos(theta_rad)))
			
		# plot tau^2	
		plt.figure(figsize=[8,8])	
		plt.axhline(y = 1,linewidth=2,linestyle = '--', color= 'black')
		plt.plot(doy,tau_VV_end_C,linewidth=3,marker='s',color='green',label = f'VV-F()(tN)={rough_VV_end_C:.2f}')
		plt.plot(doy,tau_HH_end_C,linewidth=3,marker='s',color='red',label = f'HH-F()(tN)={rough_HH_end_C:.2f}')
		plt.plot(doy,tau_VV_start_C,linewidth=3,marker='s',color='blue',label = f'VV-F()(t0)={rough_VV_start_C:.2f}')
		plt.plot(doy,tau_HH_start_C,linewidth=3,marker='s',color='purple',label = f'HH-F()(t0)={rough_HH_start_C:.2f}')
		if rough_HH_mean_C != 0 and rough_VV_mean_C != 0:
			plt.plot(doy,tau_VV_mean_C,linewidth=3,marker='s',color='orange',label = f'VV-F()(mean HH<VV)={rough_VV_mean_C:.2f}')
			plt.plot(doy,tau_HH_mean_C,linewidth=3,marker='s',color='brown',label = f'HH-F()(mean HH<VV)={rough_HH_mean_C:.2f}')
		
		plt.legend()
		plt.xticks(doy)
		plt.title(f'tau^2 {crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
		plt.savefig(f'/home/rossi/VWC/AGRISAR/plots17102025/tau^2_{crop}_{field_id}_{ang}_{band}.png')
		#plt.show()
		
		# Plot VWC and biomass
		fig, ax = plt.subplots(1,1,figsize=[10,8])	
		ax.axhline(y = 0,linewidth=2,linestyle = '--', color= 'black')
		p1 = ax.plot(doy,VWC_VV_end_C,linewidth=3,marker='s',color='green',label = f'VV-F()(tN)={rough_VV_end_C:.2f}')
		p2 = ax.plot(doy,VWC_HH_end_C,linewidth=3,marker='s',color='red',label = f'HH-F()(tN)={rough_HH_end_C:.2f}')
		p3 = ax.plot(doy,VWC_VV_start_C,linewidth=3,marker='s',color='blue',label = f'VV-F()(t0)={rough_VV_start_C:.2f}')
		p4 = ax.plot(doy,VWC_HH_start_C,linewidth=3,marker='s',color='purple',label = f'HH-F()(t0)={rough_HH_start_C:.2f}')
		if rough_HH_mean_C != 0 and rough_VV_mean_C != 0:
			p5 = ax.plot(doy,VWC_VV_mean_C,linewidth=3,marker='s',color='magenta',label = f'VV-F()(mean HH<VV)={rough_VV_mean_C:.2f}')
			p6 = ax.plot(doy,VWC_HH_mean_C,linewidth=3,marker='s',color='gold',label = f'HH-F()(mean HH<VV)={rough_HH_mean_C:.2f}')
		if 'FB std (kg/m^2)' in df_biomass.columns:
			p7 = ax.errorbar(df_biomass['DOY'],df_biomass['VWC'],yerr = df_biomass['FB std (kg/m^2)'],linewidth=3,linestyle='--',marker='^',color='lime',label='in situ VWC',zorder=5)	
		else:
			p7 = ax.plot(df_biomass['DOY'],df_biomass['VWC'],linewidth=3,linestyle='--',marker='^',color='lime',label='in situ VWC',zorder=5)
			
		ax1 = ax.twinx()
		p8 = ax1.plot(doy,VH_VV_C,linewidth=3,marker='s',color='orange',label = f'VH/VV')	
		p9 = ax1.plot(doy,HH_C/VV_C,linewidth=3,marker='s',color='lightblue',label = f'HH/VV')
		if rough_HH_mean_C != 0 and rough_VV_mean_C != 0:
			lines = p1 +p2 + p3 + p4 + p5 + extract_lines(p6) + extract_lines(p7) + p8 + p9
		else:
			lines = p1 + p2 + p3 + p4 +  extract_lines(p7) + p8+ p9
			
		ax1.spines['right'].set_position(('outward', 60))
		
		labels = [line.get_label() for line in lines]
		plt.xlabel('VWC')
		plt.legend(lines, labels, loc='center left', bbox_to_anchor=(1.3, 0.5), fontsize=12)
		plt.xticks(doy)
		plt.suptitle(f'VWC {crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
		plt.savefig(f'/home/rossi/VWC/AGRISAR/plots17102025/vWC_{crop}_{field_id}_{ang}_{band}.png', bbox_inches='tight')
		#plt.show()
		
		


elif band == 'L':
	fr = 1.3e9
	df_rough = pd.read_excel('/home/rossi/VWC/AGRISAR/SMOSAR_3/plot_roughness/roughness_L.xlsx')

	filenames = df_rough['filenames_L'].values
	for i in range(df_rough.shape[0]):
		filepath = filenames[i]
		df_SMOS = pd.read_excel(filepath)
		
		filename= os.path.split(filepath)[1]
		fileparts = filename.split("_")
		print(fileparts)
		crop = fileparts[1]
		field_id = fileparts[3]
		band = fileparts[2]
		ang_comp = fileparts[4]
		ang = ang_comp.replace('.xlsx','')
		theta_rad = np.deg2rad(float(ang))
		if os.path.exists(f"/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx"):
			df_biomass = pd.read_excel(f"/home/rossi/VWC/AGRISAR/crop/biomass/{crop}_{field_id}_.xlsx")
		doy = df_SMOS['doy'].values	
		VV_L = df_SMOS['VV'].values		
		HH_L = df_SMOS['HH'].values
		ssm_VV_p = df_SMOS[f'mean_VV'].values
		ssm_HH_p = df_SMOS[f'mean_HH'].values
		VH_VV_L = df_SMOS['VH_VV'].values
		mv = df_SMOS[f'mv_measured'].values
		# alpha**2 enaf F() from observed ssm
		alpha_VV_retr_L = mv2alpha_Dobs(ssm_VV_p,fr,sa,ca,theta_rad)[3]
		alpha_HH_retr_L = mv2alpha_Dobs(ssm_HH_p,fr,sa,ca,theta_rad)[2]
		print(alpha_VV_retr_L)
		print(alpha_HH_retr_L)
		# evalaute tau^2 with F()(t0)
		rough_HH_start_L = df_rough['rough_HH_start_L'].iloc[i]
		rough_VV_start_L = df_rough['rough_VV_start_L'].iloc[i]
		tau_VV_start_L =  VV_L/((alpha_VV_retr_L**2)*rough_VV_start_L)
		tau_HH_start_L =  HH_L/((alpha_HH_retr_L**2)*rough_HH_start_L)
		VWC_HH_start_L = np.log(1/tau_HH_start_L)/(2*bb_HH_L*(1/np.cos(theta_rad)))
		VWC_VV_start_L = np.log(1/tau_VV_start_L)/(2*bb_VV_L*(1/np.cos(theta_rad)))
		
		# evalaute tau^2 with F()(tN)
		rough_HH_end_L = df_rough['rough_HH_end_L'].iloc[i]
		rough_VV_end_L = df_rough['rough_VV_end_L'].iloc[i]
		tau_VV_end_L =  VV_L/((alpha_VV_retr_L**2)*rough_VV_end_L)
		tau_HH_end_L =  HH_L/((alpha_HH_retr_L**2)*rough_HH_end_L)
		VWC_HH_end_L = np.log(1/tau_HH_end_L)/(2*bb_HH_L*(1/np.cos(theta_rad)))
		VWC_VV_end_L = np.log(1/tau_VV_end_L)/(2*bb_VV_L*(1/np.cos(theta_rad)))
		
		# evalaute tau^2 with F()(mean(t_HH/VV<1))
		rough_HH_mean_L = df_rough['rough_HH_mean_L'].iloc[i]
		rough_VV_mean_L = df_rough['rough_VV_mean_L'].iloc[i]
		if rough_HH_mean_L != 0 and rough_VV_mean_L != 0:
			tau_VV_mean_L =  VV_L/((alpha_VV_retr_L**2)*rough_VV_mean_L)
			tau_HH_mean_L =  HH_L/((alpha_HH_retr_L**2)*rough_HH_mean_L)
			VWC_HH_mean_L = np.log(1/tau_HH_mean_L)/(2*bb_HH_L*(1/np.cos(theta_rad)))
			VWC_VV_mean_L = np.log(1/tau_VV_mean_L)/(2*bb_VV_L*(1/np.cos(theta_rad)))
			
		plt.figure(figsize=[8,8])	
		plt.axhline(y = 1,linewidth=2,linestyle = '--', color= 'black')
		plt.plot(doy,tau_VV_end_L,linewidth=3,marker='s',color='green',label = f'VV-F()(tN)={rough_VV_end_L:.2f}')
		plt.plot(doy,tau_HH_end_L,linewidth=3,marker='s',color='red',label = f'HH-F()(tN)={rough_HH_end_L:.2f}')
		plt.plot(doy,tau_VV_start_L,linewidth=3,marker='s',color='blue',label = f'VV-F()(t0)={rough_VV_start_L:.2f}')
		plt.plot(doy,tau_HH_start_L,linewidth=3,marker='s',color='purple',label = f'HH-F()(t0)={rough_HH_start_L:.2f}')
		if rough_HH_mean_L != 0 and rough_VV_mean_L != 0:
			plt.plot(doy,tau_VV_mean_L,linewidth=3,marker='s',color='orange',label = f'VV-F()(mean HH<VV)={rough_VV_mean_L:.2f}')
			plt.plot(doy,tau_HH_mean_L,linewidth=3,marker='s',color='brown',label = f'HH-F()(mean HH<VV)={rough_HH_mean_L:.2f}')
		plt.legend()
		plt.xticks(doy)
		plt.title(f'tau^2 {crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
		plt.savefig(f'/home/rossi/VWC/AGRISAR/plots17102025/tau^2_{crop}_{field_id}_{ang}_{band}.png')
		#plt.show()
		
		# Plot VWC and biomass
		fig, ax = plt.subplots(1,1,figsize=[10,8])	
		ax.axhline(y = 0,linewidth=2,linestyle = '--', color= 'black')
		p1 = ax.plot(doy,VWC_VV_end_L,linewidth=3,marker='s',color='green',label = f'VV-F()(tN)={rough_VV_end_L:.2f}')
		#p2 = ax.plot(doy,VWC_HH_end_L,linewidth=3,marker='s',color='red',label = f'HH-F()(tN)={rough_HH_end_L:.2f}')
		p3 = ax.plot(doy,VWC_VV_start_L,linewidth=3,marker='s',color='blue',label = f'VV-F()(t0)={rough_VV_start_L:.2f}')
		#p4 = ax.plot(doy,VWC_HH_start_L,linewidth=3,marker='s',color='purple',label = f'HH-F()(t0)={rough_HH_start_L:.2f}')
		if rough_HH_mean_L != 0 and rough_VV_mean_L != 0:
			p5 = ax.plot(doy,VWC_VV_mean_L,linewidth=3,marker='s',color='magenta',label = f'VV-F()(mean HH<VV)={rough_VV_mean_L:.2f}')
			#p6 = ax.plot(doy,VWC_HH_mean_L,linewidth=3,marker='s',color='gold',label = f'HH-F()(mean HH<VV)={rough_HH_mean_L:.2f}')
		if 'FB std (kg/m^2)' in df_biomass.columns:
			p7 = ax.errorbar(df_biomass['DOY'],df_biomass['VWC'],yerr = df_biomass['FB std (kg/m^2)'],linewidth=3,linestyle='--',marker='^',color='lime',label='in situ VWC',zorder=5)	
		else:
			p7 = ax.plot(df_biomass['DOY'],df_biomass['VWC'],linewidth=3,linestyle='--',marker='^',color='lime',label='in situ VWC',zorder=5)
			
		ax1 = ax.twinx()
		p8 = ax1.plot(doy,VH_VV_L,linewidth=3,marker='s',color='orange',label = f'VH/VV')	
		p9 = ax1.plot(doy,HH_L/VV_L,linewidth=3,marker='s',color='red',label = f'HH/VV')
		if rough_HH_mean_L != 0 and rough_VV_mean_L != 0:
			lines = p1  + p3  + p5 + extract_lines(p7) + p8+ p9
		else:
			lines = p1  + p3  + extract_lines(p7) + p8+ p9
			
		ax1.spines['right'].set_position(('outward', 60))
		
		labels = [line.get_label() for line in lines]
		plt.xlabel('VWC')
		plt.legend(lines, labels, loc='center left', bbox_to_anchor=(1.3, 0.5), fontsize=12)
		plt.xticks(doy)
		plt.suptitle(f'VWC {crop} {field_id} {ang} {band}',fontsize= 16,fontweight='bold')
		plt.savefig(f'/home/rossi/VWC/AGRISAR/plots17102025/VWC_{crop}_{field_id}_{ang}_{band}.png', bbox_inches='tight')
		#plt.show()

