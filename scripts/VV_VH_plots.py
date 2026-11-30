import re
import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime,date

crop = ['wheat', 'rape', 'beet']


prec_df = pd.read_excel('/home/rossi/VWC/AGRISAR/precipitations.xlsx')
prec_df['year'] = pd.to_datetime(prec_df['year'])
print(prec_df['year'])
startdate = datetime(2006, 4, 19)
enddate = datetime(2006, 8, 2)
prec_df = prec_df.loc[(prec_df['year'] >= startdate) & (prec_df['year'] <= enddate)]



fig,ax = plt.subplots(figsize=(16, 14))
for c in crop[:]:
	dir_crop = f"/home/rossi/VWC/AGRISAR/remsens/{c}/"
	files = os.listdir(dir_crop)
	for filename in files[:]:
		if filename.endswith('.xlsx'):
			partfile = filename.split('_')
			band = partfile[1]
			ang = partfile[3]
			print(partfile)
			filepath = os.path.join(dir_crop, filename)
			df = pd.read_excel(filepath)


			doy = df['DOY']
			dates1 = pd.to_datetime(prec_df['year']).dt.strftime('%Y-%m-%d')
			date_objs1 = [datetime.strptime(date1, "%Y-%m-%d") for date1 in dates1]
			doy1 = [date_obj1.timetuple().tm_yday for date_obj1 in date_objs1]



			#VH_VV = df['VH_dB']-df['VV_dB']
			if (c == 'wheat' and ang in ['33','40'] and band == 'C') or (c in ['rape', 'beet'] and ang in ['30.8','49.4'] and band in ['L','C']):
				#ax.plot(doy,df['VV_dB'], marker = '^', linestyle='-', linewidth = 3, markersize = 10, label = f'VV {c} {ang} {band}')
				ax.plot(doy,df['VH_dB'],  marker = '^', linestyle='-', linewidth = 3, markersize = 10, label = f'VH {c} {ang} {band}')
				#ax.plot(doy,VH_VV,color = 'green',  marker = '^', linestyle='-', linewidth = 3, markersize = 10, label = 'VH/VV')
				#ax.plot(doy,df['HH_dB'],color = 'purple',  marker = '^', linestyle='-', linewidth = 3, markersize = 10, label = 'HH')

				ax.set_xticks(doy)
				#ax.set_xticklabels(dates, rotation=45, ha='right', fontsize = 14)
				ax.set_xlabel('Date', fontsize = 14)
				ax.set_ylabel('[dB]', fontsize = 14)

				ax1 = ax.twinx()
				ax1.bar(doy1,prec_df['prec_rate_mm_day'])
				ax1.set_ylabel('[mm/day]', fontsize = 14)
				ax1.tick_params(axis='y', labelsize = 14)

				# Import info on soil moisture
				'''if os.path.exists(f"/home/rossi/VWC/AGRISAR/ground/{c}_{partfile[2]}_.xlsx"):
					df_soil = pd.read_excel(f"/home/rossi/VWC/AGRISAR/ground/{c}_{partfile[2]}_.xlsx")

					ax2 = ax.twinx()
					ax2.plot(doy,df_soil['0_5_cm'], marker = 's', linestyle='--',markersize = 10, color = 'mediumblue')
					ax2.set_ylabel('[m^3/m^3]', color='mediumblue', fontsize = 14)
					ax2.tick_params(axis='y', labelcolor='mediumblue', labelsize = 14)

				if os.path.exists(f"/home/rossi/VWC/AGRISAR/crop/biomass/{c}_{partfile[2]}_.xlsx"):
					df_biomass = pd.read_excel(f"/home/rossi/VWC/AGRISAR/crop/biomass/{c}_{partfile[2]}_.xlsx")
					ax3 = ax.twinx()
					ax3.plot(df_biomass['DOY'],df_biomass['FB TOT (kg/m^2)'], marker = 's', linestyle='--',markersize = 10, color = 'green')
					ax3.set_ylabel('Biomass [kg/m^2]', color='green', fontsize = 14)
					ax3.tick_params(axis='y', labelcolor='green', labelsize = 14)'''

#plt.title(f"VV VH plot for {partfile[0]} - field {partfile[2]} - band {partfile[1]} \n - incidence angle {partfile[3]}°", fontsize = 16)
ax.legend()
plt.show()
			#fig.savefig(f'/home/rossi/VWC/AGRISAR/VV_VH_plots/plot_VV_VH_{"_".join(partfile[:4])}.png')


