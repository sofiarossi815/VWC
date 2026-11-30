import re
import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime,date

crops = ['wheat', 'barley', 'rape', 'beet', 'maize']
rem_path = f'/home/rossi/VWC/AGRISAR/crop/biomass/'
rem_dir = os.listdir(rem_path)
for crop in crops:
	print(crop)
	targ = f'{crop}_'	
	matching_files = [f for f in rem_dir if targ in f]
	if matching_files:
		plt.figure()
		for filename in matching_files:
			filepath = os.path.join(rem_path,filename)
			df_biomass = pd.read_excel(filepath)
			
			plt.plot(df_biomass['DOY'],df_biomass['FB TOT (kg/m^2)'], marker = 's', linestyle='--',markersize = 10, color = 'green')
		plt.show()	
