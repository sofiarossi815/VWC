import pandas as pd
from dbfread import DBF
import os

DIR_DBF = '/ocean/data_RS/study_sites/smapvex12_data/DATASET_from_WEB/10June2013_DBFtables_DATABASE/DBFtables/'
DIR_OUT = '/home/rossi/VWC/SMAPVEX12/'
os.makedirs(DIR_OUT, exist_ok = True)

# Carica il file
lidt_dbf = os.listdir(DIR_DBF)
for dbf in lidt_dbf:
    if dbf.endswith('.dbf'):
        dbf_path = os.path.join(DIR_DBF, dbf)
        table = DBF(dbf_path)
        df = pd.DataFrame(iter(table))
        df.to_excel(f'{DIR_OUT}{os.path.splitext(dbf)[0]}.xlsx')


