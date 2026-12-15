"""Test: prodotto "250 m" smoothato (come postproc_VWC.py: negativi -> NaN, media mobile su 3 date, blocchi 3x3 con
almeno 3 pixel validi) per V18-V21, Tavoliere D124 bpp 0.1, 2021-2022. Uscite in /home/rossi/VWC/test_250m (i
prodotti ufficiali non vengono toccati)."""
import glob, os, sys
sys.path.insert(0, '/home/rossi/VWC')
from py_VWC.utils.utils import load_stack_from_pathlist, save_stack_as_geotiffs
from py_VWC.utils.utils_postprocess import filter_negative_vals, rolling_average_stack, downsampling_stack
DR = '/hav/soil/work/data_SR/VWC'; OUT = '/home/rossi/VWC/test_250m'
for v in ['V18', 'V19', 'V20', 'V21']:
    for anno in [2021, 2022]:
        fs = sorted(glob.glob(f'{DR}/output_VWC_{v}/ApulianTav/output_VWC_S1_D124_0.1_{anno}_merged/VWC_merged_*.tif'))
        st = load_stack_from_pathlist(fs, name='VWC')
        sm = rolling_average_stack(filter_negative_vals(st), time_wind=3)
        mean, _ = downsampling_stack(sm, down_fact=3, valist_th=3)
        o = f'{OUT}/{v}/output_VWC_S1_D124_0.1_{anno}_merged'
        save_stack_as_geotiffs(mean, output_folder=o, folder_fallback=o, param='VWC_250m_sm_avg')
        print(v, anno, len(fs), 'date ->', o, flush=True)
