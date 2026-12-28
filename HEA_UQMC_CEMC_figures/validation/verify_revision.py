"""Check revision outputs and consistency across tables and figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parents[1]
report = {}
for tag in ['1','S10','S12']:
    out = root/f'Table_{tag}/outputs'
    result = json.loads((out/'validation.json').read_text())
    if result['mismatches']:
        raise ValueError(tag)
    report['Table_'+tag] = result
    for ext in ['csv','md','html']:
        if not (out/f'table{tag}.{ext}').stat().st_size:
            raise ValueError(tag)

frames = []
for table,fig in [('1','S6'),('S10','S7')]:
    paths = [root/f'{f}/outputs/temperature_probabilities.csv' for f in ['Table_'+table,'Fig_'+fig]]
    first,second = map(pd.read_csv,paths)
    pd.testing.assert_frame_equal(first,second)
    if len(first)!=228 or first.duplicated(['dataset','temperature']).any():
        raise ValueError(table)
    frames.append(first.set_index(['dataset','temperature']))
report['maximum_absolute_probability_change'] = round(float((frames[1]-frames[0]).abs().max().max()),6)
report['ML1_best_CRPS'] = float(frames[1].loc[('Study 2, ML1','Best'),'crps'])
for case in ['Pt','fcc100_hollow']:
    folder = root/'Fig_4/data'
    meta = json.loads((folder/f'{case}_metadata.json').read_text())
    bins = pd.read_csv(folder/f'{case}_contributions.csv')
    for method,activity in meta['activities'].items():
        np.testing.assert_allclose(bins[method].sum(),activity,rtol=1e-7)
report['figures'] = []
for tag in [*range(1,7), *(f'S{i}' for i in range(6,22))]:
    folder = root/f'Fig_{tag}'
    meta = json.loads((folder/'figure.json').read_text())
    if str(meta['figure']).removeprefix('Fig_')!=str(tag):
        raise ValueError(tag)
    for key in ['numeric_data','shared_inputs','outputs']:
        for file in meta.get(key,[]):
            if not (folder/file).exists():
                raise FileNotFoundError(file)
    names = [f'Fig_S13_page_{p}.png' for p in (1,2)] if tag=='S13' else [f'Fig_{tag}.png']
    for name in names:
        with Image.open(folder/'outputs'/name) as im:
            im.verify()
    report['figures'].append(folder.name)
report['parity'] = json.loads((root/'Fig_S20/outputs/metrics.json').read_text())
(root/'validation/revision_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print('Checked',len(report['figures']),'figures and 3 tables.')
