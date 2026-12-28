"""Regenerate Fig. 4 activity curves from the same unshifted site ensembles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

root = Path(__file__).resolve().parents[2]
data = root/'Fig_4/data'
for tag, facet, site in [('Pt','PtPdRhRuIr_fcc111','top'), ('fcc100_hollow','FeCoNiPdPt_fcc100','hollow')]:
    meta = json.loads((data/f'{tag}_metadata.json').read_text())
    arrays = np.load(root/'workflows'/facet/'equi-atomic/cases'/site/'site_predictions_no_shift.npz')
    opt = meta['optimum_eV']
    samples = {m: arrays[k+'_values'].ravel() for m,k in
               zip(['Homogeneous','CEMC','CEMC + layer shuffled'],['random','cemc','shuffled'])}
    energies = np.concatenate(list(samples.values()))
    edges = np.array(meta['histogram_edges_eV'])
    if tag == 'Pt':
        ref = np.array(json.loads((data/'Pt_bin_reference.json').read_text())['common_bin_edges_eV'])
        width = ref[1]-ref[0]
        left = min(0, int(np.floor((energies.min()-.06-ref[0])/width)))
        right = max(0, int(np.ceil((energies.max()+.06-ref[-1])/width)))
        edges = ref[0] + np.arange(left,len(ref)+right)*width
    edges = np.linspace(edges[0], edges[-1], 4*(len(edges)-1)+1)
    centers = (edges[1:]+edges[:-1])/2
    x = np.linspace(opt-.2,opt+.2,1001)
    curves = {'energy_eV':x}
    bins = {'center_eV':centers}
    for method,v in samples.items():
        activity = np.exp(-abs(v-opt)/(8.617333262145e-5*meta['activity_temperature_K']))
        bins[method] = np.histogram(v,bins=edges,weights=activity)[0]/len(v)
        np.testing.assert_allclose(bins[method].sum(), meta['activities'][method],rtol=1e-7)
        smooth = gaussian_filter1d(bins[method],sigma=2,mode='reflect')
        curves[method] = PchipInterpolator(centers,smooth,extrapolate=False)(x)
    for name,table in [('activity',curves),('contributions',bins)]:
        pd.DataFrame(table).to_csv(data/f'{tag}_{name}.csv',index=False)
