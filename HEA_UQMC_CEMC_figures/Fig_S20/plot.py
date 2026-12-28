"""Parity of energies at composition-weighted lattice constants."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root/'outputs'
out.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12,6), layout='constrained')
report = {}
for ax,letter,source,kind,xcol,ycol,groups,expected in [
    (axes[0],'a','formation','type','DFT_eV_atom','CE_eV_atom',{'Bulk':50,'Slab':50},['6.27','10.48','0.9934']),
    (axes[1],'b','adsorption','adsorbate','DFT_eV','prediction_eV',{'H':17,'OH':30},['0.070','0.084','0.969'])]:
    df = pd.read_csv(root/'data'/f'{source}.csv')
    if df[kind].value_counts().to_dict() != groups:
        raise ValueError(source)
    x,y = df[xcol], df[ycol]
    err = y-x
    mae,rmse,r2 = err.abs().mean(), np.sqrt((err**2).mean()), 1-(err**2).sum()/((x-x.mean())**2).sum()
    report[source] = dict(n=len(df),MAE=float(mae),RMSE=float(rmse),R2=float(r2))
    formation = source=='formation'
    unit = 'meV/atom' if formation else 'eV'
    displayed = [f'{mae*1000:.2f}',f'{rmse*1000:.2f}',f'{r2:.4f}'] if formation else [f'{v:.3f}' for v in (mae,rmse,r2)]
    if displayed != expected:
        raise ValueError(displayed)
    for group,color in zip(groups,['#2674aa','#e47314']):
        part = df[df[kind]==group]
        ax.scatter(part[xcol],part[ycol],c=color,edgecolor='white',lw=.45,
                   label=group if formation else f'{group} (n = {len(part)})',
                   marker='^' if group=='OH' else 'o',s=42)
    pad = .035 if formation else .12
    limits = [min(x.min(),y.min())-pad,max(x.max(),y.max())+pad]
    ax.plot(limits,limits,'--',color='.5',lw=1,zorder=0)
    ax.set(aspect='equal',xlim=limits,ylim=limits,
           xlabel='DFT-calculated formation energy (eV/atom)' if formation else 'DFT adsorption energy (eV)',
           ylabel='CE-predicted formation energy (eV/atom)' if formation else 'Linear-model adsorption energy (eV)')
    ax.text(.04,.96,f'n = {len(df)}\nMAE = {displayed[0]} {unit}\nRMSE = {displayed[1]} {unit}\n$R^2$ = {displayed[2]}',
            transform=ax.transAxes,va='top')
    ax.set_title(f'({letter})',weight='bold',loc='left')
    ax.legend(frameon=False,loc='lower right')
(out/'metrics.json').write_text(json.dumps(report,indent=2))
for ext in ['png','pdf']:
    fig.savefig(out/f'Fig_S20.{ext}',dpi=300)
