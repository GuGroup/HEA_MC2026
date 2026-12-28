"""Non-equiatomic OH and H distributions for the ten compositions in Figure S18."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root/'outputs'
out.mkdir(exist_ok=True)
methods = ['Homogeneous','CEMC','CEMC + layer shuffled']
fig,axes = plt.subplots(10,3,figsize=(13,34),layout='constrained')
for j,(tag,file,energy,density,elements,site,opt) in enumerate([
    ('OH','oh_distributions','energy_eV','density_per_eV',['Ir','Pd','Pt','Rh','Ru'],'fcc(111) top',1.1),
    ('H','deltaG_distributions','deltaG_eV','density',['Fe','Co','Ni','Pd','Pt'],'fcc(100) hollow',0)]):
    curves = pd.read_csv(root/'data'/f'{tag}_{file}.csv')
    activities = pd.read_csv(root/'data'/f'{tag}_activity_summary.csv').set_index('composition')
    for i,rich in enumerate(elements):
        row = i+5*j
        formula = ''.join(rf'$\mathrm{{{e}}}_{{{0.4 if e==rich else 0.15}}}$' for e in elements)
        key = rich if not j else '_'.join(e+('40' if e==rich else '15') for e in elements)
        selected = curves[curves.composition==key]
        for col,method in enumerate(methods):
            ax = axes[row,col]
            data = selected[selected.method==method]
            colors = ['#2ca02c','#e5b600','#1f77b4','#ff9900','#e31a1c'] if not j else ['#e31a1c','#ff9900','#2ca02c','#e5b600','#1f77b4']
            for e,color in zip(elements,colors):
                d = data[data.element==e].sort_values(energy)
                if d.empty or not d[energy].is_unique:
                    raise ValueError((key,method,e))
                ax.plot(d[energy],d[density],label=e,color=color,lw=1.65)
            ax.axvline(opt,ls='--',color='.2',lw=1)
            ax.set_xlim(selected[energy].min(),selected[energy].max())
            ax.set_ylim(-.04*selected[density].max(),1.1*selected[density].max())
            ax.set_xlabel(r'$\Delta E_{\rm OH}$ (eV)' if not j else r'$\Delta G_{\rm H}$ (eV)')
            ax.set_title(f'{method}    Activity = {activities.loc[key,method]:.2g}',fontsize=10)
            if col==0:
                ax.set_ylabel('Probability density')
                ax.text(0,1.21,f'({chr(97+row)})   {site}    {formula}',transform=ax.transAxes,weight='bold')
                ax.legend(ncol=2,frameon=False,fontsize=8,loc='upper left')
            else:
                ax.tick_params(labelleft=False)
for ext in ['png','pdf']:
    fig.savefig(out/f'Fig_S18.{ext}',dpi=240)
