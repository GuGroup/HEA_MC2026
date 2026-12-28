from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator,FuncFormatter
p=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.right':True,'axes.spines.top':True,'pdf.fonttype':42})
settings=[('baseline','Baseline',10000,100000,1000),('warmup','Double warm-up',20000,100000,1000),('slow','Half cooling rate',10000,200000,1000),('large','Larger slab',10000,100000,2250)]
fig,axs=plt.subplots(2,2,figsize=(10.4,7),sharey=True)
import pandas as pd
out = p/'outputs'
out.mkdir(exist_ok=True)
data = pd.read_csv(p/'data/mc_energy_data.csv')
for ax,(case,title,w,c,n) in zip(axs.flat,settings):
    records=data[data.condition==case]
    series=records.pivot(index='mc_step',columns='slab',values='total_energy_eV')
    x=series.index.to_numpy()
    np.testing.assert_array_equal(x,np.arange(0,w+c+1,500))
    np.testing.assert_array_equal(series.columns,np.arange(1,21))
    np.testing.assert_allclose(records.total_energy_eV/n,records.energy_eV_per_metal_atom)
    es=series.values.T/n
    if not np.isfinite(es).all():
        raise ValueError(case)
    mean=es.mean(axis=0)
    ax.axvspan(0,w,color='#f5e9d0',lw=0)
    ax.axvline(w,color='#ac8642',lw=1,ls='--')
    ax.plot(x,np.array(es).T,color='#6499ae',lw=.52,alpha=.29)
    ax.plot(x,mean,color='#12485e',lw=2)
    ax.set_title(title,loc='left',fontweight='bold',pad=8)
    ax.set_xlim(0,w+c)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e5e8e9')
    ax.xaxis.set_major_locator(MultipleLocator(50000 if c>100000 else 25000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: '0' if v==0 else f'{v/1000:g}k'))
for ax in axs[:,0]: ax.set_ylabel('CE energy (eV / metal atom)')
for ax in axs[1]: ax.set_xlabel('Cumulative MC steps')
fig.subplots_adjust(top=.93,bottom=.1,left=.1,right=.98,wspace=.14,hspace=.38)
axs[0,0].legend(handles=[Line2D([],[],color='#85adbe',label='Individual slabs'),Line2D([],[],color='#12485e',lw=2,label='20-slab mean'),Line2D([],[],color='#ac8642',ls='--',label='End of warm-up')],loc='upper right',bbox_to_anchor=(.985,.855),frameon=False,fontsize=9)
for ext in ['png','pdf']:
    fig.savefig(out/('Fig_S21.'+ext),dpi=300)
