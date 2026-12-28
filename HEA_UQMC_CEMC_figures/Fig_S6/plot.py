from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent/'analysis'))
from temperature import probabilities, TEMPS, METRICS

out = folder/'outputs'
out.mkdir(exist_ok=True)
df = probabilities(increased=False)
df.to_csv(out/'temperature_probabilities.csv', index=False)
fig, axes = plt.subplots(4,3,figsize=(15,19),layout='constrained')
groups = list(df.groupby('dataset',sort=False))
for i,(ax,(name,group)) in enumerate(zip(axes.flat,groups[1:]+groups[:1],strict=True)):
    ax.axhline(.5,ls=':',color='.45',lw=1)
    ax.axvline(220,color='.8',lw=.7)
    for m,c,s,label in zip(METRICS,['#0072B2','#D55E00','#00875E'],'os^',
                           [r'$\Delta\tau_b$',r'$\Delta$MSE',r'$\Delta$CRPS']):
        ax.plot(TEMPS,group[m].iloc[:-1],marker=s,ms=3,color=c,label=label)
        ax.scatter(110,group[m].iloc[-1],color=c,marker=s)
    ax.set_title(f'({chr(97+i)})  {name}',loc='left',weight='bold')
    ax.set(xlim=(2060,0),ylim=(.1,.8),xlabel='CEMC temperature (K)',ylabel=r'$P(\Delta>0)$')
    ax.set_xticks([2000,1700,1400,1100,800,500,300,110],['2000','1700','1400','1100','800','500','300','Best'])
    ax.set_yticks(np.arange(1,9)/10)
    ax.legend(ncol=3,frameon=False,fontsize=9,loc='upper center')
for ext in ['png','pdf']:
    fig.savefig(out/f'{folder.name}.{ext}',dpi=240)
