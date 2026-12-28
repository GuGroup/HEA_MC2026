"""Reproduce a revised table and compare displayed cells with the Word reference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from temperature import probabilities, METRICS


def run(folder):
    tag = folder.name.split('_')[1]
    out = folder/'outputs'
    out.mkdir(exist_ok=True)
    name = 'table'+tag
    ref = json.loads((folder/'manuscript_reference.json').read_text())
    if tag == 'S12':
        data = pd.read_csv(folder/'data/per_snapshot.csv')
        order = ['baseline','warmup','slow','large']
        grid = pd.MultiIndex.from_product([order, range(1,21), [*range(2000,299,-100),298]])
        values = data.set_index(['condition','slab','temperature']).activity
        if len(values) != len(grid) or not np.isfinite(values.reindex(grid)).all():
            raise ValueError('Expected four complete 20-slab ensembles')
        slabs = values.groupby(level=[0,1]).mean()
        slabs.to_csv(out/'per_slab.csv')
        means = slabs.groupby(level=0).mean().loc[order]
        changes = (means/means.iloc[0]-1)*100
        raw = pd.DataFrame({'activity':means,'change_percent':changes})
        formatted = pd.DataFrame([[label, f'{v:.5f}', '-' if i==0 else f'{delta:+.2f} %']
            for i,(label,v,delta) in enumerate(zip(['Baseline protocol','Warm-up 20,000 steps',
            'Cooling 200,000 steps','15×15 slab size'],means,changes))], columns=ref[0])
        expected = ref[1:]
    else:
        df = probabilities(tag=='S10')
        df.to_csv(out/'temperature_probabilities.csv', index=False)
        cols = ['2000','300','Best']
        raw = df.pivot(index='dataset',columns='temperature',values=METRICS)
        raw = raw.loc[df.dataset.unique(), pd.MultiIndex.from_product([METRICS,cols])]
        raw.columns = [f'P(Δ{m} > 0) {t}' for m in ['τb','MSE','CRPS'] for t in ['2000 K','300 K','Best']]
        raw.loc['Average'] = raw.mean()
        formatted = raw.apply(lambda col: col.map(lambda x: f'{x:.2f}')).reset_index()
        expected = ref[2:]
    raw.to_csv(out/(name+'_full_precision.csv'))
    formatted.to_csv(out/(name+'.csv'), index=False)
    formatted.to_html(out/(name+'.html'), index=False, border=1, encoding='utf-8')
    lines = [formatted.columns, ['---']*len(formatted.columns), *formatted.values]
    (out/(name+'.md')).write_text(''.join('| '+' | '.join(row)+' |\n' for row in lines),encoding='utf-8')
    errors = []
    for row, target in zip(formatted.values, expected, strict=True):
        for field, a, b in zip(formatted.columns, row, target, strict=True):
            if a != b:
                errors.append([row[0],field,a,b])
    report = dict(table=tag, rows=len(formatted), mismatches=errors)
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    print(report)
    if errors:
        raise ValueError('Table differs from manuscript. See validation.json')
