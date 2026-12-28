"""Fixed-temperature, paired CEMC histograms for Fig. S8."""
from pathlib import Path
import sys
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib.font_manager import findfont, FontProperties
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from PIL import Image, ImageFont, ImageDraw
import hist_study1, hist_pt, hist_fe

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent/'analysis'))
from selection_core import kde_assign
from temperature import scores, METRICS

out = folder/'outputs'
out.mkdir(exist_ok=True)
refs = json.loads((folder/'data/representatives.json').read_text())
images = []
for i, key in enumerate(['Pt_Study1','Pt_ML4','Fe_fcc100_hollow']):
    data = scores(key)
    dest = out/key
    dest.mkdir(exist_ok=True)
    points = []
    for temp in [2000,300]:
        df = data.loc[temp].reset_index()
        if i == 0:
            xyz = df[METRICS].to_numpy().T
            density = gaussian_kde(xyz)(xyz)
            trial = df.loc[np.where(xyz[0]>0,density,-1).argmax(),'trial']
            df = hist_study1.assign_histogram_kde_probability(df)
        else:
            df, _, selected, _ = kde_assign(df, require_positive_tau=i==1)
            trial = selected.trial
        if trial != refs[key][str(temp)]:
            raise ValueError(f'Unexpected representative trial for {key}, {temp} K: {trial}')
        points.append(df)
    render = [hist_study1.render, hist_pt.render, hist_fe.render][i]
    render(*points, refs[key], dest)
    with Image.open(dest/'histogram.png') as img:
        images.append(img.convert('RGB'))
width = 2400
rows = [im.resize((width,round(im.height*width/im.width)),Image.Resampling.LANCZOS) for im in images]
canvas = Image.new('RGB',(width+110,sum(im.height for im in rows)),'white')
draw = ImageDraw.Draw(canvas)
font = ImageFont.truetype(findfont(FontProperties(family='DejaVu Sans',weight='bold')),80)
y = 0
for letter,im in zip('abc',rows):
    canvas.paste(im,(110,y))
    draw.text((0,y),f'({letter})',font=font,fill='black')
    y += im.height
canvas.save(out/'Fig_S8.png',dpi=(300,300))
canvas.save(out/'Fig_S8.pdf',resolution=300)
