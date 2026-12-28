"""Paired CEMC improvements. Best is the archived joint choice per trial."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['tau', 'mse', 'crps']
TEMPS = list(range(2000, 299, -100))
CASES = json.loads((ROOT/'Table_1/data/provenance.json').read_text())['datasets']


def scores(key):
    path = ROOT/'analysis_data'/key/'cemc_all_temperatures.csv.gz'
    if key == 'Pt_Study1':
        path = ROOT/'workflows/PtPdRhRuIr_fcc111/Study1/scores/crps_selection_activity_log/crps_by_trial_temperature.csv'
    data = pd.read_csv(path, float_precision='round_trip')
    data = data.set_index(['temperature', 'trial']).sort_index()
    expected = pd.MultiIndex.from_product([TEMPS[::-1], range(10000)])
    if not data.index.equals(expected) or not np.isfinite(data[METRICS]).all().all():
        raise ValueError(f'Invalid trial grid for {key}')
    return data


def baseline(case):
    path = ROOT/'Table_1/data'/case['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
        raise ValueError(f'Changed scores in {path}')
    pair = pd.read_csv(path, float_precision='round_trip').set_index('trial').sort_index()
    if not pair.index.equals(pd.RangeIndex(10000)):
        raise ValueError('Expected trial IDs 0 through 9999')
    data = scores(case['id'])
    best = pair[['cemc_'+m for m in METRICS]].to_numpy()
    keys = pd.MultiIndex.from_arrays([pair.cemc_temperature_K, pair.index])
    np.testing.assert_allclose(data.loc[keys, METRICS], best, atol=1e-12, rtol=1e-10)
    homo = pair[['homogeneous_'+m for m in METRICS]].to_numpy()
    if not np.isfinite(homo).all():
        raise ValueError('Non-finite homogeneous score')
    for t in [*TEMPS, 'Best']:
        c = best if t == 'Best' else data.loc[t, METRICS].to_numpy()
        yield ((c - homo) * [1, -1, -1] > 0).sum(axis=0)


def sensitivity(key):
    folder = ROOT/'Table_S10/data'
    if key == 'Pt_Study1':
        df = pd.read_csv(folder/'temperature_probabilities_sigma_increase.csv')
        if not df.n_trials.eq(10000).all() or df.condition.iloc[-1] != 'Best':
            raise ValueError('Study 1 sensitivity inputs')
        columns = ['n_delta_'+m+'_gt_0' for m in METRICS]
        return df.set_index('temperature_K')[columns].loc[TEMPS].values.tolist() + [df[columns].iloc[-1].tolist()]
    name = key.removeprefix('Pt_').removeprefix('Fe_fcc')
    fixed = pd.read_csv(folder/'fixed'/f'{name}.csv').set_index('temperature_K')
    selected = pd.read_csv(folder/'selected'/f'{name}.csv').set_index('temperature')
    counts = fixed.loc[TEMPS, ['n_tau', 'n_MSE', 'n_CRPS']]
    if not fixed.n_trials.eq(10000).all():
        raise ValueError(name)
    np.testing.assert_array_equal(counts.loc[[2000,300]], selected.loc[['2000','300'], METRICS])
    return counts.values.tolist() + [selected.loc['Best', METRICS].tolist()]


def probabilities(increased=False):
    rows = []
    for case in CASES:
        counts = sensitivity(case['id']) if increased else baseline(case)
        for t, values in zip([*TEMPS, 'Best'], counts, strict=True):
            rows.append([case['dataset'], str(t), *values])
    df = pd.DataFrame(rows, columns=['dataset','temperature',*METRICS])
    if not df[METRICS].isin(range(10001)).all().all():
        raise ValueError('Invalid trial count')
    df[METRICS] = df[METRICS] / 10000
    return df
