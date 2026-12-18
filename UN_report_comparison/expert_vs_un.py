#!/usr/bin/env python3
"""Does UN expert opinion line up with measured prevalence changes? (correlation version, same design as reddit_vs_un.py)

Unit: one UN survey pair (same drug, country, method; survey year A -> B), 115 pairs (modelling_data.csv).
Measured change : log_change_per_year (log change in survey prevalence per year).
Expert signals  : exp_trend_drug   expert trend score for the drug, averaged over the years between A and B (-2 large decrease ... +2 large increase)
                  exp_trend_group  same, for the drug group
                  exp_trend_any    expert trend for 'any drug'
                  exp_trend_youth  expert trend 18-24
                  rank_rise        -(change in normalised expert prevalence rank); positive = drug moved up the expert ranking
Level check     : expert rank (exp_rank_B, 0 = most prevalent) vs log prevalence B (expected negative).
Statistic       : Spearman rho. Inference: country-cluster bootstrap CI; permutation p shuffling the expert signal within drug.

Usage: run from UN_report_comparison/ (defaults: repo = parent folder, out = ./expert_un_results),
       or python expert_vs_un.py --repo <repo root> --out <dir>
"""
import argparse, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, binomtest

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--repo', default=str(HERE.parent)); ap.add_argument('--out', default=str(HERE / 'expert_un_results'))
ap.add_argument('--perms', type=int, default=5000); ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--seed', type=int, default=7)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed)

d = pd.read_csv(f'{a.repo}/UN_report_comparison/outputs/modelling_data.csv')
d['rank_rise'] = -d.exp_rank_change
d['log_prev_B'] = np.log(d.prev_B + 0.01)
REDDIT_MATCHED = ['Opioids', 'Opiates', 'Prescription opioids', 'Amphetamines', 'Prescription Stimulants', 'Tranquillizers and sedatives']

def rho(x, y):
    return float(spearmanr(x, y)[0]) if len(x) >= 4 and x.nunique() > 1 and y.nunique() > 1 else np.nan

def analyse(df, x, y='log_change_per_year', expected_sign=1):
    df = df.dropna(subset=[x, y]).reset_index(drop=True); n = len(df)
    out = dict(n=n, n_countries=df.country.nunique())
    r = rho(df[x], df[y]); out['rho'] = r
    if np.isnan(r): return {**out, 'ci_lo': np.nan, 'ci_hi': np.nan, 'perm_p': np.nan, 'sign_acc': np.nan, 'n_nonstable': 0}
    cs = df.country.unique(); g = {c: df[df.country == c] for c in cs}
    bs = [rho(*(lambda s: (s[x], s[y]))(pd.concat([g[c] for c in rng.choice(cs, len(cs))]))) for _ in range(a.boot)]
    cnt = 0; xv = df[x].to_numpy(); idx = df.groupby('drug').indices
    for _ in range(a.perms):
        xp = xv.copy()
        for ix in idx.values(): xp[ix] = rng.permutation(xv[ix])
        cnt += abs(spearmanr(xp, df[y])[0]) >= abs(r) - 1e-12
    out.update(ci_lo=float(np.nanpercentile(bs, 2.5)), ci_hi=float(np.nanpercentile(bs, 97.5)), perm_p=(cnt + 1) / (a.perms + 1))
    if y == 'log_change_per_year':
        nz = df[(df.direction_3class != 0) & (df[x] != 0)]
        out['n_nonstable'] = len(nz)
        out['sign_acc'] = float((np.sign(nz[x]) == nz.direction_3class).mean()) if len(nz) else np.nan
        out['sign_p'] = float(binomtest(int((np.sign(nz[x]) == nz.direction_3class).sum()), len(nz), 0.5).pvalue) if len(nz) else np.nan
    return out

rows = []
def run(label, df, x, **kw):
    r = analyse(df, x, **kw); r['analysis'] = label; r['signal'] = x; rows.append(r)

# main: each expert signal vs measured change, all pairs
for x in ['exp_trend_drug', 'exp_trend_group', 'exp_trend_any', 'exp_trend_youth', 'rank_rise']:
    run('ALL pairs', d, x)
# main signal by drug and by subset
for drug, g in d.groupby('drug'):
    if len(g) >= 10: run(f'  drug: {drug}', g, 'exp_trend_drug')
run('  only drugs with a Reddit class', d[d.drug.isin(REDDIT_MATCHED)], 'exp_trend_drug')
run('  without age-group changes', d[~d.age_changed.astype(bool)], 'exp_trend_drug')
run('  English-speaking (US, UK, NZ)', d[d.country.isin(['United States of America', 'United Kingdom (England and Wales)', 'New Zealand'])], 'exp_trend_drug')
run('  expert covers both years', d[d.exp_years_covered >= 2], 'exp_trend_drug')
# level check
run('LEVEL: expert rank vs log prevalence B', d, 'exp_rank_B', y='log_prev_B')

res = pd.DataFrame(rows)[['analysis', 'signal', 'n', 'n_countries', 'rho', 'ci_lo', 'ci_hi', 'perm_p', 'sign_acc', 'sign_p', 'n_nonstable']]
res.to_csv(f'{a.out}/expert_vs_un_results.csv', index=False)
d[['drug', 'region', 'country', 'year_A', 'year_B', 'log_change_per_year', 'direction_3class', 'exp_trend_drug', 'exp_trend_group', 'exp_trend_any', 'exp_trend_youth', 'rank_rise', 'exp_rank_B', 'log_prev_B']].to_csv(f'{a.out}/pairs_expert.csv', index=False)
print(res.round(3).to_string())
