#!/usr/bin/env python3
"""Do trend changes measured on Reddit (r/Drugs, RoBERTa curves) move with trend changes in UN survey prevalence?

For each UN pair (same drug, country, survey method; survey year A -> B) we compute the change in the
Reddit share of the matching drug class between the same two time windows, and compare.

  Reddit change per year = ln(share_B / share_A) / (year_B - year_A)       share_X = mean monthly share in [year_X, year_X+1)
  UN change per year     = log_change_per_year (already in modelling_data.csv)

Usage: just run it from UN_report_comparison/ (defaults: repo = parent folder, out = ./reddit_un_results),
       or python reddit_vs_un.py --repo <repo root> --out <dir>
"""
import argparse, json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr

ap = argparse.ArgumentParser(); HERE = Path(__file__).resolve().parent
ap.add_argument('--repo', default=str(HERE.parent), help='repo root (default: parent of the folder this script is in)')
ap.add_argument('--out', default=str(HERE / 'reddit_un_results'), help='output folder (created if missing)')
ap.add_argument('--perms', type=int, default=5000); ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--seed', type=int, default=7)
a = ap.parse_args(); REPO = a.repo; OUT = a.out; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(a.seed)
CLASSES = ['benzos', 'ketamine', 'kratom', 'lsd', 'opioids', 'stimulants']

# ---------------------------------------------------------------- Reddit curves (rebuilt from the prediction files)
def curves(pred_path, tau):
    d = pd.read_parquet(pred_path)
    P = d[[f'prob_{c}' for c in CLASSES]].to_numpy(); conf = P.max(1); lab = np.array(CLASSES)[P.argmax(1)]
    n = d.groupby('month').size()
    out = {}
    for c in CLASSES:
        k = d.assign(hit=(lab == c) & (conf >= tau)).groupby('month').hit.sum()
        out[c] = (k / n)
    return pd.DataFrame(out)  # index month, columns class

pred = {'roberta': f'{REPO}/outputs/predictions/pred_drugs_random_text.parquet',
        'roberta_masked': f'{REPO}/outputs/predictions/pred_drugs_random_text_masked.parquet'}
TAUS = [0.5, 0.7, 0.9]
CUR = {(m, t): curves(p, t) for m, p in pred.items() for t in TAUS}
# keyword curves come from the committed file (share of posts with >=1 lexicon term)
tc = pd.read_csv(f'{REPO}/outputs/trend_curves.csv')
kw = tc[tc.method == 'keyword'].pivot(index='month', columns='class', values='share')
for t in TAUS: CUR[('keyword', t)] = kw
# relative curves: share among the posts assigned to any class (removes the common up/down drift of all classes)
for (m, t), df in list(CUR.items()):
    CUR[(m + '_rel', t)] = df[['benzos', 'opioids', 'stimulants', 'ketamine', 'kratom', 'lsd']].div(df[CLASSES].sum(axis=1), axis=0)
# which tau reproduces the committed curves?
chk = {}
for t in TAUS:
    for m in pred:
        ref = tc[tc.method == m].pivot(index='month', columns='class', values='share')
        chk[f'{m}@{t}'] = float(np.abs(CUR[(m, t)].reindex(ref.index)[ref.columns] - ref).to_numpy().max())
print('max abs diff vs committed trend_curves.csv:', {k: round(v, 5) for k, v in chk.items()})
TAU_MAIN = min(TAUS, key=lambda t: chk[f'roberta@{t}'])
print('main tau (matches committed curves):', TAU_MAIN)

def tmid(m): y, mo = m.split('-'); return int(y) + (int(mo) - 0.5) / 12
def window_share(df, cls, y0):
    mons = [m for m in df.index if y0 <= tmid(m) < y0 + 1]
    if len(mons) < 11: return np.nan
    return float(df.loc[mons, cls].mean())

# ---------------------------------------------------------------- UN pairs
un = pd.read_csv(f'{REPO}/UN_report_comparison/outputs/modelling_data.csv')
MAP = {'Opioids': 'opioids', 'Opiates': 'opioids', 'Prescription opioids': 'opioids',
       'Amphetamines': 'stimulants', 'Prescription Stimulants': 'stimulants',
       'Tranquillizers and sedatives': 'benzos'}
STRICT = {'Opioids': 'opioids', 'Amphetamines': 'stimulants', 'Tranquillizers and sedatives': 'benzos'}
CONTROL = ['Cannabis', 'Cocaine', 'Ecstasy']  # no matching Reddit class
un['window'] = un.year_A.astype(str) + '>' + un.year_B.astype(str)

def reddit_change(cls, yA, yB, method, tau):
    df = CUR[(method, tau)]; sA = window_share(df, cls, yA); sB = window_share(df, cls, yB)
    if not (sA > 0 and sB > 0): return np.nan
    return float(np.log(sB / sA) / (yB - yA))

def build(map_, method='roberta', tau=None, countries=None, drugs=None):
    tau = TAU_MAIN if tau is None else tau
    d = un[un.drug.isin(map_)].copy() if drugs is None else un[un.drug.isin(drugs)].copy()
    if countries is not None: d = d[d.country.isin(countries)]
    d['cls'] = d.drug.map(map_)
    d['reddit'] = [reddit_change(c, A, B, method, tau) for c, A, B in zip(d.cls, d.year_A, d.year_B)]
    return d.dropna(subset=['reddit', 'log_change_per_year']).reset_index(drop=True)

def stats(d):
    if len(d) < 4 or d.reddit.nunique() < 2: return dict(n=len(d), rho=np.nan, r=np.nan)
    return dict(n=len(d), rho=float(spearmanr(d.reddit, d.log_change_per_year)[0]), r=float(pearsonr(d.reddit, d.log_change_per_year)[0]))

def inference(d, nperm=None, nboot=None):
    """country-cluster bootstrap CI for rho; permutation p: shuffle Reddit values across windows within class."""
    nperm = nperm or a.perms; nboot = nboot or a.boot
    s = stats(d)
    if np.isnan(s['rho']): return {**s, 'ci_lo': np.nan, 'ci_hi': np.nan, 'perm_p': np.nan, 'sign_acc': np.nan}
    cs = d.country.unique(); groups = {c: d[d.country == c] for c in cs}; bs = []
    for _ in range(nboot):
        samp = pd.concat([groups[c] for c in rng.choice(cs, len(cs))]); bs.append(stats(samp)['rho'])
    # permutation: Reddit value is a function of (class, window); permute the windows within class
    keys = d.groupby(['cls', 'window']).reddit.first().reset_index(); obs = abs(s['rho']); cnt = 0
    for _ in range(nperm):
        perm = keys.copy(); perm['reddit'] = perm.groupby('cls').reddit.transform(lambda x: rng.permutation(x.to_numpy()))
        dd = d.drop(columns='reddit').merge(perm[['cls', 'window', 'reddit']], on=['cls', 'window'])
        r = spearmanr(dd.reddit, dd.log_change_per_year)[0]
        cnt += (abs(r) >= obs - 1e-12)
    nz = d[d.direction_3class != 0]
    sign = float((np.sign(nz.reddit) == nz.direction_3class).mean()) if len(nz) else np.nan
    return {**s, 'ci_lo': float(np.nanpercentile(bs, 2.5)), 'ci_hi': float(np.nanpercentile(bs, 97.5)), 'perm_p': (cnt + 1) / (nperm + 1),
            'sign_acc': sign, 'n_nonstable': len(nz), 'n_windows': int(keys.shape[0])}

rows = []
def run(label, d, **kw):
    r = inference(d, **kw); r['analysis'] = label; rows.append(r); return r

# ---- main
main = build(MAP)
main.to_csv(f'{OUT}/pairs_main.csv', index=False)
run('MAIN  all countries, roberta, tau=%.1f' % TAU_MAIN, main)
# per class
for c in ['opioids', 'stimulants', 'benzos']: run(f'  class: {c}', main[main.cls == c])
# methods and tau
for m in ['roberta_masked', 'keyword', 'roberta_rel', 'roberta_masked_rel', 'keyword_rel']: run(f'  method: {m}', build(MAP, method=m))
for t in TAUS:
    if t != TAU_MAIN: run(f'  tau={t}', build(MAP, tau=t))
# mapping
run('  strict mapping (3 UN drugs only)', build(STRICT))
run('  include cocaine as stimulant', build({**MAP, 'Cocaine': 'stimulants'}))
# country subsets
run('  English-speaking (US, UK, NZ)', build(MAP, countries=['United States of America', 'United Kingdom (England and Wales)', 'New Zealand']))
run('  US only', build(MAP, countries=['United States of America']))
run('  without age-group changes', build(MAP)[lambda x: ~x.age_changed.astype(bool)])
# ---- negative controls: UN drugs with no Reddit class, and Reddit classes that do not match
ctrl = []
for ud in CONTROL + list(MAP):
    for rc in ['opioids', 'stimulants', 'benzos']:
        d = build({ud: rc}); s = stats(d); s.update(un_drug=ud, reddit_class=rc, matched=(MAP.get(ud) == rc)); ctrl.append(s)
ctrl = pd.DataFrame(ctrl); ctrl.to_csv(f'{OUT}/control_matrix.csv', index=False)
res = pd.DataFrame(rows)[['analysis', 'n', 'n_windows', 'rho', 'ci_lo', 'ci_hi', 'perm_p', 'r', 'sign_acc', 'n_nonstable']]
res.to_csv(f'{OUT}/reddit_vs_un_results.csv', index=False)

# ---- window-level aggregate (n = class x window)
agg = main.groupby(['cls', 'window']).agg(un_mean=('log_change_per_year', 'mean'), un_median=('log_change_per_year', 'median'), reddit=('reddit', 'first'), n_pairs=('country', 'size')).reset_index()
agg.to_csv(f'{OUT}/window_level.csv', index=False)
agg_s = dict(n=len(agg), rho=float(spearmanr(agg.reddit, agg.un_median)[0]), r=float(pearsonr(agg.reddit, agg.un_median)[0]))
# ---- per-class direction table: Reddit up/down per window vs UN median
print(res.round(3).to_string()); print('\nwindow-level (median UN change):', agg_s)
print('\ncontrol matrix (rho):'); print(ctrl.pivot(index='un_drug', columns='reddit_class', values='rho').round(2).to_string())
json.dump({'tau_main': TAU_MAIN, 'diff_vs_committed': chk, 'window_level': agg_s}, open(f'{OUT}/run_info.json', 'w'), indent=1)
