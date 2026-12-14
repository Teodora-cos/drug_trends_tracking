#!/usr/bin/env python3
"""
Can expert opinion predict measured drug-use prevalence and its trends?

Inputs (built earlier from UNODC World Drug Report tables):
  - Drug use prevalence trend changes 2021-2025.xlsx      (pairs of comparable surveys, tab "Trend changes")
  - Expert opinion - drug use trends 2021-2024 merged.xlsx  (table 2.1, tab "Trends")
  - Expert opinion - drug prevalence ranking 2021-2024 merged.xlsx (table 3.1, tab "Drug groups")

Targets (one row = one pair of surveys A -> B, same drug, country and method):
  direction : % change per year collapsed to 3 classes (decrease / stable / increase), stable = within +-band
  change    : log change per year  = ln((B+c)/(A+c)) / years
  level     : log prevalence B, modelled as the change from A: delta = ln(B+c) - ln(A+c); log B_hat = log A + delta_hat

Feature sets:
  baseline : drug, region, log prevalence A, years between
  expert   : baseline + expert trend opinions over the pair's window + expert prevalence ranking

Models:
  direction : regularised ordinal (cumulative-logit) regression, shallow gradient boosting
  change    : elastic net (tuned by inner grouped CV), shallow gradient boosting
  level     : elastic net, shallow gradient boosting
Preprocessing (one-hot, median imputation + missing indicators, scaling) is fitted inside each training fold.
Elastic net: alpha and l1_ratio tuned by inner 3-fold CV grouped by country, on the outer training fold.

Validation: repeated grouped k-fold, country = group.
Inference : gain (expert - baseline; for MAE baseline - expert, so positive = expert better),
            country cluster bootstrap CI, permutation test shuffling the expert features within drug.

Usage:
  python expert_prediction.py --data-dir . --out results [--repeats 20 --boot 1000 --perms 200 --jobs 2]
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV
from sklearn.base import RegressorMixin
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings('ignore')
C = 0.01  # zero-guard constant, percentage points (same as the trend-change file)

PREV_FILE = 'Drug use prevalence trend changes 2021-2025.xlsx'
TREND_FILE = 'Expert opinion - drug use trends 2021-2024 merged.xlsx'
RANK_FILE = 'Expert opinion - drug prevalence ranking 2021-2024 merged.xlsx'

# ----------------------------------------------------------------------------- mappings
COUNTRY_MAP = {'Netherlands (Kingdom of the)': 'Netherlands',
               'United Kingdom (England and Wales)': 'United Kingdom'}
OPI = 'Opioids, including opiates and synthetic opioids'
ATS = 'Amphetamine-type stimulants'
SED = 'Non-medical use of pharmaceutical sedatives and tranquillizers'
EXPERT_GROUP = {   # prevalence tab -> expert trend drug group
    'Cannabis': 'Cannabis-type drugs', 'Cocaine': 'Cocaine-type drugs', 'Amphetamines': ATS,
    'Ecstasy': '“Ecstasy”-type substances', 'Prescription Stimulants': ATS, 'Opioids': OPI,
    'Opiates': OPI, 'Prescription opioids': OPI, 'Tranquillizers and sedatives': SED}
EXPERT_DRUGS = {   # prevalence tab -> specific drugs in the expert trend table (fallback: group row)
    'Cannabis': ['Cannabis herb (marijuana)', 'Cannabis resin (hashish)'],
    'Cocaine': ['Cocaine hydrochloride', '“Crack” cocaine, freebase cocaine'],
    'Amphetamines': ['Amphetamine', 'Methamphetamine', 'Amphetamines (amphetamine/methamphetamine)'],
    'Ecstasy': ['MDMA'],
    'Prescription Stimulants': ['Non-medical use of pharmaceutical products containing amphetamine-type stimulants'],
    'Opioids': [OPI],
    'Opiates': ['Heroin', 'Opium', 'Opiates', 'Other opiates'],
    'Prescription opioids': ['Non-medical use of pharmaceutical opioids', 'Tramadol', 'Codeine', 'Other pharmaceutical opioids'],
    'Tranquillizers and sedatives': ['Benzodiazepines', 'Barbiturates', 'Other sedatives and tranquillizers', SED]}
RANK_GROUP = {k: v for k, v in EXPERT_GROUP.items()}
RANK_GROUP['Tranquillizers and sedatives'] = '(Non-medical use of) pharmaceutical sedatives and tranquillizers'
SCORE = {'Large decrease (>10%)': -2, 'Small decrease (5-10%)': -1, 'Stable situation (+-5%)': 0,
         'Small increase (5-10%)': 1, 'Large increase (>10%)': 2}

BASE_CAT = ['drug', 'region']
BASE_NUM = ['log_prev_A', 'years_between']
EXPERT_NUM = ['exp_trend_drug', 'exp_trend_group', 'exp_trend_any', 'exp_trend_youth',
              'exp_years_covered', 'exp_rank_B', 'exp_rank_change']


# ----------------------------------------------------------------------------- data
def load_data(data_dir):
    p = pd.read_excel(os.path.join(data_dir, PREV_FILE), sheet_name='Trend changes', header=3)
    t = pd.read_excel(os.path.join(data_dir, TREND_FILE), sheet_name='Trends', header=3)
    r = pd.read_excel(os.path.join(data_dir, RANK_FILE), sheet_name='Drug groups', header=3)

    d = pd.DataFrame({
        'drug': p['Drug'], 'region': p['Region'], 'country': p['Country'], 'method': p['Method'],
        'age_changed': p['Age group changed'].eq('Yes'),
        'year_A': p['Year A'], 'year_B': p['Year B'], 'years_between': p['Years between'],
        'prev_A': p['Prevalence A (%)'], 'prev_B': p['Prevalence B (%)']})
    # targets recomputed here from the raw prevalences (identical to the workbook formulas)
    d['log_prev_A'] = np.log(d.prev_A + C)
    d['delta'] = np.log(d.prev_B + C) - d['log_prev_A']
    d['log_change_per_year'] = d['delta'] / d['years_between']
    d['pct_per_year'] = np.exp(d['log_change_per_year']) - 1

    # expert trend scores
    t = t.copy()
    t['country'] = t['Country']
    for col in ['Overall trend', 'Trend: under 18', 'Trend: 18-24', 'Trend: 25+']:
        t[col] = t[col].map(SCORE)
    t['score'] = t['Overall trend'].fillna(t[['Trend: under 18', 'Trend: 18-24', 'Trend: 25+']].mean(axis=1))
    r = r.copy()
    r['n_ranked'] = r.groupby(['Country', 'Year'])['Rank'].transform('max')
    r['norm_rank'] = (r['Rank'] - 1) / (r['n_ranked'] - 1).replace(0, np.nan)   # 0 = most prevalent

    rows = []
    for _, x in d.iterrows():
        c = COUNTRY_MAP.get(x.country, x.country)
        window = list(range(int(np.floor(x.year_A)) + 1, int(np.floor(x.year_B)) + 1))
        tw = t[(t.country == c) & (t.Year.isin(window))]
        g = EXPERT_GROUP[x.drug]
        grp = tw[(tw['Drug group'] == g) & (tw['Drug'] == g)]
        spec = tw[(tw['Drug group'] == g) & (tw['Drug'].isin(EXPERT_DRUGS[x.drug]))]
        anyd = tw[tw['Drug group'] == 'Any drug']
        f = {}
        f['exp_trend_group'] = grp['score'].mean()
        f['exp_trend_drug'] = spec['score'].mean() if spec['score'].notna().any() else f['exp_trend_group']
        f['exp_trend_any'] = anyd['score'].mean()
        f['exp_trend_youth'] = grp['Trend: 18-24'].mean()
        f['exp_years_covered'] = pd.concat([grp, spec]).dropna(subset=['score'])['Year'].nunique()
        # ranking: nearest available year at or before B (else nearest), and at or before A
        rk = r[(r.Country == c) & (r['Drug group'] == RANK_GROUP[x.drug])]
        def rank_at(y):
            if rk.empty: return np.nan, None
            cand = rk[rk.Year <= y]
            row = cand.loc[cand.Year.idxmax()] if not cand.empty else rk.loc[(rk.Year - y).abs().idxmin()]
            return row['norm_rank'], row['Year']
        rB, yB = rank_at(int(np.floor(x.year_B)))
        rA, yA = rank_at(int(np.floor(x.year_A)))
        f['exp_rank_B'] = rB
        f['exp_rank_change'] = (rB - rA) if (yA is not None and yB is not None and yA != yB) else np.nan
        rows.append(f)
    d = pd.concat([d, pd.DataFrame(rows, index=d.index)], axis=1)
    return d


def direction_labels(pct, band, five=False, large=0.10):
    if not five:
        return np.where(pct > band, 1, np.where(pct < -band, -1, 0))
    out = np.zeros(len(pct), int)
    out[pct > band] = 1; out[pct > large] = 2
    out[pct < -band] = -1; out[pct < -large] = -2
    return out


# ----------------------------------------------------------------------------- models
class OrdinalLogit(ClassifierMixin, BaseEstimator):
    """Cumulative-logit (proportional odds) model with an L2 penalty on the slopes."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def _unpack(self, w, p):
        beta, t0, inc = w[:p], w[p], w[p + 1:]
        return beta, np.concatenate([[t0], t0 + np.cumsum(np.exp(inc))])

    def _probs(self, X, beta, theta):
        cum = 1 / (1 + np.exp(-(theta[None, :] - (X @ beta)[:, None])))
        cum = np.hstack([np.zeros((len(X), 1)), cum, np.ones((len(X), 1))])
        return np.clip(np.diff(cum, axis=1), 1e-12, 1)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        K, p = len(self.classes_), X.shape[1]
        if K == 1:
            self.coef_, self.theta_ = np.zeros(p), np.array([])
            return self
        def nll(w):
            beta, theta = self._unpack(w, p)
            pr = self._probs(X, beta, theta)
            return -np.log(pr[np.arange(len(yi)), yi]).sum() + 0.5 * self.alpha * beta @ beta
        cum = np.cumsum(np.bincount(yi, minlength=K))[:-1] / len(yi)
        t_init = np.log(np.clip(cum, 0.02, 0.98) / (1 - np.clip(cum, 0.02, 0.98)))
        w0 = np.concatenate([np.zeros(p), [t_init[0]], np.log(np.maximum(np.diff(t_init), 0.1))])
        res = minimize(nll, w0, method='L-BFGS-B')
        self.coef_, self.theta_ = self._unpack(res.x, p)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        if len(self.classes_) == 1: return np.ones((len(X), 1))
        return self._probs(X, self.coef_, self.theta_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def preprocessor(num):
    return ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), BASE_CAT),
        ('num', Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
                          ('sc', StandardScaler())]), num)])


class GroupedElasticNetCV(RegressorMixin, BaseEstimator):
    """Preprocessing fitted on the (outer) training fold, then elastic net with alpha and l1_ratio
    chosen by inner 3-fold cross-validation grouped by country."""
    def __init__(self, num=None):
        self.num = num

    def fit(self, X, y, groups=None):
        self.pre_ = preprocessor(self.num).fit(X)
        Xt = self.pre_.transform(X)
        n_g = len(np.unique(groups))
        cv = list(GroupKFold(n_splits=min(3, n_g)).split(Xt, groups=groups))
        self.m_ = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], alphas=np.logspace(-3, 1, 30), cv=cv,
                               max_iter=100000).fit(Xt, y)
        return self

    def predict(self, X):
        return self.m_.predict(self.pre_.transform(X))


def make_model(task, algo, num, seed):
    pre = preprocessor(num)
    if task == 'direction':
        if algo == 'linear':
            m = OrdinalLogit(alpha=1.0)
        else:
            m = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2,
                                           subsample=0.8, min_samples_leaf=5, random_state=seed)
        return Pipeline([('pre', pre), ('m', m)])
    if algo == 'linear':
        return GroupedElasticNetCV(num=num)
    return Pipeline([('pre', pre), ('m', GradientBoostingRegressor(
        loss='huber', n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8,
        min_samples_leaf=5, random_state=seed))])


TASKS = {'direction': ['linear', 'gb'], 'change': ['linear', 'gb'], 'level': ['linear', 'gb']}
ALGO_NAME = {('direction', 'linear'): 'Ordinal logistic', ('direction', 'gb'): 'Gradient boosting',
             ('change', 'linear'): 'Elastic net', ('change', 'gb'): 'Gradient boosting',
             ('level', 'linear'): 'Elastic net', ('level', 'gb'): 'Gradient boosting'}


def target(d, task, y_dir):
    return {'direction': y_dir, 'change': d['log_change_per_year'].values, 'level': d['delta'].values}[task]


def cv_once(d, y_dir, rep, seed, k, tasks, featsets, X_override=None):
    """Out-of-fold predictions for one repeat. Returns {(task, algo, featset): preds}."""
    X = d if X_override is None else X_override
    groups = d['country'].values
    out = {}
    gkf = GroupKFold(n_splits=k, shuffle=True, random_state=seed + rep)
    splits = list(gkf.split(X, groups=groups))
    for task in tasks:
        y = target(d, task, y_dir)
        for algo in TASKS[task]:
            for fs in featsets:
                num = BASE_NUM + (EXPERT_NUM if fs == 'expert' else [])
                cols = BASE_CAT + num
                pred = np.empty(len(d), dtype=float)
                for tr, te in splits:
                    m = make_model(task, algo, num, seed + rep)
                    if task != 'direction' and algo == 'linear':
                        m.fit(X.iloc[tr][cols], y[tr], groups=groups[tr])
                    else:
                        m.fit(X.iloc[tr][cols], y[tr])
                    pred[te] = m.predict(X.iloc[te][cols])
                out[(task, algo, fs)] = pred
    return out


def run_cv(d, y_dir, R, seed, k, tasks, featsets, jobs, X_override=None):
    res = Parallel(n_jobs=jobs)(delayed(cv_once)(d, y_dir, rep, seed, k, tasks, featsets, X_override)
                                for rep in range(R))
    return {key: np.vstack([r[key] for r in res]) for key in res[0]}


# ----------------------------------------------------------------------------- metrics (numpy, fast)
def bal_acc(y, p):
    cl = np.unique(y)
    return np.mean([np.mean(p[y == c] == c) for c in cl])

def macro_f1(y, p):
    cl = np.union1d(np.unique(y), np.unique(p)); f = []
    for c in cl:
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return np.mean(f)

def qwk(y, p, labels):
    k = len(labels); idx = {l: i for i, l in enumerate(labels)}
    yi = np.array([idx[v] for v in y]); pi = np.array([idx[int(v)] for v in p])
    O = np.zeros((k, k)); np.add.at(O, (yi, pi), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return np.nan if den == 0 else 1 - (W * O).sum() / den

def spearman(y, p):
    a, b = rankdata(y), rankdata(p)
    if a.std() == 0 or b.std() == 0: return np.nan
    return np.corrcoef(a, b)[0, 1]

def mae(y, p): return np.mean(np.abs(y - p))

def skill(y, p):  # level: y = true delta, p = predicted delta; persistence predicts delta = 0
    den = np.mean(np.abs(y))
    return np.nan if den == 0 else 1 - mae(y, p) / den

METRICS = {
    'direction': [('Balanced accuracy', 'hi'), ('Macro-F1', 'hi'), ('Weighted kappa (quadratic)', 'hi')],
    'change': [('MAE', 'lo'), ('Spearman', 'hi')],
    'level': [('Log-scale MAE', 'lo'), ('Skill vs persistence', 'hi')]}

def metric(task, name, y, p, labels):
    if task == 'direction':
        p = np.rint(p).astype(int)
        return {'Balanced accuracy': bal_acc, 'Macro-F1': macro_f1}.get(name, lambda a, b: qwk(a, b, labels))(y, p)
    if name in ('MAE', 'Log-scale MAE'): return mae(y, p)
    if name == 'Spearman': return spearman(y, p)
    return skill(y, p)

def gain(task, name, y, pb, pe, labels, direction):
    b, e = metric(task, name, y, pb, labels), metric(task, name, y, pe, labels)
    return b, e, (e - b) if direction == 'hi' else (b - e)


# ----------------------------------------------------------------------------- inference
def evaluate(d, y_dir, preds, labels, tasks, B, seed, subset=None, label=''):
    """Mean over repeats of baseline, expert and gain + country cluster bootstrap CI."""
    idx_all = np.arange(len(d)) if subset is None else np.where(subset)[0]
    countries = d['country'].values[idx_all]
    uc = np.unique(countries)
    by_c = {c: idx_all[countries == c] for c in uc}
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([by_c[c] for c in rng.choice(uc, len(uc), replace=True)]) for _ in range(B)]
    rows = []
    for task in tasks:
        y = target(d, task, y_dir)
        for algo in TASKS[task]:
            pb, pe = preds[(task, algo, 'baseline')], preds[(task, algo, 'expert')]
            for name, dr in METRICS[task]:
                vals = np.array([gain(task, name, y[idx_all], pb[r, idx_all], pe[r, idx_all], labels, dr)
                                 for r in range(pb.shape[0])], float)
                bg = []
                for bi in boots:
                    g = [gain(task, name, y[bi], pb[r, bi], pe[r, bi], labels, dr)[2] for r in range(pb.shape[0])]
                    bg.append(np.nanmean(g))
                bg = np.array(bg)
                rows.append(dict(subset=label, task=task, model=ALGO_NAME[(task, algo)], algo=algo, metric=name,
                                 better='higher' if dr == 'hi' else 'lower',
                                 baseline=np.nanmean(vals[:, 0]), expert=np.nanmean(vals[:, 1]),
                                 gain=np.nanmean(vals[:, 2]),
                                 ci_low=np.nanpercentile(bg, 2.5), ci_high=np.nanpercentile(bg, 97.5),
                                 n_pairs=len(idx_all), n_countries=len(uc)))
    return pd.DataFrame(rows)


def permute_within_drug(d, rng):
    X = d.copy()
    for _, ix in d.groupby('drug').groups.items():
        ix = np.array(list(ix)); perm = rng.permutation(ix)
        X.loc[ix, EXPERT_NUM] = d.loc[perm, EXPERT_NUM].values   # shuffle the expert block as a unit
    return X


def perm_one(d, y_dir, Rp, seed, k, i):
    Xp = permute_within_drug(d, np.random.default_rng(10_000 + i))
    return cv_once_multi(d, y_dir, Rp, seed, k, Xp)

def cv_once_multi(d, y_dir, Rp, seed, k, Xp):
    res = [cv_once(d, y_dir, rep, seed, k, list(TASKS), ['expert'], Xp) for rep in range(Rp)]
    return {key: np.vstack([r[key] for r in res]) for key in res[0]}


def importance(d, y_dir, R, seed, k, jobs):
    def one(rep):
        out = []
        groups = d['country'].values
        gkf = GroupKFold(n_splits=k, shuffle=True, random_state=seed + rep)
        for tr, te in gkf.split(d, groups=groups):
            for task in TASKS:
                y = target(d, task, y_dir)
                for algo in TASKS[task]:
                    num = BASE_NUM + EXPERT_NUM; cols = BASE_CAT + num
                    m = make_model(task, algo, num, seed + rep)
                    if task != 'direction' and algo == 'linear':
                        m.fit(d.iloc[tr][cols], y[tr], groups=groups[tr])
                    else:
                        m.fit(d.iloc[tr][cols], y[tr])
                    sc = 'balanced_accuracy' if task == 'direction' else 'neg_mean_absolute_error'
                    pi = permutation_importance(m, d.iloc[te][cols], y[te], scoring=sc, n_repeats=20,
                                                random_state=seed + rep)
                    for f, v in zip(cols, pi.importances_mean):
                        out.append(dict(task=task, model=ALGO_NAME[(task, algo)], feature=f, importance=v))
        return out
    res = Parallel(n_jobs=jobs)(delayed(one)(rep) for rep in range(R))
    df = pd.DataFrame([x for r in res for x in r])
    return (df.groupby(['task', 'model', 'feature'])['importance']
              .agg(mean='mean', sd='std', share_positive=lambda v: np.mean(v > 0)).reset_index())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='.')
    ap.add_argument('--out', default='results')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--perms', type=int, default=200)
    ap.add_argument('--perm-repeats', type=int, default=3)
    ap.add_argument('--imp-repeats', type=int, default=5)
    ap.add_argument('--band', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda *s: print(f'[{time.time() - t0:7.1f}s]', *s, flush=True)

    d = load_data(a.data_dir)
    y3 = direction_labels(d.pct_per_year.values, a.band)
    d['direction_3class'] = y3
    d.to_csv(os.path.join(a.out, 'modelling_data.csv'), index=False)
    log(f'{len(d)} pairs, {d.country.nunique()} countries; classes {dict(zip(*np.unique(y3, return_counts=True)))}')
    log('expert coverage:', d[EXPERT_NUM].notna().mean().round(2).to_dict())

    # ---- main CV
    preds = run_cv(d, y3, a.repeats, a.seed, a.folds, list(TASKS), ['baseline', 'expert'], a.jobs)
    log('main CV done')
    main_res = evaluate(d, y3, preds, [-1, 0, 1], list(TASKS), a.boot, a.seed, label='All pairs')
    log('bootstrap done')

    # ---- permutation test (expert block shuffled within drug); observed gain on the same seeds
    Rp = a.perm_repeats
    obs = {k_: v[:Rp] for k_, v in preds.items()}
    null = Parallel(n_jobs=a.jobs)(delayed(perm_one)(d, y3, Rp, a.seed, a.folds, i) for i in range(a.perms))
    log('permutations done')
    prow = []
    for task in TASKS:
        y = target(d, task, y3)
        for algo in TASKS[task]:
            for name, dr in METRICS[task]:
                g_obs = np.nanmean([gain(task, name, y, obs[(task, algo, 'baseline')][r], obs[(task, algo, 'expert')][r],
                                         [-1, 0, 1], dr)[2] for r in range(Rp)])
                g_null = np.array([np.nanmean([gain(task, name, y, obs[(task, algo, 'baseline')][r],
                                                    nl[(task, algo, 'expert')][r], [-1, 0, 1], dr)[2]
                                               for r in range(Rp)]) for nl in null])
                prow.append(dict(task=task, model=ALGO_NAME[(task, algo)], metric=name,
                                 perm_p=(1 + np.sum(g_null >= g_obs)) / (1 + len(g_null)),
                                 null_mean=np.nanmean(g_null), null_95=np.nanpercentile(g_null, 95)))
    main_res = main_res.merge(pd.DataFrame(prow), on=['task', 'model', 'metric'])

    # ---- by drug
    by_drug = pd.concat([evaluate(d, y3, preds, [-1, 0, 1], list(TASKS), max(200, a.boot // 2), a.seed,
                                  subset=(d.drug == dr).values, label=dr) for dr in sorted(d.drug.unique())])
    log('by-drug done')

    # ---- robustness
    rob = []
    for lab, five, band in [('5-class labels', True, a.band), ('Stable band 3%', False, 0.03),
                            ('Stable band 5% (main)', False, 0.05), ('Stable band 8%', False, 0.08)]:
        yv = direction_labels(d.pct_per_year.values, band, five=five)
        labels = [-2, -1, 0, 1, 2] if five else [-1, 0, 1]
        pr = run_cv(d, yv, a.repeats, a.seed, a.folds, ['direction'], ['baseline', 'expert'], a.jobs)
        r_ = evaluate(d, yv, pr, labels, ['direction'], a.boot, a.seed, label=lab)
        rob.append(r_)
        log('robustness', lab)
    for lab, mask in [('Same age group only', ~d.age_changed.values), ('Gaps of 3 years or less', d.years_between.values <= 3)]:
        ds = d[mask].reset_index(drop=True)
        yv = direction_labels(ds.pct_per_year.values, a.band)
        pr = run_cv(ds, yv, a.repeats, a.seed, a.folds, list(TASKS), ['baseline', 'expert'], a.jobs)
        rob.append(evaluate(ds, yv, pr, [-1, 0, 1], list(TASKS), a.boot, a.seed, label=lab))
        log('robustness', lab, len(ds))
    rob = pd.concat(rob)

    # ---- permutation feature importance (expert models)
    imp = importance(d, y3, a.imp_repeats, a.seed, a.folds, a.jobs)
    log('importance done')

    main_res.to_csv(os.path.join(a.out, 'main_results.csv'), index=False)
    by_drug.to_csv(os.path.join(a.out, 'by_drug.csv'), index=False)
    rob.to_csv(os.path.join(a.out, 'robustness.csv'), index=False)
    imp.to_csv(os.path.join(a.out, 'feature_importance.csv'), index=False)
    json.dump(vars(a) | {'n_pairs': len(d), 'n_countries': int(d.country.nunique()),
                         'runtime_s': round(time.time() - t0)}, open(os.path.join(a.out, 'run_info.json'), 'w'), indent=1)
    log('saved to', a.out)


if __name__ == '__main__':
    main()
