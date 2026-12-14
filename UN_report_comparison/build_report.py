#!/usr/bin/env python3
"""Turn the CSV outputs of expert_prediction.py into a results workbook and a gain chart."""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.ticker
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

res_dir, out_xlsx, out_png = sys.argv[1], sys.argv[2], sys.argv[3]
main = pd.read_csv(os.path.join(res_dir, 'main_results.csv'))
drug = pd.read_csv(os.path.join(res_dir, 'by_drug.csv'))
rob = pd.read_csv(os.path.join(res_dir, 'robustness.csv'))
imp = pd.read_csv(os.path.join(res_dir, 'feature_importance.csv'))
data = pd.read_csv(os.path.join(res_dir, 'modelling_data.csv'))
info = json.load(open(os.path.join(res_dir, 'run_info.json')))

TASK = {'direction': 'Direction (3 classes)', 'change': 'Log change per year', 'level': 'Log prevalence B (from A)'}

# ------------------------------------------------------------------ chart: gain with 95% CI per metric
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRID,
                     'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': INK})
mets = main[['task', 'metric']].drop_duplicates().values.tolist()
fig, axes = plt.subplots(len(mets), 1, figsize=(7.2, 1.0 * len(mets) + 1.2), sharex=False)
for ax, (task, met) in zip(axes, mets):
    sub = main[(main.task == task) & (main.metric == met)]
    for i, (_, r) in enumerate(sub.iterrows()):
        col, mk = (BLUE, 'o') if r.algo == 'linear' else (ORANGE, 's')
        y = 1 - i
        ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=2, solid_capstyle='round')
        ax.plot(r.gain, y, mk, color=col, ms=8, mec='white', mew=1.5, zorder=3)
        ax.text(1.02, y, f"{r.gain:+.3f}  p={r.perm_p:.2f}", transform=ax.get_yaxis_transform(),
                va='center', fontsize=8, color=INK)
    lim = max(0.02, np.nanmax(np.abs(sub[['ci_low', 'ci_high']].values))) * 1.15
    ax.set_xlim(-lim, lim); ax.set_ylim(-0.7, 1.7)
    ax.axvline(0, color=MUTED, lw=1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
    ax.set_yticks([1, 0]); ax.set_yticklabels(sub.model.tolist(), fontsize=8)
    ax.set_title(f"{TASK[task]} — {met}", loc='left', fontsize=9, color=INK, pad=3)
    ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
fig.suptitle('Gain from adding expert opinion (expert model minus baseline)', x=0.02, ha='left',
             fontsize=11, color=INK, y=0.995)
fig.text(0.02, 0.965, 'Positive = expert model better (for MAE: lower error). Bars: 95% country cluster bootstrap CI. '
         'p: permutation test.', fontsize=8, color=MUTED, ha='left')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=BLUE, marker='o', lw=2, label='Linear (ordinal logistic / elastic net)'),
                    Line2D([], [], color=ORANGE, marker='s', lw=2, label='Gradient boosting')],
           loc='lower left', ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.01, 0.0))
fig.tight_layout(rect=[0, 0.04, 0.86, 0.955])
fig.savefig(out_png, dpi=170)

# ------------------------------------------------------------------ workbook
F = 'Arial'
H = Font(name=F, bold=True, color='FFFFFF', size=10); HF = PatternFill('solid', fgColor='1F3864')
B = Font(name=F, size=10); BB = Font(name=F, size=10, bold=True)
T = Font(name=F, size=14, bold=True); S = Font(name=F, size=10, italic=True, color='555555')
GOOD = PatternFill('solid', fgColor='E2EFDA'); BAD = PatternFill('solid', fgColor='FCE4D6')

wb = openpyxl.Workbook()

def sheet(name, title, subtitle, df, widths=None, flag_col=None):
    ws = wb.create_sheet(name) if wb.active.title != 'Sheet' else wb.active
    ws.title = name
    ws['A1'] = title; ws['A1'].font = T
    ws['A2'] = subtitle; ws['A2'].font = S
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(4, j, c); cell.font = H; cell.fill = HF
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[4].height = 32
    for i, row in enumerate(df.itertuples(index=False), 5):
        for j, v in enumerate(row, 1):
            if isinstance(v, float) and np.isnan(v): v = None
            cell = ws.cell(i, j, v); cell.font = B
            if isinstance(v, float): cell.number_format = '0.000'
    if flag_col:
        lo, hi = df.columns.get_loc('CI low') + 1, df.columns.get_loc('CI high') + 1
        for i in range(5, 5 + len(df)):
            l, h = ws.cell(i, lo).value, ws.cell(i, hi).value
            if l is not None and h is not None:
                if l > 0: ws.cell(i, flag_col).fill = GOOD
                elif h < 0: ws.cell(i, flag_col).fill = BAD
    for j, w in enumerate(widths or [], 1): ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = 'A5'
    ws.auto_filter.ref = f'A4:{get_column_letter(len(df.columns))}{4 + len(df)}'
    return ws

def tidy(df, perm=True, subset=False):
    cols = (['subset'] if subset else []) + ['task', 'model', 'metric', 'better', 'baseline', 'expert', 'gain',
                                             'ci_low', 'ci_high'] + (['perm_p'] if perm else []) + ['n_pairs', 'n_countries']
    out = df[cols].copy()
    out['task'] = out['task'].map(TASK)
    return out.rename(columns={'subset': 'Subset', 'task': 'Target', 'model': 'Model', 'metric': 'Metric',
                               'better': 'Better is', 'baseline': 'Baseline', 'expert': 'Baseline + expert',
                               'gain': 'Gain (+ = expert better)', 'ci_low': 'CI low', 'ci_high': 'CI high',
                               'perm_p': 'Permutation p', 'n_pairs': 'Pairs', 'n_countries': 'Countries'})

m = tidy(main)
sheet('Main results', 'Does adding expert opinion improve prediction?',
      f"{info['n_pairs']} survey pairs, {info['n_countries']} countries. Repeated grouped {info['folds']}-fold CV by country "
      f"({info['repeats']} repeats); 95% country cluster bootstrap CI ({info['boot']} draws); permutation test with expert "
      f"features shuffled within drug ({info['perms']} permutations). Green = CI above 0, red = CI below 0.",
      m, [24, 18, 26, 9, 10, 13, 13, 9, 9, 12, 7, 9], flag_col=m.columns.get_loc('Gain (+ = expert better)') + 1)
d = tidy(drug, perm=False, subset=True).rename(columns={'Subset': 'Drug'})
sheet('By drug', 'Gain by drug (same cross-validated predictions, scored within each drug)',
      'Small groups: many drugs have fewer than 20 pairs from a handful of countries, so treat these as descriptive. '
      'Blank = metric undefined (e.g. only one class present).',
      d, [22, 24, 18, 26, 9, 10, 13, 13, 9, 9, 7, 9], flag_col=d.columns.get_loc('Gain (+ = expert better)') + 1)
r = tidy(rob, perm=False, subset=True)
sheet('Robustness', 'Robustness checks', 'Same CV and bootstrap settings as the main analysis. Label variants affect the '
      'direction target only. "Same age group only" drops the 10 pairs whose age group changed (every pair is already '
      'same-method). "Gaps of 3 years or less" keeps all pairs, because every gap is 1 or 2 years.',
      r, [24, 24, 18, 26, 9, 10, 13, 13, 9, 9, 7, 9], flag_col=r.columns.get_loc('Gain (+ = expert better)') + 1)
im = imp.copy(); im['task'] = im['task'].map(TASK)
im = im.sort_values(['task', 'model', 'mean'], ascending=[True, True, False])
im = im.rename(columns={'task': 'Target', 'model': 'Model', 'feature': 'Feature', 'mean': 'Mean importance',
                        'sd': 'SD across folds', 'share_positive': 'Share of folds > 0'})
sheet('Feature importance', 'Permutation feature importance in the expert models',
      'Drop in held-out score when a feature is shuffled (balanced accuracy for direction; MAE for change and level), '
      f"averaged over {info['imp_repeats']} repeats x {info['folds']} folds. Expert features start with exp_.",
      im, [26, 18, 22, 14, 14, 14])
# raw association: expert trend score vs measured log change (no model), country cluster bootstrap
from scipy.stats import spearmanr
rng = np.random.default_rng(1); rows = []
for f in ['exp_trend_drug', 'exp_trend_group', 'exp_trend_any', 'exp_trend_youth']:
    s_ = data.dropna(subset=[f]); uc = s_.country.unique()
    if len(s_) < 10: continue
    rho = spearmanr(s_[f], s_.log_change_per_year).statistic
    bs = []
    for _ in range(2000):
        ix = np.concatenate([np.where(s_.country.values == c)[0] for c in rng.choice(uc, len(uc))])
        a_, b_ = s_[f].values[ix], s_.log_change_per_year.values[ix]
        bs.append(np.nan if np.std(a_) == 0 else spearmanr(a_, b_).statistic)
    rows.append({'Expert feature': f, 'Pairs with data': len(s_), 'Countries': len(uc), 'Spearman rho': rho,
                 'CI low': np.nanpercentile(bs, 2.5), 'CI high': np.nanpercentile(bs, 97.5),
                 'Direction agreement (3 classes)': float(np.mean(np.sign(s_[f].round()) == s_.direction_3class))})
sheet('Raw association', 'Raw association between expert trend scores and the measured change (no model)',
      'Spearman correlation with log change per year; 95% CI from 2,000 country cluster bootstrap draws. '
      'Direction agreement: share of pairs where the rounded expert score has the same sign as the measured 3-class direction '
      '(about one in three by chance).', pd.DataFrame(rows), [22, 14, 11, 13, 10, 10, 18])
dd = data.copy()
sheet('Modelling data', 'One row per survey pair, with targets and expert features',
      'exp_trend_*: mean expert trend score (-2 large decrease ... +2 large increase) over the years after A up to B. '
      'exp_rank_*: expert prevalence rank of the drug group, scaled 0 = most prevalent, 1 = least.',
      dd, [18] * len(dd.columns))
wb.save(out_xlsx)
print('ok')
