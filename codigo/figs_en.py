import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim import Config, run
from streams import build, load, split_sessions

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666'})
BLUE, ORANGE, INK, MUTED = '#257de0', '#f47230', '#191919', '#666666'
GRID = '#e5e5e5'
from matplotlib.ticker import FuncFormatter
FF = FuncFormatter(lambda v, p: f'{v:g}')

r = pd.read_csv('results.csv')

# ---------------- Figura: BA e adaptações indevidas x orçamento ----------------
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.4))
bud = [0, 0.25, 0.5, 1.0, 2.0]
for ax, col, ylab in [(axs[0], 'ba', 'Balanced accuracy'), (axs[1], 'wrong_adapt', 'Wrong adaptations / stream')]:
    ref = {m: r[r.method == m][col].mean() for m in ('static', 'always', 'oracle')}
    o = [r[(r.method == 'ours') & (np.isclose(r.budget * 100, b))][col].mean() for b in bud]
    a = [np.nan] + [r[(r.method == 'al_only') & (np.isclose(r.budget * 100, b))][col].mean() for b in bud[1:]]
    xs = np.arange(len(bud))
    ax.axhline(ref['static'], color=MUTED, ls='--', lw=1, label='Static')
    ax.axhline(ref['always'], color=MUTED, ls=':', lw=1.4, label='Always adapt')
    ax.axhline(ref['oracle'], color=INK, ls='-.', lw=1, label='Oracle')
    ax.plot(xs, o, '-o', color=BLUE, lw=2, ms=5, label='TriDrift', zorder=3)
    ax.plot(xs, a, '-s', color=ORANGE, lw=2, ms=5, label='AL only', zorder=3)
    ax.set_xticks(xs, [f'{b:g}%' for b in bud])
    ax.set_xlabel('Label budget (% of stream)')
    ax.set_ylabel(ylab)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.yaxis.set_major_formatter(FF)
    ax.set_xticks(xs, [f'{b:g}%' for b in bud])
h, l = axs[0].get_legend_handles_labels()
order = [3, 4, 0, 1, 2]
fig.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=7.5, ncol=5,
           loc='lower center', bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig('fig_budget_en.pdf')
fig.savefig('fig_budget_en.png', dpi=200)

# ---------------- Figura: diagrama de diferença crítica ----------------
ranks = pd.read_csv('ranks.csv', index_col=0).iloc[:, 0]
fr = pd.read_csv('friedman.csv', index_col=0).iloc[:, 0]
cd = fr['cd']
labels = {'static': 'Static', 'always': 'Always adapt', 'oracle': 'Oracle',
          'ours@0%': 'TriDrift 0%', 'ours@0.25%': 'TriDrift 0.25%', 'ours@0.5%': 'TriDrift 0.5%',
          'ours@1%': 'TriDrift 1%', 'al_only@0.25%': 'AL only 0.25%', 'al_only@0.5%': 'AL only 0.5%',
          'al_only@1%': 'AL only 1%'}
fig, ax = plt.subplots(figsize=(6.3, 2.0))
lo, hi = 1, len(ranks)
ax.set_xlim(hi + 3.2, lo - 3.2)
ax.set_ylim(0, 1)
ax.axis('off')
ax.plot([lo, hi], [0.8, 0.8], color=INK, lw=1)
for k in range(lo, hi + 1):
    ax.plot([k, k], [0.8, 0.83], color=INK, lw=1)
    ax.text(k, 0.86, str(k), ha='center', fontsize=8)
ax.plot([lo, lo + cd], [0.97, 0.97], color=INK, lw=2)
ax.text(lo + cd / 2, 0.99, f'CD = {cd:.2f}', ha='center', va='bottom', fontsize=8)
srt = ranks.sort_values()
half = (len(srt) + 1) // 2
for i, (name, rk) in enumerate(srt.items()):
    left = i < half
    y = 0.68 - 0.12 * (i if left else i - half)
    xt = lo - 0.25 if left else hi + 0.25
    ax.plot([rk, rk, xt], [0.8, y, y], color=BLUE if name.startswith('ours') else (ORANGE if name.startswith('al_only') else MUTED), lw=1)
    ax.text(xt - (0.08 if left else -0.08), y, f'{labels[name]} ({rk:.2f})', ha='left' if left else 'right',
            va='center', fontsize=7.5)
fig.savefig('fig_cd_en.pdf', bbox_inches='tight')
fig.savefig('fig_cd_en.png', dpi=200, bbox_inches='tight')

# ---------------- Figura: exemplo de fluxo ----------------
d, feats = load()
pools = split_sessions(d)
clf = pickle.load(open('clf.pkl', 'rb'))
SEED = 22
st = build(d, feats, pools['test'], seed=SEED)
fig, axs = plt.subplots(2, 1, figsize=(6.3, 3.6), sharex=True)
for ax, cfg, title in [(axs[0], Config('always'), 'Always adapt'),
                       (axs[1], Config('ours', budget=0.005, clf=clf), 'TriDrift (0.5% budget)')]:
    res, ev, pred = run(st, feats, cfg, np.random.default_rng(SEED), log_events=True)
    n = len(st.y)
    k = 300
    tpr_roll = pd.Series(np.where(st.y == 1, pred, np.nan)).rolling(k, min_periods=20).mean()
    fpr_roll = pd.Series(np.where(st.y == 0, pred, np.nan)).rolling(k, min_periods=20).mean()
    for i, s in enumerate(st.states):
        idx = np.where(st.seg == i)[0]
        if s.malicious:
            ax.axvspan(idx[0], idx[-1], color='#ec4647', alpha=0.08, lw=0)
            lab = {'slowloris-C': 'Slowloris', 'ddos-ripper-C': 'DDoS', 'dos-hulk-C': 'DoS Hulk',
                   'portscan': 'Port scan'}[s.attack] + (' (ramp)' if s.mode == 'ramp' else '')
            if ax is axs[0]:
                ax.text((idx[0] + idx[-1]) / 2, 1.17, lab, ha='center', fontsize=7, color=INK)
        elif ax is axs[0]:
            pt = {'static': 'static', 'pedestrian': 'pedestrian', 'car': 'car', 'bus': 'bus', 'train': 'train'}[s.mob]
            mx = {'base': 'base', 'video': '+video'}[s.mix]
            ax.text((idx[0] + idx[-1]) / 2, 1.04, ('warm-up\n' if i == 0 else '') + f'{pt}, {mx}',
                    ha='center', fontsize=6.5, color=MUTED)
    ax.axvspan(0, 3000, color='#999999', alpha=0.12, lw=0)
    ax.plot(tpr_roll.values, color=BLUE, lw=1.5, label='Detection rate (attack samples)')
    ax.plot(fpr_roll.values, color=ORANGE, lw=1.5, label='False positive rate (benign samples)')
    for e in ev:
        mk, c = ('^', '#008a17') if e['action'] == 'adapt' else ('s', '#ec4647')
        face = 'white' if e.get('path') == 'queried' else c
        ax.plot(e['t_dec'], -0.08, mk, ms=6, mec=c, mfc=face, clip_on=False, zorder=4)
    ax.set_ylim(-0.15, 1.0)
    ax.set_ylabel('Rate')
    ax.yaxis.set_major_formatter(FF)
    ax.set_title(f'{title}: balanced accuracy {res["ba"]:.2f}, wrong adaptations {res["wrong_adapt"]}',
                 fontsize=8.5, loc='left', pad=30 if ax is axs[0] else 4)
    ax.grid(axis='y', color=GRID, lw=0.6)
axs[1].set_xlabel('Stream sample')
h1 = axs[1].get_legend_handles_labels()
from matplotlib.lines import Line2D
extra = [Line2D([], [], marker='^', ls='', color='#008a17', label='Re-adapted'),
         Line2D([], [], marker='s', ls='', color='#ec4647', label='Alerted (no adaptation)'),
         Line2D([], [], marker='s', ls='', mfc='white', mec=MUTED, label='Decided after querying labels')]
axs[1].legend(handles=h1[0] + extra, frameon=False, fontsize=6.5, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.38))
fig.tight_layout()
fig.savefig('fig_exemplo_en.pdf', bbox_inches='tight')
fig.savefig('fig_exemplo_en.png', dpi=200, bbox_inches='tight')
print('figs ok')
