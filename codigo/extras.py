"""Análises adicionais pedidas na revisão (fluxos de TESTE e calibração já existentes)."""
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sim import FEATURE_NAMES, Config, run
from streams import build, load, split_sessions

d, feats = load()
pools = split_sessions(d)
clf = pickle.load(open('clf.pkl', 'rb'))
SEEDS = range(30)


def kind_of(st, i):
    s = st.states[i]
    if not s.malicious:
        return 'benign'
    return 'ramp' if s.mode == 'ramp' else ('slowloris' if s.attack == 'slowloris-C' else 'volumetric')


def per_seed(seed):
    out = {}
    st = build(d, feats, pools['test'], seed=seed)
    # (a) recontagem das transições
    trans = []
    for tr in st.transitions:
        f, t = tr['from'], tr['to']
        if tr['kind'] == 'attack_end':
            trans.append('attack_end+benign_change' if (f.mob != t.mob or f.mix != t.mix) else 'attack_end_only')
        else:
            trans.append(tr['kind'])
    out['trans'] = trans
    # (c) sensibilidade + (d) TPR por tipo + (e) latência
    rows, tpr_rows, ms = [], [], []
    cfgs = {'static': Config('static'), 'always': Config('always'), 'oracle': Config('oracle'),
            'ours@0.25%': Config('ours', budget=0.0025, clf=clf), 'al_only@0.25%': Config('al_only', budget=0.0025)}
    for name, cfg in cfgs.items():
        res, ev, pred = run(st, feats, cfg, np.random.default_rng(seed), log_events=True)
        for k in ('volumetric', 'slowloris', 'ramp'):
            segs = [i for i in range(len(st.states)) if kind_of(st, i) == k]
            mask = np.isin(st.seg, segs) & (st.y == 1)
            tpr_rows.append(dict(seed=seed, method=name, attack=k, tpr=pred[mask].mean()))
        if name.startswith('ours'):
            ms += [e['ms'] for e in ev if e.get('ms') is not None]
    for th in [(0.1, 0.9), (0.2, 0.8), (0.3, 0.7), (0.4, 0.6)]:
        for b in [0.0, 0.0025, 0.01]:
            for ma in [1, 2]:
                if b == 0.0 and ma == 1:
                    continue
                res = run(st, feats, Config('ours', budget=b, clf=clf, theta_low=th[0], theta_high=th[1], min_attacks=ma),
                          np.random.default_rng(seed))
                rows.append(dict(seed=seed, theta=f'{th[0]}-{th[1]}', budget=b, min_attacks=ma, **res))
    for b in [0.0025, 0.01]:
        res = run(st, feats, Config('al_only', budget=b, min_attacks=1), np.random.default_rng(seed))
        rows.append(dict(seed=seed, theta='al_only', budget=b, min_attacks=1, **res))
    out['sens'], out['tpr'], out['ms'] = rows, tpr_rows, ms
    # eventos de teste com sinais (para ablação)
    _, ev, _ = run(st, feats, Config('collect'), np.random.default_rng(seed), log_events=True)
    out['events'] = [dict(zip(FEATURE_NAMES, e['feat'])) | {'y': int(e['truth_mal']), 'seed': seed} for e in ev]
    # (f) estresse: drift benigno forte
    sst = build(d, feats, pools['test'], seed=seed, stress=True)
    srows = []
    scfgs = [('static', Config('static')), ('always', Config('always')), ('oracle', Config('oracle'))]
    scfgs += [(f'ours@{b*100:g}%', Config('ours', budget=b, clf=clf)) for b in (0.0, 0.0025, 0.005, 0.01)]
    scfgs += [(f'al_only@{b*100:g}%', Config('al_only', budget=b)) for b in (0.0025, 0.005, 0.01)]
    for name, cfg in scfgs:
        res = run(sst, feats, cfg, np.random.default_rng(seed))
        srows.append(dict(seed=seed, name=name, **res))
    out['stress'] = srows
    return out


if __name__ == '__main__':
    with Pool(2) as p:
        R = p.map(per_seed, SEEDS)
    pd.Series([t for r in R for t in r['trans']]).value_counts().to_csv('x_transitions.csv')
    pd.DataFrame([x for r in R for x in r['sens']]).to_csv('x_sensitivity.csv', index=False)
    pd.DataFrame([x for r in R for x in r['tpr']]).to_csv('x_tpr_by_attack.csv', index=False)
    pd.Series([x for r in R for x in r['ms']]).describe().to_csv('x_char_ms.csv')
    pd.DataFrame([x for r in R for x in r['stress']]).to_csv('x_stress.csv', index=False)
    ev = pd.DataFrame([x for r in R for x in r['events']])
    ev.to_csv('x_test_events_feat.csv', index=False)
    # (b) pesos e ablação: treina na calibração, avalia nos eventos de teste
    cal = pd.read_csv('calib_events.csv')
    groups = {'all 8 signals': FEATURE_NAMES,
              'mean shift only (i-iii)': FEATURE_NAMES[:3],
              'tails only (iv-vi)': FEATURE_NAMES[3:6],
              'without UE signals (i-vi)': FEATURE_NAMES[:6],
              'UE signals only (vii-viii)': FEATURE_NAMES[6:]}
    ab = []
    for gname, cols in groups.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(cal[cols], cal.y)
        ab.append(dict(signals=gname, auc_test=roc_auc_score(ev.y, m.predict_proba(ev[cols])[:, 1])))
    pd.DataFrame(ab).to_csv('x_ablation.csv', index=False)
    pd.Series(clf[-1].coef_[0], index=FEATURE_NAMES).to_csv('x_coefs.csv')
    print('ok')
