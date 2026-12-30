"""Experimentos principais (fluxos de TESTE, sessões disjuntas da calibração)."""
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from sim import Config, run
from streams import build, load, split_sessions

SEEDS = range(0, 30)
BUDGETS = [0.0025, 0.005, 0.01, 0.02]
DETECTORS = ['adwin', 'ph', 'kswin']

d, feats = load()
pools = split_sessions(d)
clf = pickle.load(open('clf.pkl', 'rb'))


def one(seed):
    st = build(d, feats, pools['test'], seed=seed)
    out, det_rows = [], []
    cfgs = [Config('static'), Config('always'), Config('oracle'), Config('ours', budget=0.0, clf=clf)]
    cfgs += [Config('al_only', budget=b) for b in BUDGETS]
    cfgs += [Config('ours', budget=b, clf=clf) for b in BUDGETS]
    for cfg in cfgs:
        res, ev, _ = run(st, feats, cfg, np.random.default_rng(seed), log_events=True)
        res.update(seed=seed, method=cfg.method, budget=cfg.budget, detector=cfg.detector)
        for path in ('confident', 'queried', 'uncertain_no_budget', 'no_budget'):
            res['n_' + path] = sum(e.get('path') == path for e in ev)
        out.append(res)
    # RQ1: detectores sob a política oráculo
    for dn in DETECTORS:
        _, ev, _ = run(st, feats, Config('oracle', detector=dn), np.random.default_rng(seed), log_events=True)
        dets = sorted(e['t_det'] for e in ev)
        used = set()
        for tr in st.transitions:
            hit = [t for t in dets if tr['t'] <= t < tr['t'] + 2000]
            if hit:
                used.add(hit[0])
            det_rows.append(dict(seed=seed, detector=dn, kind=tr['kind'],
                                 mode=tr['to'].mode if tr['to'].malicious else 'abrupt',
                                 attack=tr['to'].attack, detected=bool(hit),
                                 delay=(hit[0] - tr['t']) if hit else np.nan))
        det_rows.append(dict(seed=seed, detector=dn, kind='_false', detected=np.nan,
                             delay=np.nan, n_false=sum(t not in used for t in dets),
                             n_total=len(dets), length=len(st.y) - 3000))
    return out, det_rows


if __name__ == '__main__':
    with Pool(2) as p:
        res = p.map(one, SEEDS)
    pd.DataFrame([r for o, _ in res for r in o]).to_csv('results.csv', index=False)
    pd.DataFrame([r for _, dr in res for r in dr]).to_csv('detectors.csv', index=False)
    print('ok')
