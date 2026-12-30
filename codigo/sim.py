"""IDS adaptativo baseado em perfil de normalidade + detecção de drift + política
pós-detecção (readaptar / alertar / pedir rótulo)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from river import drift

from streams import DL_TRAFFIC, RADIO, UL_TRAFFIC, Stream


class Normality:
    """Perfil de normalidade gaussiano diagonal; escore = média de z^2 (truncado)."""

    SD_FLOOR = 0.1  # em escala log1p: ~10% de variação relativa

    def __init__(self, X: np.ndarray, q: float = 0.99):
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), self.SD_FLOOR)
        s = self.score_many(X)
        self.tau = float(np.quantile(s, q))

    def score_many(self, X: np.ndarray) -> np.ndarray:
        z2 = ((X - self.mu) / self.sd) ** 2
        return np.minimum(z2, 100.0).mean(1)


def characterize(model: Normality, C: np.ndarray, ue: np.ndarray, idx: dict[str, list[int]]) -> np.ndarray:
    """Vetor de caracterização da mudança (janela C vs. perfil atual).

    Mudanças benignas (mobilidade, mix de tráfego) deslocam a distribuição inteira
    de forma moderada; ataques criam uma cauda de amostras extremas, concentrada
    nos UEs atacantes. Por isso medimos deslocamento médio E cauda por grupo de KPIs,
    e a concentração da cauda por UE (RNTI)."""
    Z = np.abs(C - model.mu) / model.sd
    shift = np.abs(C.mean(0) - model.mu) / model.sd
    out = []
    for g in ('ul', 'dl', 'radio'):
        out.append(np.median(shift[idx[g]]))
    tails = {}
    for g in ('ul', 'dl', 'radio'):
        tails[g] = Z[:, idx[g]].max(1) > 4
        out.append(tails[g].mean())
    tail = tails['ul'] | tails['dl']
    if tail.sum() >= 5:
        u, counts = np.unique(ue[tail], return_counts=True)
        top = u[counts.argmax()]
        conc = counts.max() / tail.sum() - (ue == top).mean()
    else:
        conc = 0.0
    out.append(conc)
    out.append(len(np.unique(ue)) / len(ue) * 100)
    return np.array(out, dtype=float)


FEATURE_NAMES = ['shift_ul', 'shift_dl', 'shift_radio', 'tail_ul', 'tail_dl', 'tail_radio', 'tail_concentration', 'ue_turnover']


@dataclass
class Config:
    method: str                 # static | always | al_only | ours | oracle
    budget: float = 0.0         # fração do fluxo que pode ser rotulada
    k: int = 20                 # rótulos por consulta
    W: int = 2000                # janela pós-detecção
    warm: int = 3000
    detector: str = 'adwin'
    theta_low: float = 0.2
    theta_high: float = 0.8
    clf: object = None          # modelo de decisão (regressão logística) para 'ours'
    min_attacks: int = 2        # rótulos de ataque necessários para alertar após consulta
    refit: str = 'replace'      # 'replace' (só a janela nova) ou 'union' (referência + janela nova)
    ref_max: int = 4000


def make_detector(name: str):
    if name == 'adwin':
        return drift.ADWIN(delta=0.002)
    if name == 'ph':
        return drift.PageHinkley(min_instances=200, delta=0.005, threshold=50)
    if name == 'kswin':
        return drift.KSWIN(alpha=0.0001, window_size=300, stat_size=100, seed=1)
    raise ValueError(name)


def run(st: Stream, feats: list[str], cfg: Config, rng: np.random.Generator, log_events: bool = False):
    idx = {'ul': [feats.index(f) for f in UL_TRAFFIC if f in feats],
           'dl': [feats.index(f) for f in DL_TRAFFIC if f in feats],
           'radio': [feats.index(f) for f in RADIO if f in feats]}
    X, y, ue = st.X, st.y, st.ue
    n = len(y)
    model = Normality(X[:cfg.warm])
    model._ref = X[:cfg.warm]
    det = make_detector(cfg.detector)
    pred = np.zeros(n, int)
    labels_left = int(cfg.budget * n)
    labels_used = 0
    pending = None  # instante da detecção aguardando janela pós-detecção
    events = []
    t0 = time.perf_counter()
    for t in range(cfg.warm, n):
        s = model.score_many(X[t:t + 1])[0]
        pred[t] = int(s > model.tau)
        if cfg.method == 'static':
            continue
        if pending is None:
            det.update(s)
            if det.drift_detected:
                pending = t
        elif t - pending >= cfg.W:
            C = slice(t - cfg.W + 1, t + 1)
            Xc, yc, uec = X[C], y[C], ue[C]
            truth_mal = yc.mean() > 0.01
            action, info = decide(cfg, model, Xc, yc, uec, idx, labels_left, rng)
            labels_used += info.get('labels', 0)
            labels_left -= info.get('labels', 0)
            if action == 'adapt':
                if cfg.refit == 'union':
                    R = np.vstack([model._ref, Xc])[-cfg.ref_max:]
                else:
                    R = Xc
                model = Normality(R)
                model._ref = R
            events.append({'t_det': pending, 't_dec': t, 'action': action, 'truth_mal': bool(truth_mal),
                           'seg': int(st.seg[t]), 'p': info.get('p'), 'feat': info.get('feat'),
                           'path': info.get('path'), 'ms': info.get('ms')})
            det = make_detector(cfg.detector)
            pending = None
    elapsed = time.perf_counter() - t0
    post = slice(cfg.warm, n)
    yp, pp = y[post], pred[post]
    tpr = (pp[yp == 1] == 1).mean() if (yp == 1).any() else np.nan
    fpr = (pp[yp == 0] == 1).mean()
    ev_adapt_mal = sum(e['action'] == 'adapt' and e['truth_mal'] for e in events)
    ev_alert_ben = sum(e['action'] == 'alert' and not e['truth_mal'] for e in events)
    res = dict(tpr=tpr, fpr=fpr, ba=(tpr + 1 - fpr) / 2, n_events=len(events),
               wrong_adapt=ev_adapt_mal, false_alert=ev_alert_ben, labels=labels_used,
               us_per_sample=1e6 * elapsed / (n - cfg.warm))
    return (res, events, pred) if log_events else res


def decide(cfg: Config, model: Normality, Xc, yc, uec, idx, labels_left: int, rng):
    m = cfg.method
    if m == 'always':
        return 'adapt', {}
    if m == 'oracle':
        return ('alert' if yc.mean() > 0.01 else 'adapt'), {}
    if m == 'collect':  # age como o oráculo, mas registra a caracterização (calibração)
        f = characterize(model, Xc, uec, idx)
        return ('alert' if yc.mean() > 0.01 else 'adapt'), {'feat': f}
    if m == 'al_only':
        if labels_left >= cfg.k:
            return query(model, Xc, yc, cfg.k, rng, cfg.min_attacks)
        return 'adapt', {'path': 'no_budget'}
    if m == 'ours':
        t0 = time.perf_counter()
        f = characterize(model, Xc, uec, idx)
        p = float(cfg.clf.predict_proba(f[None, :])[0, 1])
        char_ms = 1e3 * (time.perf_counter() - t0)
        if p < cfg.theta_low:
            return 'adapt', {'p': p, 'feat': f, 'path': 'confident', 'ms': char_ms}
        if p > cfg.theta_high:
            return 'alert', {'p': p, 'feat': f, 'path': 'confident', 'ms': char_ms}
        if labels_left >= cfg.k:
            a, info = query(model, Xc, yc, cfg.k, rng, cfg.min_attacks)
            info.update(p=p, feat=f, ms=char_ms)
            return a, info
        return ('alert' if p >= 0.5 else 'adapt'), {'p': p, 'feat': f, 'path': 'uncertain_no_budget', 'ms': char_ms}
    raise ValueError(m)


def query(model: Normality, Xc, yc, k: int, rng, min_attacks: int = 2):
    """Pede k rótulos ao analista, priorizando as amostras de maior escore
    (as que o modelo atual mais estranha)."""
    s = model.score_many(Xc)
    top = np.argsort(-s)[:k]
    mal = yc[top].sum() >= min_attacks
    return ('alert' if mal else 'adapt'), {'labels': k, 'path': 'queried'}
