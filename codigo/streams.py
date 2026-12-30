"""Construção de fluxos semi-sintéticos com drift benigno e malicioso a partir do
dataset OpenIreland (Xavier et al., 2024).

Cada fluxo é uma sequência de segmentos. Um segmento é um "estado" da rede:
(mobilidade, mix de tráfego benigno, ataque opcional, modo do ataque).
As amostras de um segmento vêm de UMA sessão contínua do testbed, filtradas
pelas classes do estado e mantidas em ordem temporal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

META = ['label', 'ue_ident', 'timestamp', 'id_ue', 'mob_pattern', 'mac_rnti', 't', 'sess', 'attack']
MOBS = ['static', 'pedestrian', 'car', 'bus', 'train']
MIXES = {
    'base': ['SIPP', 'Web Browsing', 'iot'],
    'video': ['SIPP', 'Web Browsing', 'iot', 'youtube'],
    'light': ['SIPP', 'iot'],
}
VOLUMETRIC = ['ddos-ripper-C', 'dos-hulk-C', 'portscan']
LOWRATE = ['slowloris-C']

UL_TRAFFIC = ['mac_ul_brate', 'mac_ul_ok', 'mac_ul_nok', 'mac_ul_bsr', 'phy_ul_n_samples']
DL_TRAFFIC = ['mac_dl_brate', 'mac_dl_ok', 'mac_dl_nok', 'mac_dl_buffer', 'phy_dl_n_samples',
              'phy_ul_n_samples_pucch']
RADIO = ['mac_dl_cqi', 'mac_dl_mcs', 'phy_ul_pusch_sinr', 'phy_ul_pucch_sinr', 'phy_ul_mcs',
         'mac_phr', 'mac_dl_cqi_offset', 'mac_ul_snr_offset', 'phy_ul_pusch_rssi',
         'phy_ul_pucch_rssi', 'phy_ul_pucch_ni', 'phy_ul_turbo_iters', 'phy_dl_mcs', 'rf_error',
         'mac_nof_tti']


@dataclass(frozen=True)
class State:
    mob: str
    mix: str
    attack: str | None = None
    mode: str = 'abrupt'  # 'abrupt' ou 'ramp' (ataque gradual disfarçado)

    @property
    def malicious(self) -> bool:
        return self.attack is not None


@dataclass
class Stream:
    X: np.ndarray            # (n, d) features já transformadas
    y: np.ndarray            # (n,) 1 = amostra de ataque
    ue: np.ndarray           # (n,) identificador do UE
    seg: np.ndarray          # (n,) índice do segmento
    states: list[State]
    transitions: list[dict] = field(default_factory=list)
    t: np.ndarray | None = None  # instante real (s) de cada amostra no testbed


def load(path: str = 'oi.parquet') -> tuple[pd.DataFrame, list[str]]:
    d = pd.read_parquet(path)
    feats = [c for c in d.columns if c not in META]
    return d, feats


def split_sessions(d: pd.DataFrame, min_n: int = 10000) -> dict[str, dict[str, list[int]]]:
    """Divide as sessões de cada mobilidade em dois pools disjuntos (calibração/teste),
    alternando por ordem temporal."""
    s = d.groupby('sess').agg(mob=('mob_pattern', 'first'), n=('t', 'size'), t0=('t', 'min'))
    s = s[s.n >= min_n].sort_values('t0')
    pools = {'calib': {}, 'test': {}}
    for mob, g in s.groupby('mob'):
        ids = list(g.index)
        pools['calib'][mob] = ids[0::2]
        pools['test'][mob] = ids[1::2] if len(ids) > 1 else ids
    return pools


def _segment(d: pd.DataFrame, feats: list[str], state: State, sessions: list[int], L: int,
             rng: np.random.Generator) -> pd.DataFrame:
    labels = list(MIXES[state.mix]) + ([state.attack] if state.attack else [])
    for _ in range(50):
        sid = rng.choice(sessions)
        g = d[(d.sess == sid) & d.label.isin(labels)]
        if state.mode == 'ramp' and state.attack:
            # o ataque entra aos poucos: amostra de ataque mantida com prob. crescente
            need = int(L * 1.6)
        else:
            need = L
        if len(g) < need:
            continue
        start = rng.integers(0, len(g) - need + 1)
        g = g.iloc[start:start + need]
        if state.mode == 'ramp' and state.attack:
            pos = np.linspace(0, 1, len(g))
            keep = (g.attack.values == 0) | (rng.random(len(g)) < pos)
            g = g[keep].iloc[:L]
            if len(g) < L:
                continue
        return g
    raise RuntimeError(f'sem sessão suficiente para {state}')


def random_plan(rng: np.random.Generator, n_attacks: int = 3, stress: bool = False) -> list[State]:
    """Plano: aquecimento benigno + alternância de eventos benignos e ataques.
    Inclui 1 ataque volumétrico, 1 de baixa taxa (Slowloris) e 1 gradual (rampa)."""
    mob = rng.choice(MOBS)
    mix = 'light' if stress else 'base'
    plan = [State(mob, mix)]
    stress_mixes = ['base', 'video', 'base']
    attacks = [
        (rng.choice(VOLUMETRIC), 'abrupt'),
        (LOWRATE[0], 'abrupt'),
        (rng.choice(VOLUMETRIC + LOWRATE), 'ramp'),
    ]
    rng.shuffle(attacks)
    for atk, mode in attacks[:n_attacks]:
        # evento benigno: muda mobilidade (2/3) ou mix de tráfego (1/3)
        if stress:  # drift benigno forte: muda mobilidade E mix (novos serviços entram)
            mob = rng.choice([m for m in MOBS if m != mob])
            mix = stress_mixes.pop(0)
        elif rng.random() < 2 / 3:
            mob = rng.choice([m for m in MOBS if m != mob])
        else:
            mix = 'video' if mix == 'base' else 'base'
        plan.append(State(mob, mix))
        plan.append(State(mob, mix, atk, mode))
    # fim do último ataque: volta ao benigno
    plan.append(State(mob, mix))
    return plan


def tf(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def build(d: pd.DataFrame, feats: list[str], pool: dict[str, list[int]], seed: int,
          L: int = 3000, stress: bool = False) -> Stream:
    rng = np.random.default_rng(seed)
    plan = random_plan(rng, stress=stress)
    parts, trans = [], []
    pos = 0
    for i, st in enumerate(plan):
        g = _segment(d, feats, st, pool[st.mob], L, rng)
        g = g.assign(_seg=i)
        parts.append(g)
        if i > 0:
            prev = plan[i - 1]
            kind = ('malicious_onset' if st.malicious else
                    'attack_end' if prev.malicious else
                    'benign_mobility' if st.mob != prev.mob else 'benign_mix')
            trans.append({'t': pos, 'kind': kind, 'from': prev, 'to': st})
        pos += len(g)
    df = pd.concat(parts, ignore_index=True)
    return Stream(X=tf(df[feats].to_numpy(float)), y=df.attack.to_numpy(int),
                  ue=df.mac_rnti.to_numpy(int), seg=df._seg.to_numpy(int), states=plan,
                  transitions=trans, t=df.t.to_numpy(float))
