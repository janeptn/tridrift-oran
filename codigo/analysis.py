import numpy as np, pandas as pd, pickle
from scipy import stats
from sklearn.metrics import roc_auc_score
from streams import load, split_sessions, build
from sim import run, Config, FEATURE_NAMES
r=pd.read_csv('results.csv')
r['name']=r.apply(lambda x: x.method if x.method in('static','always','oracle') else f"{x.method}@{x.budget*100:g}%",axis=1)
names=['static','always','oracle','ours@0%','ours@0.25%','ours@0.5%','ours@1%','al_only@0.25%','al_only@0.5%','al_only@1%']
P=r.pivot(index='seed',columns='name',values='ba')[names]
W=r.pivot(index='seed',columns='name',values='wrong_adapt')[names]
print(P.mean().round(3))
fr=stats.friedmanchisquare(*[P[c] for c in names]); print('Friedman BA',fr)
ranks=P.rank(axis=1,ascending=False).mean().sort_values(); print(ranks.round(2))
k=len(names); N=len(P); q05={10:3.164,6:2.850,7:2.949,8:3.031}[k]
cd=q05*np.sqrt(k*(k+1)/(6*N)); print('CD Nemenyi=%.2f'%cd)
for a,b in [('ours@0.25%','al_only@0.25%'),('ours@0.5%','al_only@0.5%'),('ours@0%','always'),('ours@0.25%','always'),('ours@1%','al_only@1%'),('static','ours@0.25%'),('oracle','ours@1%')]:
    w=stats.wilcoxon(P[a],P[b],zero_method='zsplit'); ww=stats.wilcoxon(W[a],W[b],zero_method='zsplit')
    print(f'{a} vs {b}: dBA={P[a].mean()-P[b].mean():+.3f} p={w.pvalue:.4f} | dWrong={W[a].mean()-W[b].mean():+.2f} p={ww.pvalue:.4f}')
ranks.to_csv('ranks.csv'); pd.Series({'cd':cd,'N':N,'k':k,'friedman_p':fr.pvalue,'friedman_stat':fr.statistic}).to_csv('friedman.csv')
# RQ2 em eventos de TESTE
d,feats=load(); pools=split_sessions(d); clf=pickle.load(open('clf.pkl','rb'))
rows=[]
for seed in range(30):
    st=build(d,feats,pools['test'],seed=seed)
    _,ev,_=run(st,feats,Config('collect'),np.random.default_rng(seed),log_events=True)
    for e in ev:
        stt=st.states[e['seg']]
        rows.append({'y':int(e['truth_mal']),'p':clf.predict_proba(e['feat'][None,:])[0,1],'seed':seed,
                     'state':('ataque-'+('rampa' if stt.mode=='ramp' else ('baixa-taxa' if stt.attack=='slowloris-C' else 'volumetrico'))) if stt.malicious else 'benigno'})
ev=pd.DataFrame(rows); ev.to_csv('test_events.csv',index=False)
print('AUC teste=%.3f'%roc_auc_score(ev.y,ev.p), 'n=',len(ev),'mal=',ev.y.mean().round(2))
ev['zona']=pd.cut(ev.p,[-1,0.2,0.8,2],labels=['benigno','incerto','malicioso'])
print(pd.crosstab([ev.state,ev.y],ev.zona))
print(ev.groupby(['state','y']).p.median().round(2))
