import numpy as np, pandas as pd, pickle, sys
from streams import load, split_sessions, build
from sim import run, Config, FEATURE_NAMES
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, GroupKFold
d,feats=load(); pools=split_sessions(d)
rows=[]
for seed in range(100,140):
    st=build(d,feats,pools['calib'],seed=seed)
    _,ev,_=run(st,feats,Config(method='collect'),np.random.default_rng(seed),log_events=True)
    for e in ev: rows.append(dict(zip(FEATURE_NAMES,e['feat']))|{'y':int(e['truth_mal']),'seed':seed})
df=pd.DataFrame(rows); df.to_csv('calib_events.csv',index=False)
print(len(df),'eventos', df.y.mean().round(2),'maliciosos')
print(df.groupby('y')[FEATURE_NAMES].median().round(2))
X=df[FEATURE_NAMES].values; y=df.y.values
for cols in [FEATURE_NAMES, FEATURE_NAMES[:3], FEATURE_NAMES[3:6], FEATURE_NAMES[:6]]:
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000))
    auc=cross_val_score(clf,df[cols].values,y,cv=GroupKFold(5),groups=df.seed,scoring='roc_auc')
    print(cols, 'AUC CV=%.3f±%.3f'%(auc.mean(),auc.std()))
clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000)).fit(X,y)
print('coef',dict(zip(FEATURE_NAMES,clf[-1].coef_[0].round(2))))
pickle.dump(clf,open('clf.pkl','wb'))
