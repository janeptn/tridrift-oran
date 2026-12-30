import pandas as pd, numpy as np
d=pd.read_csv('/home/claude/data/openireland/dtst.csv',sep=';')
d['t']=d.timestamp/1e5
d=d.sort_values('t').reset_index(drop=True)
d['sess']=((d.t.diff()>30)|(d.mob_pattern!=d.mob_pattern.shift())).cumsum()
meta=['label','ue_ident','timestamp','id_ue','mob_pattern','mac_rnti','t','sess']
feats=[c for c in d.columns if c not in meta]
const=[c for c in feats if d[c].std()==0 or d[c].nunique()<=1]
feats=[c for c in feats if c not in const]
print('const removidas:',const); print(len(feats),'features:',feats)
d['attack']=d.label.isin(['ddos-ripper-C','dos-hulk-C','slowloris-C','portscan']).astype(int)
d[meta+['attack']+feats].to_parquet('oi.parquet')
s=d.groupby('sess').agg(mob=('mob_pattern','first'),n=('t','size'))
print(s.groupby('mob').n.agg(['size','sum']))
