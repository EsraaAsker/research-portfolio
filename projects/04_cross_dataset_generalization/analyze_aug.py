import pandas as pd
p=pd.read_csv('reports/cross_dataset_extratrees_trial_predictions.csv')
k=p[p.dataset=='KneE-PAD'].copy()
w=k.pivot_table(index=['fold','trial','y'],columns='experiment',values=['pred','confidence'],aggfunc='first')
w.columns=['__'.join(x) for x in w.columns]
for e in ['E3_combined_train','E4_balanced_combined_train']:
    a=w.dropna(subset=['pred__E1_KneE-PAD_only','pred__'+e])
    y=a.index.get_level_values('y').to_numpy(); b=a['pred__E1_KneE-PAD_only'].to_numpy(); q=a['pred__'+e].to_numpy()
    sc=(y==0)
    print('\n'+e)
    print('paired rows',len(a),'E1 acc',(b==y).mean(),'aug acc',(q==y).mean())
    print('E1 correct -> aug wrong',int(((b==y)&(q!=y)).sum()),'E1 wrong -> aug correct',int(((b!=y)&(q==y)).sum()))
    print('SC rows',int(sc.sum()),'SC E1->SE',int(((b==0)&(q==1)&sc).sum()),'SC SE->SC',int(((b==1)&(q==0)&sc).sum()))
    print('SC E1 correct->aug wrong',int(((b==y)&(q!=y)&sc).sum()),'SC E1 wrong->aug correct',int(((b!=y)&(q==y)&sc).sum()))
    print('class counts true',pd.Series(y).value_counts().sort_index().to_dict())
