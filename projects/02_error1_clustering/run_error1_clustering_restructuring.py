import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import json, random, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
SEED=20260829; random.seed(SEED); np.random.seed(SEED)
BASE=Path(_WORK); IN=BASE/'final_raw_windows'/'raw_generic_window_features_2p0s.csv'; OUT=BASE/'final_error1_clustering_restructuring'; OUT.mkdir(exist_ok=True)
ORIG=[0,1,2]; NAMES=['Squat Correct','Squat Error-1','Squat Error-2']
# Read only the final Squat subset; all other labels are excluded from this diagnostic task.
df=pd.read_csv(IN); df=df[df.class_id.isin(ORIG)].copy(); df['trial_id']=df.trial_id.astype(str)
meta=['trial_id','file','subject','class_id','window_id','window_size_s','start','end']
cols=[c for c in df.columns if c not in meta and pd.api.types.is_numeric_dtype(df[c])]
# Remove non-finite columns/values deterministically; no target-derived feature names are used.
Xw=df[cols].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy('float32');
trial_ids=df.trial_id.unique(); tloc={x:i for i,x in enumerate(trial_ids)}; wi=np.array([tloc[x] for x in df.trial_id])
trial_y=df.groupby('trial_id',sort=False).class_id.first().reindex(trial_ids).to_numpy(int)
trial_subject=df.groupby('trial_id',sort=False).subject.first().reindex(trial_ids).to_numpy()
# fixed 20 folds at Trial level, stratified by original 3-class labels
folds=list(StratifiedKFold(20,shuffle=True,random_state=SEED).split(np.zeros(len(trial_ids)),trial_y))
fold_assign=[]
for k,(tr,te) in enumerate(folds,1):
    fold_assign += [{'trial_id':trial_ids[i],'fold':k,'split':'train' if i in set(tr) else 'test'} for i in range(len(trial_ids))]
pd.DataFrame(fold_assign).to_csv(OUT/'fold_assignments.csv',index=False)

def agg_features(mask_trials):
    rows=[]; labs=[]
    for i in mask_trials:
        q=Xw[wi==i]
        rows.append(np.nanmean(q,axis=0)); labs.append(trial_y[i])
    return np.nan_to_num(np.vstack(rows),nan=0),np.asarray(labs)

def cluster_audit(tr,fold):
    Xt,yt=agg_features(tr)
    scaler=StandardScaler().fit(Xt)
    Z=scaler.transform(Xt)
    km=KMeans(n_clusters=3,random_state=SEED,n_init=20).fit(Z)
    # Class-to-cluster contingency and distances between class centroids are train-only.
    cont=pd.crosstab(pd.Series(yt,name='class'),pd.Series(km.labels_,name='cluster'))
    cent={c:Z[yt==c].mean(0) for c in ORIG}
    dist=[]
    for i,c in enumerate(ORIG):
        for d in ORIG[i+1:]: dist.append({'fold':fold,'class_a':c,'class_b':d,'distance':float(np.linalg.norm(cent[c]-cent[d]))})
    rows=[]
    for c in ORIG:
        counts=cont.loc[c].to_dict() if c in cont.index else {}
        best=max(counts,key=counts.get) if counts else -1
        rows.append({'fold':fold,'class':c,'dominant_cluster':int(best),'dominant_fraction':float(counts.get(best,0)/max(1,sum(counts.values()))),'n_train_trials':int(sum(yt==c))})
    return pd.DataFrame(rows),pd.DataFrame(dist),cont

def mapping(name):
    # Pre-registered task formulations, independent of test results.
    if name=='original_3class': return {0:0,1:1,2:2},['Correct','Error-1','Error-2']
    if name=='correct_error12': return {0:0,1:1,2:1},['Correct','Error-1_or_2']
    if name=='correct1_error2': return {0:0,1:0,2:1},['Correct_or_Error-1','Error-2']
    if name=='correct_vs_error2_excluding_error1': return {0:0,2:1},['Correct','Error-2']
    raise ValueError(name)

def eval_task(name, sensor_tag='p02'):
    mp,names=mapping(name); rows=[]; predrows=[]
    valid_trials=np.array([i for i,c in enumerate(trial_y) if c in mp]); yy=np.array([mp[trial_y[i]] for i in valid_trials])
    vmap={old:j for j,old in enumerate(valid_trials)}; vv=np.array([vmap[i] for i in wi if i in vmap]); valid_window=np.array([i in vmap for i in wi])
    XX=Xw[valid_window]
    for fold,(tr0,te0) in enumerate(folds,1):
        tr=np.array([vmap[i] for i in tr0 if i in vmap]); te=np.array([vmap[i] for i in te0 if i in vmap])
        trw=np.isin(vv,tr); tew=np.isin(vv,te); ytr=np.array([mp[trial_y[valid_trials[i]]] for i in vv[trw]])
        yte=np.array([mp[trial_y[valid_trials[i]]] for i in te])
        m=ExtraTreesClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',random_state=1337,n_jobs=1).fit(XX[trw],ytr)
        pp=m.predict_proba(XX[tew]); cl=m.classes_; out=[]
        for j in te:
            q=pp[vv[tew]==j].mean(0); out.append(int(cl[np.argmax(q)]))
        out=np.asarray(out)
        rows.append({'task':name,'sensor_config':sensor_tag,'fold':fold,'accuracy':accuracy_score(yte,out),'balanced_accuracy':balanced_accuracy_score(yte,out),'macro_f1':f1_score(yte,out,average='macro',zero_division=0),'n_test_trials':len(te)})
        for j,t,p in zip(te,yte,out): predrows.append({'task':name,'sensor_config':sensor_tag,'fold':fold,'trial_id':trial_ids[valid_trials[j]],'true':int(t),'pred':int(p),'true_name':names[int(t)],'pred_name':names[int(p)]})
    pr=pd.DataFrame(predrows); cm=confusion_matrix(pr.true,pr.pred,labels=list(range(len(names)))); a,b,c,d=precision_recall_fscore_support(pr.true,pr.pred,labels=list(range(len(names))),zero_division=0)
    pc=pd.DataFrame({'task':name,'class':names,'precision':a,'recall':b,'f1':c,'support':d})
    return pd.DataFrame(rows),pr,pc,pd.DataFrame(cm,index=names,columns=names)

cluster_rows=[]; dist_rows=[]; cont_rows=[]
for fold,(tr,te) in enumerate(folds,1):
    a,b,cont=cluster_audit(tr,fold); cluster_rows.append(a); dist_rows.append(b)
    cc=cont.reset_index().melt(id_vars='class',var_name='cluster',value_name='count'); cc['fold']=fold; cont_rows.append(cc)
cluster=pd.concat(cluster_rows,ignore_index=True); distances=pd.concat(dist_rows,ignore_index=True); contingency=pd.concat(cont_rows,ignore_index=True)
cluster.to_csv(OUT/'train_only_cluster_class_affinity.csv',index=False); distances.to_csv(OUT/'train_only_class_centroid_distances.csv',index=False); contingency.to_csv(OUT/'train_only_cluster_contingency.csv',index=False)
# Evaluate only pre-registered formulations; no grouping is selected from outer-test performance.
allf=[]; allp=[]; allpc=[]; cms=[]
for task in ['original_3class','correct_error12','correct1_error2','correct_vs_error2_excluding_error1']:
    f,p,pc,cm=eval_task(task); allf.append(f); allp.append(p); allpc.append(pc); cm.to_csv(OUT/f'{task}_confusion_matrix.csv'); cms.append(cm)
foldres=pd.concat(allf,ignore_index=True); preds=pd.concat(allp,ignore_index=True); perclass=pd.concat(allpc,ignore_index=True)
foldres.to_csv(OUT/'task_formulation_fold_results.csv',index=False); preds.to_csv(OUT/'task_formulation_trial_predictions.csv',index=False); perclass.to_csv(OUT/'task_formulation_per_class_metrics.csv',index=False)
summary=foldres.groupby('task')[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']).reset_index(); summary.to_csv(OUT/'task_formulation_summary_mean_sd.csv',index=False)
# Paired Wilcoxon against original 3-class only where metric vectors have the same folds and task support.
stat=[]; base=foldres[foldres.task=='original_3class'].sort_values('fold')
for task in foldres.task.unique():
    if task=='original_3class': continue
    cur=foldres[foldres.task==task].sort_values('fold')
    for metric in ['accuracy','balanced_accuracy','macro_f1']:
        try: w=wilcoxon(base[metric].to_numpy(),cur[metric].to_numpy()); stat.append({'comparison':'original_3class_vs_'+task,'metric':metric,'W':float(w.statistic),'p_value':float(w.pvalue)})
        except Exception as e: stat.append({'comparison':'original_3class_vs_'+task,'metric':metric,'W':None,'p_value':None,'error':str(e)})
pd.DataFrame(stat).to_csv(OUT/'wilcoxon_task_formulations.csv',index=False)
summary_json={'protocol':'20 fixed trial-held-out stratified folds; all grouping definitions pre-registered; clustering fit only on training trials; no samples deleted; raw labels unchanged','input':str(IN),'n_trials':int(len(trial_ids)),'class_counts':{str(c):int(sum(trial_y==c)) for c in ORIG},'tasks':['original_3class','correct_error12','correct1_error2','correct_vs_error2_excluding_error1']}
json.dump(summary_json,open(OUT/'manifest.json','w'),indent=2)
print(summary.to_string(index=False)); print('Output:',OUT)
