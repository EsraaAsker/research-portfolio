import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
import os, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from scipy.stats import wilcoxon
try:
    from xgboost import XGBClassifier
    HAS_XGB=True
except Exception:
    HAS_XGB=False

BASE=Path(_WORK)
FEAT=BASE/'true_trial_window_results/window_features_no_aug.csv'
FOLDS=BASE/'main_trial_window_pipeline/fold_assignments.csv'
OUT=BASE/'correct_wrong_hierarchical_results'; OUT.mkdir(exist_ok=True)

D=pd.read_csv(FEAT)
F=pd.read_csv(FOLDS)
# Raw labels remain in D; mappings are derived views only.
label_col='class_id'
assert set(D[label_col].dropna().unique()).issubset({0,1,2}), sorted(D[label_col].unique())
D['binary_label']=(D[label_col].astype(int)!=0).astype(int) # 0 Correct; 1 Wrong = Error-1+Error-2
D=D.merge(F, on='trial_id', how='inner', validate='many_to_one')
D['fold_id']=(D['repeat'].astype(int)-1)*10+D['fold'].astype(int)
meta={'feature_file':str(FEAT),'fold_file':str(FOLDS),'n_rows':int(len(D)),'n_trials':int(D.trial_id.nunique()),'folds':sorted(D.fold_id.unique().tolist()),'raw_class_mapping':{'0':'Correct','1':'Error-1','2':'Error-2'},'binary_mapping':{'0':'Correct','1':'Wrong(Error-1+Error-2)'},'xgboost_available':HAS_XGB}
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
exclude={'trial_id','file','subject','class_id','window_id','repeat','fold','split','fold_id','binary_label'}
feat_cols=[c for c in D.columns if c not in exclude and pd.api.types.is_numeric_dtype(D[c])]
Xall=D[feat_cols].replace([np.inf,-np.inf],np.nan).fillna(0).astype('float32').values
y3=D.class_id.astype(int).values; yb=D.binary_label.astype(int).values; tids=D.trial_id.values
models={
 'ET_balanced':ExtraTreesClassifier(n_estimators=500,class_weight='balanced',random_state=42,n_jobs=-1,max_features='sqrt',min_samples_leaf=1),
 'RF_balanced':RandomForestClassifier(n_estimators=400,class_weight='balanced',random_state=42,n_jobs=-1,max_features='sqrt'),
 'SVM_RBF':Pipeline([('scaler',StandardScaler()),('svc',SVC(C=2.0,gamma='scale',probability=True,class_weight='balanced',random_state=42))]),
 'HGB':HistGradientBoostingClassifier(max_iter=250,learning_rate=0.06,max_leaf_nodes=31,l2_regularization=1.0,random_state=42)
}
if HAS_XGB:
 models['XGBoost']=XGBClassifier(n_estimators=350,max_depth=5,learning_rate=0.05,subsample=.85,colsample_bytree=.8,objective='multi:softprob',eval_metric='mlogloss',random_state=42,n_jobs=-1)

def trial_aggregate(trial_ids, probs, preds=None):
    out=[]
    for tid in pd.unique(trial_ids):
        ix=np.where(trial_ids==tid)[0]; p=probs[ix].mean(axis=0); out.append((tid,p,int(np.argmax(p))))
    return out

def evaluate(ytrue, ypred, labels, names):
    p,r,f,s=precision_recall_fscore_support(ytrue,ypred,labels=labels,zero_division=0)
    return {'accuracy':accuracy_score(ytrue,ypred),'balanced_accuracy':balanced_accuracy_score(ytrue,ypred),'macro_f1':f1_score(ytrue,ypred,labels=labels,average='macro',zero_division=0)}, pd.DataFrame({'class':names,'precision':p,'recall':r,'f1':f,'support':s})

fold_rows=[]; per_rows=[]; pred_rows=[]; cm_rows=[]; hier_rows=[]
for model_name,model_template in models.items():
  for task in ['binary','hierarchical']:
    for fid in sorted(D.fold_id.unique()):
      tr=D.fold_id.values!=fid; te=D.fold_id.values==fid
      # Training-only fixed feature selection; k is pre-specified and not test-tuned.
      yfit=yb[tr] if task=='binary' else y3[tr]
      k=min(80,Xall.shape[1]); sel=SelectKBest(f_classif,k=k).fit(Xall[tr],yfit)
      Xt=sel.transform(Xall[tr]); Xv=sel.transform(Xall[te])
      if task=='binary':
        if model_name=='XGBoost':
          model=XGBClassifier(n_estimators=350,max_depth=5,learning_rate=0.05,subsample=.85,colsample_bytree=.8,objective='binary:logistic',eval_metric='logloss',random_state=42,n_jobs=-1)
        else: model=model_template
        model.fit(Xt,yb[tr]); wp=model.predict_proba(Xv); classes=model.classes_
        # align probabilities
        pp=np.zeros((len(wp),2))
        for j,c in enumerate(classes): pp[:,int(c)]=wp[:,j]
        agg=trial_aggregate(tids[te],pp)
        ids=[a[0] for a in agg]; probs=np.array([a[1] for a in agg]); pred=probs.argmax(1)
        truth=D.drop_duplicates('trial_id').set_index('trial_id').loc[ids].binary_label.values
        met,pc=evaluate(truth,pred,[0,1],['Correct','Wrong'])
        method=model_name+'_binary'; fold_rows.append({'method':method,'fold_id':fid,**met,'n_trials':len(ids)})
        pc['method']=method; pc['fold_id']=fid; per_rows.append(pc)
        for tid,t,p,pr in zip(ids,truth,pred,probs): pred_rows.append({'method':method,'fold_id':fid,'trial_id':tid,'true':int(t),'pred':int(p),'p_correct':float(pr[0]),'p_wrong':float(pr[1])})
        cm=confusion_matrix(truth,pred,labels=[0,1]); cm_rows.append(pd.DataFrame(cm,index=['Correct','Wrong'],columns=['Correct','Wrong']).reset_index().rename(columns={'index':'true_class'}).assign(method=method,fold_id=fid))
      else:
        # Stage 1: Correct vs Wrong, Stage 2: Error-1 vs Error-2, both train-only.
        if model_name=='XGBoost':
          m1=XGBClassifier(n_estimators=350,max_depth=5,learning_rate=0.05,subsample=.85,colsample_bytree=.8,objective='binary:logistic',eval_metric='logloss',random_state=42,n_jobs=-1)
          m2=XGBClassifier(n_estimators=350,max_depth=5,learning_rate=0.05,subsample=.85,colsample_bytree=.8,objective='binary:logistic',eval_metric='logloss',random_state=42,n_jobs=-1)
        else: m1=model_template; m2=model_template.__class__(**model_template.get_params()) if hasattr(model_template,'get_params') and not isinstance(model_template,Pipeline) else model_template
        # Stage 1 uses selected feature space; Stage 2 uses same selection fit on stage-1 train only.
        m1.fit(Xt,yb[tr]); p1=m1.predict_proba(Xv); c1=m1.classes_; pb=np.zeros((len(p1),2))
        for j,c in enumerate(c1): pb[:,int(c)]=p1[:,j]
        wrong_tr=tr & (yb==1); sel2=SelectKBest(f_classif,k=k).fit(Xall[wrong_tr],y3[wrong_tr]-1)
        X2tr=sel2.transform(Xall[wrong_tr]); X2te=sel2.transform(Xall[te]); m2.fit(X2tr,(y3[wrong_tr]-1)); p2=m2.predict_proba(X2te); c2=m2.classes_; pe=np.zeros((len(p2),2))
        for j,c in enumerate(c2): pe[:,int(c)]=p2[:,j]
        agg=[]
        for tid in pd.unique(tids[te]):
          ix=np.where(tids[te]==tid)[0]; a=pb[ix].mean(0); b=pe[ix].mean(0); q=np.array([a[0],a[1]*b[0],a[1]*b[1]]); q=q/q.sum(); agg.append((tid,q,int(q.argmax())))
        ids=[a[0] for a in agg]; probs=np.array([a[1] for a in agg]); pred=probs.argmax(1); truth=D.drop_duplicates('trial_id').set_index('trial_id').loc[ids].class_id.values
        met,pc=evaluate(truth,pred,[0,1,2],['Correct','Error-1','Error-2']); method=model_name+'_hierarchical_end2end'; fold_rows.append({'method':method,'fold_id':fid,**met,'n_trials':len(ids)})
        pc['method']=method; pc['fold_id']=fid; per_rows.append(pc)
        for tid,t,p,pr in zip(ids,truth,pred,probs): pred_rows.append({'method':method,'fold_id':fid,'trial_id':tid,'true':int(t),'pred':int(p),'p_correct':float(pr[0]),'p_error1':float(pr[1]),'p_error2':float(pr[2])})
        cm=confusion_matrix(truth,pred,labels=[0,1,2]); cm_rows.append(pd.DataFrame(cm,index=['Correct','Error-1','Error-2'],columns=['Correct','Error-1','Error-2']).reset_index().rename(columns={'index':'true_class'}).assign(method=method,fold_id=fid))

fr=pd.DataFrame(fold_rows); pc=pd.concat(per_rows,ignore_index=True); pr=pd.DataFrame(pred_rows); cms=pd.concat(cm_rows,ignore_index=True)
fr.to_csv(OUT/'fold_results.csv',index=False); pc.to_csv(OUT/'per_class_metrics.csv',index=False); pr.to_csv(OUT/'trial_predictions.csv',index=False); cms.to_csv(OUT/'confusion_matrices.csv',index=False)
summary=fr.groupby('method')[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std']); summary.to_csv(OUT/'summary_mean_sd.csv')
# Paired Wilcoxon by fold, separately for binary and hierarchical comparisons.
base='ET_balanced_binary'; tests=[]
for method in fr.method.unique():
 if method==base: continue
 for metric in ['accuracy','balanced_accuracy','macro_f1']:
  a=fr[fr.method==base].set_index('fold_id')[metric]; b=fr[fr.method==method].set_index('fold_id')[metric]; common=a.index.intersection(b.index)
  try: W,p=wilcoxon(a.loc[common],b.loc[common],zero_method='wilcox',alternative='two-sided',method='auto')
  except Exception: W,p=np.nan,np.nan
  tests.append({'comparison':base+'_vs_'+method,'metric':metric,'W':W,'p_value':p,'n_folds':len(common)})
pd.DataFrame(tests).to_csv(OUT/'wilcoxon_vs_ET_binary.csv',index=False)
print(summary.round(6).to_string()); print('Output:',OUT)
