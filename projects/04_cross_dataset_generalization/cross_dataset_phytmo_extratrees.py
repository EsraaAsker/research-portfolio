from pathlib import Path
import json, re, warnings, hashlib
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, confusion_matrix
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[1]; KDATA=ROOT/'data/extracted/dataset'; PDATA=ROOT/'data/phytmo/extracted/inertial/lower'; OUT=ROOT/'reports'; OUT.mkdir(exist_ok=True)
KFS=148.14814814814815; PFS=100.0; WIN_K=round(2*KFS); STEP_K=round(.25*KFS); WIN_P=200; STEP_P=25; PAIR=[0,2]; N_EST=80; SEED=20260828

def stats(x):
    d1=np.diff(x,axis=1); d2=np.diff(x,axis=1,n=2); q=np.quantile(x,[.1,.25,.5,.75,.9],axis=1).T
    return np.concatenate([x.mean(1)[:,None],x.std(1)[:,None],x.min(1)[:,None],x.max(1)[:,None],np.ptp(x,axis=1)[:,None],np.sqrt(np.mean(x*x,axis=1))[:,None],d1.std(1)[:,None],d2.std(1)[:,None],q],axis=1).ravel().astype(np.float32)
def landmarks(x,n=16):
    return x[:,np.linspace(0,x.shape[1]-1,n).round().astype(int)].ravel().astype(np.float32)
def freq(x,fs):
    p=np.abs(np.fft.rfft(x-x.mean(1,keepdims=True),axis=1))**2; f=np.fft.rfftfreq(x.shape[1],1/fs); den=p[:,1:].sum(1)+1e-9
    bands=[]
    for lo,hi in [(0.5,2),(2,4),(4,8),(8,15),(15,30)]: bands.append(p[:,(f>=lo)&(f<hi)].sum(1)/den)
    return np.concatenate([np.asarray(bands).T,((p[:,1:]*f[1:]).sum(1)/den)[:,None]],axis=1).ravel().astype(np.float32)
def dpad(x,n=1):
    d=np.diff(x,axis=1,n=n); return np.pad(d,((0,0),(n,0)),mode='edge') if d.shape[1] else np.zeros_like(x)
def pair_window(w): return w if w.shape[0]==12 else w[np.r_[np.arange(0,6),np.arange(12,18)]]
def make_feature(w,kind,fs):
    z=pair_window(w); a0=z[:3]; g0=z[3:6]; a2=z[6:9]; g2=z[9:12]
    am0=np.linalg.norm(a0,axis=0)[None,:]; am2=np.linalg.norm(a2,axis=0)[None,:]; gm0=np.linalg.norm(g0,axis=0)[None,:]; gm2=np.linalg.norm(g2,axis=0)[None,:]
    kin=np.vstack([am0,am2,gm0,gm2,dpad(am0),dpad(am2),dpad(gm0),dpad(gm2),dpad(am0,2),dpad(am2,2)])
    rel=np.vstack([a0-a2,g0-g2,am0-am2,gm0-gm2])
    c0=np.corrcoef(am0[0],am2[0])[0,1]; c1=np.corrcoef(gm0[0],gm2[0])[0,1]
    coord=np.array([c0 if np.isfinite(c0) else 0,c1 if np.isfinite(c1) else 0,np.sqrt(np.mean((am0-am2)**2)),np.sqrt(np.mean((gm0-gm2)**2))],dtype=np.float32)
    traj=np.vstack([np.cumsum(gm0,axis=1)/fs,np.cumsum(gm2,axis=1)/fs,np.cumsum(gm0-gm2,axis=1)/fs]); traj=traj/(np.max(np.abs(traj),axis=1,keepdims=True)+1e-8)
    groups={'raw':np.concatenate([stats(z),landmarks(z)]),'kinematic':np.concatenate([stats(kin),landmarks(kin)]),'relative_coordination':np.concatenate([stats(rel),landmarks(rel),coord]),'trajectory_shape':np.concatenate([stats(traj),landmarks(traj)]),'frequency':np.concatenate([freq(z,fs),freq(kin,fs),freq(rel,fs)])}
    groups['best_combination']=np.concatenate([groups['raw'],groups['kinematic'],groups['relative_coordination'],groups['trajectory_shape'],groups['frequency']]); return groups[kind].astype(np.float32)
def signal_windows(a,fs):
    win=round(2*fs); step=round(.25*fs); out=[]
    for st in ([0] if a.shape[1]<win else range(0,max(1,a.shape[1]-win+1),step)):
        z=a[:,st:min(st+win,a.shape[1])]
        if z.shape[1]<win: z=np.concatenate([z,np.repeat(z[:,-1:],win-z.shape[1],axis=1)],axis=1)
        out.append((z,st,min(st+win,a.shape[1])))
    return out
def resample_channels(x,src,dur=None):
    if x.shape[1]<2:return x
    if dur is None: dur=(x.shape[1]-1)/src
    n=max(2,int(round(dur*src))+1); t=np.linspace(0,dur,x.shape[1]); tt=np.linspace(0,dur,n)
    return np.vstack([np.interp(tt,t,x[c]) for c in range(x.shape[0])])
def kneepad_records():
    R=[]
    for p in sorted(KDATA.glob('Subject_*/[0-5]/Trial_*/imu.npy')):
        su,la,tr=p.relative_to(KDATA).parts[:3]; im=np.load(p,allow_pickle=False)
        if im.ndim!=2 or im.shape[0]!=48 or im.shape[1]==0: continue
        y={0:0,1:1,2:1,3:2,4:3,5:3}[int(la)]; x=im[np.r_[np.arange(0,6),np.arange(12,18)]]
        R.append({'dataset':'KneE-PAD','trial':f'{su}/{la}/{tr}','subject':su,'y':y,'raw_label':int(la),'fs':KFS,'x':x})
    return R
def phytmo_records():
    R=[]
    for age in 'ABCDE':
        files={}
        for loc in ['Lthigh','Lshin']:
            for f in (PDATA/age/loc).glob('*.csv'):
                m=re.match(r'[A-E](\d{2})(SQT|KFE)([LR]?)(\d?)_(\d)\.csv$',f.name)
                if m:
                    sub,ex,leg,perf,ser=m.groups(); files.setdefault((age+sub,ex,leg,perf,ser),{})[loc]=f
        for (sub,ex,leg,perf,ser),fsd in files.items():
            if perf not in ('0','1') or 'Lthigh' not in fsd or 'Lshin' not in fsd: continue
            try:
                a=pd.read_csv(fsd['Lthigh']); b=pd.read_csv(fsd['Lshin']); n=min(len(a),len(b));
                cols=['Accelerometer X (g)','Accelerometer Y (g)','Accelerometer Z (g)','Gyroscope X (deg/s)','Gyroscope Y (deg/s)','Gyroscope Z (deg/s)']
                # Canonical six-channel block is Acc XYZ then Gyro XYZ for each PHYTMO sensor.
                x=np.vstack([a[cols].to_numpy()[:n].T,b[cols].to_numpy()[:n].T]); y=0 if ex=='SQT' and perf=='0' else 1 if ex=='SQT' else 2 if perf=='0' else 3
                R.append({'dataset':'PHYTMO','trial':f'{sub}/{ex}/{leg or "NA"}/{perf}/{ser}','subject':sub,'y':y,'raw_label':f'{ex}{perf}','fs':PFS,'x':x})
            except Exception: continue
    return R
CACHE_DIR=ROOT/'reports'/'_cross_dataset_feature_cache'; CACHE_DIR.mkdir(exist_ok=True)
def build_matrix(records,kind):
    X=[]; meta=[]
    for r in records:
        key=hashlib.sha1((r['dataset']+'|'+r['trial']+'|'+kind).encode()).hexdigest(); cp=CACHE_DIR/(key+'.npz')
        if cp.exists():
            q=np.load(cp,allow_pickle=False); feats=q['feats']; starts=q['starts']; ends=q['ends']
        else:
            vals=[(make_feature(w,kind,r['fs']),st,en) for w,st,en in signal_windows(r['x'],r['fs'])]
            feats=np.stack([v[0] for v in vals]).astype('float32'); starts=np.array([v[1] for v in vals],dtype='int32'); ends=np.array([v[2] for v in vals],dtype='int32'); np.savez_compressed(cp,feats=feats,starts=starts,ends=ends)
        for j in range(len(feats)):
            X.append(feats[j]); meta.append({'dataset':r['dataset'],'trial':r['trial'],'subject':r['subject'],'y':r['y'],'raw_label':r['raw_label'],'window_index':j,'start_sample':int(starts[j]),'end_sample':int(ends[j])})
    return np.vstack(X),pd.DataFrame(meta)
def evaluate(train_records,test_records,kind,fold,experiment):
    Xtr,mtr=build_matrix(train_records,kind); Xte,mte=build_matrix(test_records,kind); k=min(120,Xtr.shape[1])
    pipe=Pipeline([('imp',SimpleImputer(strategy='median')),('sel',SelectKBest(f_classif,k=k)),('model',ExtraTreesClassifier(n_estimators=N_EST,min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=1))])
    fitkw={}
    if experiment=='E4_balanced_combined_train':
        ds=mtr.dataset.to_numpy(); nk=max(1,(ds=='KneE-PAD').sum()); npy=max(1,(ds=='PHYTMO').sum()); fitkw['model__sample_weight']=np.where(ds=='KneE-PAD',0.5/nk,0.5/npy)
    pipe.fit(Xtr,mtr.y.to_numpy(),**fitkw); pr=pipe.predict_proba(Xte); full=np.zeros((len(pr),4))
    for j,c in enumerate(pipe.classes_): full[:,int(c)]=pr[:,j]
    wm=mte.copy(); [wm.__setitem__(f'p{c}',full[:,c]) for c in range(4)]
    rows=[]
    for rid,g in wm.groupby('trial',sort=True):
        p=g[[f'p{c}' for c in range(4)]].mean().to_numpy(); y=int(g.y.iloc[0]); pred=int(p.argmax()); rows.append({'experiment':experiment,'fold':fold,'dataset':g.dataset.iloc[0],'trial':rid,'subject':g.subject.iloc[0],'y':y,'pred':pred,'confidence':float(p[pred]),'n_windows':len(g),**{f'p{c}':float(p[c]) for c in range(4)}})
    return pd.DataFrame(rows)
def metrics(df,experiment,fold):
    y=df.y; p=df.pred; sq=df[df.y.isin([0,1])]; ys=(sq.y==1).astype(int); ps=(sq.pred==1).astype(int)
    return {'experiment':experiment,'fold':fold,'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro'),'squat_correct_recall':recall_score(ys,ps,pos_label=0,zero_division=0),'squat_error_recall':recall_score(ys,ps,pos_label=1,zero_division=0),'correct_to_error':int(((ys==0)&(ps==1)).sum()),'error_to_correct':int(((ys==1)&(ps==0)).sum()),'n_trials':len(df)}
K=kneepad_records(); P=phytmo_records();
ids=np.arange(len(K)); ky=np.array([r['y'] for r in K]); folds=list(RepeatedStratifiedKFold(n_splits=10,n_repeats=2,random_state=SEED).split(ids,ky))
manifest={'KneE_PAD_records':len(K),'PHYTMO_records':len(P),'fixed_sensor_pair':[0,2],'KneE_PAD_sensor_blocks':'raw blocks 0 and 2, six channels each, Acc XYZ then Gyro XYZ','PHYTMO_sensors':'left thigh + left shin CSVs, Acc XYZ then Gyro XYZ','PHYTMO_label_mapping':{'SQT/performance0':0,'SQT/performance1':1,'KFE/performance0':2,'KFE/performance1':3},'PHYTMO_mapping_note':'proxy mapping; not asserted identical to KneE-PAD clinical labels','KneE_PAD_fs':KFS,'PHYTMO_fs':PFS,'window_seconds':2,'stride_seconds':.25,'classifier':'ExtraTrees n_estimators=80, min_samples_leaf=2, class_weight=balanced','feature_selection':'median imputation and SelectKBest(k=min(120,d)) fit only on each training partition','aggregation':'mean window probability at trial level','folds':'RepeatedStratifiedKFold 10x2, seed 20260828'}
(OUT/'cross_dataset_extratrees_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
# E1, E3, and E2 use only fixed train/test partitioning; PHYTMO is never in KneE-PAD outer test.
all_metrics=[]; all_preds=[]; kinds=['best_combination']
for kind in kinds:
    for fold,(tr,te) in enumerate(folds,1):
        trK=[K[i] for i in tr]; teK=[K[i] for i in te]
        for exp,trR,teR in [('E1_KneE-PAD_only',trK,teK),('E3_combined_train',trK+P,teK),('E4_balanced_combined_train',trK+P,teK)]:
            o=evaluate(trR,teR,kind,fold,exp); all_preds.append(o); all_metrics.append(metrics(o,exp,fold))
# E2 PHYTMO subject-held-out diagnostic.
if len(P)>=20:
    pi=np.arange(len(P)); pg=np.array([r['subject'] for r in P]);
    for fold,(tr,te) in enumerate(GroupKFold(5).split(pi,[r['y'] for r in P],pg),1):
        o=evaluate([P[i] for i in tr],[P[i] for i in te],'best_combination',fold,'E2_PHYTMO_subject_held_out'); all_preds.append(o); all_metrics.append(metrics(o,'E2_PHYTMO_subject_held_out',fold))
met=pd.DataFrame(all_metrics); pred=pd.concat(all_preds,ignore_index=True); met.to_csv(OUT/'cross_dataset_extratrees_fold_metrics.csv',index=False); pred.to_csv(OUT/'cross_dataset_extratrees_trial_predictions.csv',index=False)
# Confusion matrices are saved for every experiment/fold and pooled.
for exp,g in pred.groupby('experiment'):
    cm=confusion_matrix(g.y,g.pred,labels=[0,1,2,3]); pd.DataFrame(cm,index=['SC','SE','EC','EE'],columns=['SC','SE','EC','EE']).to_csv(OUT/f'cross_dataset_extratrees_{exp}_confusion.csv')
for exp,g in pred.groupby(['experiment','fold']):
    name,fold=exp; cm=confusion_matrix(g.y,g.pred,labels=[0,1,2,3]); pd.DataFrame(cm,index=['SC','SE','EC','EE'],columns=['SC','SE','EC','EE']).to_csv(OUT/f'cross_dataset_extratrees_{name}_fold{fold}_confusion.csv')
summary=met.groupby('experiment')[['accuracy','balanced_accuracy','macro_f1','squat_correct_recall','squat_error_recall','correct_to_error','error_to_correct']].agg(['mean','std']).round(6); summary.to_csv(OUT/'cross_dataset_extratrees_summary.csv')
# Paired Wilcoxon E3 vs E1 on the same 20 KneE-PAD folds.
a=met[met.experiment=='E1_KneE-PAD_only'].set_index('fold'); b=met[met.experiment=='E3_combined_train'].set_index('fold'); c=met[met.experiment=='E4_balanced_combined_train'].set_index('fold'); wr=[]
for metric in ['accuracy','balanced_accuracy','macro_f1','squat_correct_recall','squat_error_recall']:
    st,p=wilcoxon(a[metric],b[metric],method='auto'); wr.append({'comparison':'E3_combined_train vs E1_KneE-PAD_only','metric':metric,'E1_mean':a[metric].mean(),'E3_mean':b[metric].mean(),'mean_difference':(b[metric]-a[metric]).mean(),'statistic':st,'p_value':p})
for metric in ['accuracy','balanced_accuracy','macro_f1','squat_correct_recall','squat_error_recall']:
    st,p=wilcoxon(a[metric],c[metric],method='auto'); wr.append({'comparison':'E4_balanced_combined_train vs E1_KneE-PAD_only','metric':metric,'E1_mean':a[metric].mean(),'E4_mean':c[metric].mean(),'mean_difference':(c[metric]-a[metric]).mean(),'statistic':st,'p_value':p})
pd.DataFrame(wr).to_csv(OUT/'cross_dataset_extratrees_paired_wilcoxon.csv',index=False)
print(summary.to_string()); print(pd.DataFrame(wr).to_string(index=False))
