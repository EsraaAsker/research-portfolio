import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import re,json,random,math
import numpy as np,pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold,GroupKFold
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,recall_score
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
ROOT=Path(_ROOT);KDATA=ROOT/'data/extracted/dataset';PDATA=ROOT/'data/phytmo/extracted/inertial/lower';O=ROOT/'reports';O.mkdir(exist_ok=True)
SEED=20260829;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(4);FS=100;WIN=200;STEP=25;EPOCHS=3;BATCH=128
# PHYTMO harmonization: SQT0/1 -> KneE-PAD Squat Correct/Error; KFE0/1 -> Extension Correct/Error proxy.
# This is an exercise-family proxy, not a claim of identical clinical protocol.
def interp_resample(x,t,n=WIN):
 t=np.asarray(t);x=np.asarray(x);tt=np.linspace(t[0],t[-1],max(2,int(round((t[-1]-t[0])*FS))+1));out=np.vstack([np.interp(tt,np.linspace(t[0],t[-1],x.shape[0]),x[:,c]) for c in range(x.shape[1])]).T
 return out

def norm_window(x):
 x=x.astype('float32');return ((x-x.mean(0))/(x.std(0)+1e-5)).T

def make_windows(x):
 if len(x)<WIN:x=np.pad(x,((0,WIN-len(x)),(0,0)),mode='edge')
 out=[]
 for s in range(0,max(1,len(x)-WIN+1),STEP):
  z=x[s:s+WIN]
  if len(z)<WIN:z=np.pad(z,((0,WIN-len(z)),(0,0)),mode='edge')
  out.append(norm_window(z))
 return out

def kneepad_records():
 R=[]
 for p in sorted(KDATA.glob('Subject_*/[0-5]/Trial_*/imu.npy')):
  su,la,tr=p.relative_to(KDATA).parts[:3];im=np.load(p,allow_pickle=False)
  if im.ndim!=2 or im.shape[0]!=48 or im.shape[1]==0:continue
  # fixed pair 0 and 2 in official raw sensor-block ordering; canonical affected-side mapping is not applied here because p02 baseline is raw-index fixed.
  x=np.vstack([im[0:6],im[12:18]]).T
  # KneE-PAD sampling is ~148.15 Hz; resample each channel to 100 Hz over duration.
  tt=np.arange(x.shape[0])/148.148148148;dur=tt[-1] if len(tt)>1 else 2;new=np.linspace(0,dur,max(WIN,int(round(dur*FS))+1));x=np.vstack([np.interp(new,tt,x[:,c]) for c in range(12)]).T
  y={0:0,1:1,2:1,3:2,4:3,5:3}[int(la)];rid=f'{su}/{la}/{tr}';ws=make_windows(x);R.append({'dataset':'KneE-PAD','trial':rid,'subject':su,'y':y,'windows':ws[:12]})
 return R

def phytmo_records():
 R=[]
 for age in 'ABCDE':
  files={}
  for f in (PDATA/age).glob('Lthigh/*.csv'):
   m=re.match(r'[A-E](\d{2})(SQT|KFE)([LR]?)(\d?)_(\d)\.csv$',f.name)
   if not m:continue
   sub,ex,leg,perf,ser=m.groups();key=(age+sub,ex,leg,perf,ser);files[key]={ 'thigh':f }
  for f in (PDATA/age).glob('Lshin/*.csv'):
   m=re.match(r'[A-E](\d{2})(SQT|KFE)([LR]?)(\d?)_(\d)\.csv$',f.name)
   if not m:continue
   sub,ex,leg,perf,ser=m.groups();key=(age+sub,ex,leg,perf,ser)
   if key not in files:files[key]={'thigh':None}
   files[key]['shin']=f
  for (sub,ex,leg,perf,ser),fs in files.items():
   if not fs.get('thigh') or not fs.get('shin') or perf not in ('0','1'):continue
   try:
    a=pd.read_csv(fs['thigh']);b=pd.read_csv(fs['shin']);n=min(len(a),len(b));cols=['Gyroscope X (deg/s)','Gyroscope Y (deg/s)','Gyroscope Z (deg/s)','Accelerometer X (g)','Accelerometer Y (g)','Accelerometer Z (g)'];x=np.hstack([a[cols].to_numpy()[:n],b[cols].to_numpy()[:n]]);t=a['Time (s)'].to_numpy()[:n];new=np.linspace(t[0],t[-1],max(WIN,int(round((t[-1]-t[0])*FS))+1));xr=np.vstack([np.interp(new,t,x[:,c]) for c in range(12)]).T;y=0 if ex=='SQT' and perf=='0' else 1 if ex=='SQT' else 2 if perf=='0' else 3;rid=f'{sub}/{ex}/{leg or "NA"}/{perf}/{ser}';R.append({'dataset':'PHYTMO','trial':rid,'subject':sub,'y':y,'windows':make_windows(xr)[:12]})
   except Exception:pass
 return R
class WDS(Dataset):
 def __init__(self,X,y):self.X=torch.tensor(np.asarray(X),dtype=torch.float32);self.y=torch.tensor(y,dtype=torch.long)
 def __len__(self):return len(self.y)
 def __getitem__(self,i):return self.X[i],self.y[i]
class CNN1D(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Conv1d(12,32,7,padding=3),nn.ReLU(),nn.MaxPool1d(4),nn.Conv1d(32,64,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1));self.fc=nn.Linear(64,4)
 def forward(self,x):return self.fc(self.net(x).squeeze(-1))
class CNNBiLSTM(nn.Module):
 def __init__(self):super().__init__();self.c=nn.Sequential(nn.Conv1d(12,32,7,padding=3),nn.ReLU(),nn.MaxPool1d(4));self.r=nn.LSTM(32,32,bidirectional=True,batch_first=True);self.fc=nn.Linear(64,4)
 def forward(self,x):z=self.c(x).transpose(1,2);z,_=self.r(z);return self.fc(z[:,-1])
class SmallTransformer(nn.Module):
 def __init__(self):super().__init__();self.p=nn.Conv1d(12,32,8,stride=8);enc=nn.TransformerEncoderLayer(32,4,64,batch_first=True);self.e=nn.TransformerEncoder(enc,2);self.fc=nn.Linear(32,4)
 def forward(self,x):z=self.p(x).transpose(1,2);return self.fc(self.e(z).mean(1))
ARCH={'1D-CNN':CNN1D,'CNN-BiLSTM':CNNBiLSTM,'Small-Temporal-Transformer':SmallTransformer}
def build(r,ids):
 X=[];y=[];groups=[]
 for i in ids:
  for w in r[i]['windows']:X.append(w);y.append(r[i]['y']);groups.append(r[i]['trial'])
 return np.asarray(X),np.asarray(y),groups
def train_predict(model,Xtr,ytr,Xte):
 dl=DataLoader(WDS(Xtr,ytr),BATCH,shuffle=True);opt=torch.optim.Adam(model.parameters(),lr=1e-3);loss=nn.CrossEntropyLoss()
 model.train()
 for _ in range(EPOCHS):
  for xb,yb in dl:opt.zero_grad();loss(model(xb),yb).backward();opt.step()
 model.eval();out=[]
 with torch.no_grad():
  for i in range(0,len(Xte),BATCH):out.append(torch.softmax(model(torch.tensor(Xte[i:i+BATCH],dtype=torch.float32)),1).numpy())
 return np.vstack(out)
def trial_eval(train_r,train_ids,test_r,test_ids,arch):
 Xtr,ytr,_=build(train_r,train_ids);Xte,yte,g=build(test_r,test_ids);P=train_predict(ARCH[arch](),Xtr,ytr,Xte);df=pd.DataFrame(P,columns=['p0','p1','p2','p3']);df['trial']=g;df['y']=yte;out=[]
 for rid,z in df.groupby('trial'):p=z[['p0','p1','p2','p3']].mean().to_numpy();out.append({'trial':rid,'y':int(z.y.iloc[0]),'pred':int(p.argmax()),'confidence':float(p.max())})
 o=pd.DataFrame(out);return o
K=kneepad_records();P=phytmo_records();json.dump({'KneE_PAD_records':len(K),'PHYTMO_records':len(P),'PHYTMO_exercises':['SQT','KFE'],'mapping':{'SQT0':0,'SQT1':1,'KFE0':2,'KFE1':3},'sample_rate_hz':100,'window_samples':200,'stride_samples':25,'architectures':list(ARCH),'epochs':EPOCHS},open(O/'cross_dataset_manifest.json','w'),indent=2)
results=[];preds=[]
# E1 exact fixed 20-fold Trial-held-out on KneE-PAD.
ids=np.arange(len(K));yy=np.array([x['y'] for x in K]);folds=list(RepeatedStratifiedKFold(n_splits=10,n_repeats=2,random_state=20260828).split(ids,yy))
for arch in ARCH:
 for fold,(tr,te) in enumerate(folds,1):
  o=trial_eval(K,tr,K,te,arch);m={'experiment':'E1_KneE-PAD_only','architecture':arch,'fold':fold,'accuracy':accuracy_score(o.y,o.pred),'balanced_accuracy':balanced_accuracy_score(o.y,o.pred),'macro_f1':f1_score(o.y,o.pred,average='macro')};results.append(m);o['experiment']='E1_KneE-PAD_only';o['architecture']=arch;o['fold']=fold;preds.append(o)
# E2 PHYTMO subject-held-out diagnostic (no PHYTMO fixed trial folds exist); 5 group folds.
if len(P)>=20:
 ids=np.arange(len(P));groups=np.array([x['subject'] for x in P]);gkf=GroupKFold(5)
 for arch in ARCH:
  for fold,(tr,te) in enumerate(gkf.split(ids,[x['y'] for x in P],groups),1):
   o=trial_eval(P,tr,P,te,arch);results.append({'experiment':'E2_PHYTMO_subject_held_out','architecture':arch,'fold':fold,'accuracy':accuracy_score(o.y,o.pred),'balanced_accuracy':balanced_accuracy_score(o.y,o.pred),'macro_f1':f1_score(o.y,o.pred,average='macro')})
# Cross-dataset: train on one dataset, test the other; only shared proxy labels.
for arch in ARCH:
 for name,trr,ter in [('K_to_P','KneE-PAD','PHYTMO'),('P_to_K','PHYTMO','KneE-PAD')]:
  trdata=K if trr=='KneE-PAD' else P;tedata=P if ter=='PHYTMO' else K;o=trial_eval(trdata,np.arange(len(trdata)),tedata,np.arange(len(tedata)),arch);results.append({'experiment':name+'_cross_dataset','architecture':arch,'fold':1,'accuracy':accuracy_score(o.y,o.pred),'balanced_accuracy':balanced_accuracy_score(o.y,o.pred),'macro_f1':f1_score(o.y,o.pred,average='macro')})
# E3 combined: train on combined records, evaluate KneE-PAD outer folds with PHYTMO train records only; domain shift diagnostic.
C=K+P
for arch in ARCH:
 for fold,(tr,te) in enumerate(folds,1):
  # keep KneE test fold isolated; PHYTMO records are training-only.
  train_ids=list(tr)+list(range(len(K),len(C)));test_ids=list(te);o=trial_eval(C,train_ids,C,test_ids,arch);results.append({'experiment':'E3_combined_test_KneE-PAD','architecture':arch,'fold':fold,'accuracy':accuracy_score(o.y,o.pred),'balanced_accuracy':balanced_accuracy_score(o.y,o.pred),'macro_f1':f1_score(o.y,o.pred,average='macro')})
res=pd.DataFrame(results);res.to_csv(O/'cross_dataset_dl_fold_metrics.csv',index=False);res.groupby(['experiment','architecture']).agg({'accuracy':['mean','std'],'balanced_accuracy':['mean','std'],'macro_f1':['mean','std']}).reset_index().to_csv(O/'cross_dataset_dl_summary.csv',index=False);print(res.groupby(['experiment','architecture'])[['accuracy','balanced_accuracy','macro_f1']].mean().to_string())
