import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import re,pandas as pd
root=Path(_ROOT + '/data/phytmo/extracted/inertial/lower')
rows=[]
for f in root.glob('*/*/*.csv'):
 p=f.relative_to(root); age,sensor,name=p.parts
 m=re.match(r'([A-E])(\d{2})([A-Z]{3})([LR]?)(\d?)_(\d)\.csv$',f.name)
 if not m: continue
 G,sub,ex,leg,perf,series=m.groups();rows.append({'file':str(f),'age_group':G,'subject':f'{G}{sub}','exercise':ex,'leg':leg or 'NA','performance':int(perf) if perf else -1,'series':int(series),'sensor':sensor})
d=pd.DataFrame(rows);d.to_csv(_ROOT + '/reports/phytmo_lower_inventory.csv',index=False)
print('files',len(d),'subjects',d.subject.nunique());print(d.groupby(['exercise','performance','sensor']).size().to_string());print('subjects per exercise');print(d.groupby('exercise').subject.nunique().to_string())
