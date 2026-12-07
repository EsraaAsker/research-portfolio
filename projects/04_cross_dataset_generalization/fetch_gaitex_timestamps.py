import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import ast,requests,struct,csv,collections
url='https://zenodo.org/api/records/15729056/files/data.zip/content'
rows=[ast.literal_eval(x) for x in Path(_ROOT + '/reports/gaitex_zip64_target_inventory.txt').read_text().splitlines()]
rows=[r for r in rows if 'timestamps_' in r[0]]
allrows=[]
for name,comp,uncomp,off in rows:
 d=requests.get(url,headers={'Range':f'bytes={off}-{off+uncomp+512}'},timeout=120).content; fn,ex=struct.unpack_from('<HH',d,26); payload=d[30+fn+ex:30+fn+ex+uncomp].decode('utf-8','replace')
 labels=[]
 for line in payload.splitlines()[1:]:
  if line.strip():
   vals=next(csv.reader([line])); labels.append(vals[0]); allrows.append((name,vals[0],float(vals[1]),float(vals[2])))
 print(name,'n=',len(labels),'labels=',dict(collections.Counter(labels)))
print('all labels',dict(collections.Counter(x[1] for x in allrows)))
Path(_ROOT + '/reports/gaitex_timestamp_annotations.csv').write_text('file,label,start_s,end_s\n'+'\n'.join(','.join(map(str,x)) for x in allrows)+'\n',encoding='utf-8')
