import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import ast, requests, struct, json, re
url='https://zenodo.org/api/records/15729056/files/data.zip/content'
rows=[]
for line in Path(_ROOT + '/reports/gaitex_zip64_target_inventory.txt').read_text().splitlines():
    x=ast.literal_eval(line)
    if 'metadata_' in x[0]: rows.append(x)
out=Path(_ROOT + '/reports/gaitex_metadata_raw'); out.mkdir(exist_ok=True)
for idx,(name,comp,uncomp,off) in enumerate(rows):
    # local file header is 30 bytes plus variable name/extra fields
    r=requests.get(url,headers={'Range':f'bytes={off}-{off+uncomp+512}'},timeout=120)
    d=r.content
    if d[:4]!=b'PK\x03\x04': print('bad',name,r.status_code); continue
    fn,ex=struct.unpack_from('<HH',d,26); payload=d[30+fn+ex:30+fn+ex+uncomp]
    p=out/(re.sub(r'[^A-Za-z0-9_.-]+','_',name))
    p.write_bytes(payload)
    try:
        obj=json.loads(payload); print(name, json.dumps(obj,ensure_ascii=False)[:1000])
    except Exception as e: print(name,'non-json',payload[:100])
