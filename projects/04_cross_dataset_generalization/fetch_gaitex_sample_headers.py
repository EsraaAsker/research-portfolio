import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import ast,requests,struct
url='https://zenodo.org/api/records/15729056/files/data.zip/content'
rows=[ast.literal_eval(x) for x in Path(_ROOT + '/reports/gaitex_zip64_target_inventory.txt').read_text().splitlines()]
targets=[r for r in rows if any(k in r[0] for k in ['metadata_austra_rd.json','timestamps_austra_rd.csv','xsens_imu_data_austra_rd.csv'])]
for name,comp,uncomp,off in targets:
    n=min(uncomp,16384); d=requests.get(url,headers={'Range':f'bytes={off}-{off+n+512}'},timeout=180).content
    fn,ex=struct.unpack_from('<HH',d,26); payload=d[30+fn+ex:30+fn+ex+n]
    print('\n###',name,'size',uncomp,'\n',payload[:12000].decode('utf-8','replace'))
