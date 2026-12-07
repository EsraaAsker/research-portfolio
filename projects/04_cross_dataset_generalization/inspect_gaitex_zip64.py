import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import requests,struct
url='https://zenodo.org/api/records/15729056/files/data.zip/content'; total=17660082002; n=32*1024*1024; start=total-n
d=requests.get(url,headers={'Range':f'bytes={start}-{total-1}'},timeout=300).content
z=d.rfind(b'PK\x06\x06')
if z<0: raise SystemExit('zip64 EOCD missing')
size=struct.unpack_from('<Q',d,z+4)[0]; entries=struct.unpack_from('<Q',d,z+32)[0]; cdsize=struct.unpack_from('<Q',d,z+40)[0]; cdoff=struct.unpack_from('<Q',d,z+48)[0]
print('tail',len(d),'zip64 entries',entries,'cdsize',cdsize,'cdoff',cdoff,'start',start)
# central dir lies in requested tail; use relative offset
cs=cdoff-start; end=cs+cdsize; rows=[]
while cs<end and d[cs:cs+4]==b'PK\x01\x02':
    vals=struct.unpack_from('<4s6H3L5H2L',d,cs); fnlen,exlen,com=vals[10],vals[11],vals[12]
    fn=d[cs+46:cs+46+fnlen].decode('utf-8','replace'); extra=d[cs+46+fnlen:cs+46+fnlen+exlen]
    comp,uncomp,off=vals[8],vals[9],vals[16]; p=0
    while p+4<=len(extra):
        eid,elen=struct.unpack_from('<HH',extra,p); body=extra[p+4:p+4+elen]; p+=4+elen
        if eid==1:
            q=0
            if uncomp==0xffffffff: uncomp=struct.unpack_from('<Q',body,q)[0]; q+=8
            if comp==0xffffffff: comp=struct.unpack_from('<Q',body,q)[0]; q+=8
            if vals[16]==0xffffffff: off=struct.unpack_from('<Q',body,q)[0]; q+=8
    if any(s in fn.lower() for s in ['metadata_','xsens_imu_data_','timestamps_']) and not '/geometry/' in fn.lower(): rows.append((fn,comp,uncomp,off))
    cs+=46+fnlen+exlen+com
print('target rows',len(rows))
for r in rows[:80]: print(r)
Path(_ROOT + '/reports/gaitex_zip64_target_inventory.txt').write_text('\n'.join(map(str,rows)),encoding='utf-8')
