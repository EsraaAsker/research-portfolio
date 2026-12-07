import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import requests, struct
url='https://zenodo.org/api/records/15729056/files/data.zip/content'
total=17_660_082_002
n=16*1024*1024
start=total-n
r=requests.get(url,headers={'Range':f'bytes={start}-{total-1}'},timeout=180)
print('status',r.status_code,'bytes',len(r.content),'content-range',r.headers.get('content-range'))
data=r.content
sig=b'PK\x05\x06'; pos=data.rfind(sig)
if pos<0: raise SystemExit('EOCD not found in range')
_,disk,cdisk,n1,n2,cdsize,cdoff,comlen=struct.unpack_from('<4s4H2LH',data,pos)
print('entries',n2,'central_size',cdsize,'central_offset',cdoff,'comment_len',comlen)
cs= data.find(b'PK\x01\x02')
rows=[]
while cs>=0 and cs < len(data):
    if cs+46>len(data): break
    vals=struct.unpack_from('<4s6H3L5H2L',data,cs)
    if vals[0]!=b'PK\x01\x02': break
    fnlen,exlen,com=vals[10],vals[11],vals[12]
    fn=data[cs+46:cs+46+fnlen].decode('utf-8','replace')
    rows.append((fn,vals[8],vals[9],vals[14]))
    cs += 46+fnlen+exlen+com
print('parsed',len(rows))
for row in rows[:200]: print(row)
Path(_ROOT + '/reports/gaitex_zip_inventory.txt').write_text('\n'.join(map(str,rows)),encoding='utf-8')
