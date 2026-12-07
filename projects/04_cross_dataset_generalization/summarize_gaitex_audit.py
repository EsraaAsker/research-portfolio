import os
_ROOT = os.environ.get('KNEEPAD_ROOT', 'kneepad_project')
_WORK = os.environ.get('KNEEPAD_WORK', 'work')
from pathlib import Path
import ast,re,json,collections
rows=[ast.literal_eval(x) for x in Path(_ROOT + '/reports/gaitex_zip64_target_inventory.txt').read_text().splitlines()]
paths=[r[0] for r in rows]
meta=[p for p in paths if 'metadata_' in p]; raw=[p for p in paths if 'xsens_imu_data_' in p and 'segment_registered' not in p]; ts=[p for p in paths if 'timestamps_' in p]
print('metadata entries',len(meta),'raw imu entries',len(raw),'timestamps',len(ts))
subjects=sorted({p.split('/')[1] for p in meta}); print('subjects',len(subjects),subjects)
for typ,arr in [('metadata',meta),('raw',raw),('timestamps',ts)]: print(typ,'task counts',collections.Counter(p.split('/')[2] for p in arr))
print('raw names',sorted({p.split('/')[-1].split('_'+p.split('/')[1]+'_')[0] for p in raw}))
print('paths sample',paths[:5])
# Show downloaded metadata object keys and exact IMU mapping
mfiles=sorted(Path(_ROOT + '/reports/gaitex_metadata_raw').glob('*.json'))
if mfiles:
 d=json.loads(mfiles[0].read_text()); print('metadata keys',list(d)); print('inverse kinematics map',[(k,v.get('imu_name')) for k,v in d['inverse_kinematics'].items()])
