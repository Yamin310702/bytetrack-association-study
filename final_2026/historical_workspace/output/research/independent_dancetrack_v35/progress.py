from pathlib import Path
import json
b=Path(__file__).resolve().parent;r=b/'results';status=json.loads((r/'pipeline_status.json').read_text());files=list((r/'cache').glob('*.json'));frames=sum(json.loads(p.read_text())['frames'] for p in files);print('STAGE',status['stage'],'CACHE',len(files),'/19','cachedframes',frames,'/18990','TRACKER_OUTPUTS',len(list((r/'trackers').glob('*/data/*.json'))),'/152')
for p in sorted(b.glob(('cache' if status['stage']=='cache' else 'replay')+'_*.log')):
 lines=p.read_text().splitlines();print(p.name,lines[-1] if lines else '(starting)')
print('pipeline', '\n'.join((b/'pipeline.log').read_text().splitlines()[-3:]))
