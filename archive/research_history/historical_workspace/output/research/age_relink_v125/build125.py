from pathlib import Path
H=Path(__file__).resolve().parent
s=(H.parent/'frozen_validation_v96/features96.py').read_text()
anchor="f-s['last_seen']-1>int(self.fps)"
assert s.count(anchor)==1
s=s.replace(anchor,"f-s['last_seen']-1>self.max_source_missed")
(H/'stream125.py').write_text('"""Original V95 Stream with configurable re-link-only source lifetime."""\n'+s)
print('Generated stream125.py: only candidate lifetime condition changed')
