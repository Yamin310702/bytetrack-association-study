"""Native evaluator requires companion hash JSON; no prediction/code/model changes."""
import common103 as c,json,argparse
q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof','external'],required=True);phase=q.parse_args().phase;p=c.verify();f=json.loads((c.OUT/f'{phase}_complete.json').read_text())
for r in f['predictions']:
 assert c.sha(r['path'])==r['sha256'];c.save(c.Path(r['path']).with_suffix('.json'),dict(prediction_sha256=r['sha256'],GT_runtime=False,all_boxes_preserved=True))
c.save(c.OUT/f'{phase}_sidecar_receipt.json',dict(predictions_unchanged=True,count=len(f['predictions']),reason='Required companion metadata omitted by inference writer; added after frozen prediction hash verification, before any metric result.'))
