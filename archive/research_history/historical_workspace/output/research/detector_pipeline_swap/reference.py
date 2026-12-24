"""Audited evaluation of archived official tracker outputs on the same GT window."""
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('swap_reference_context',HERE/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)

def main():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());infos=[];provenance={}
    for scene,s in split.items():
        infos.append(dict(name=scene,frames=s['validation_frames'],fps=s['fps']))
        source=c.ARCHIVE/'trackers/full_bytetrack/data'/(scene+'.txt')
        target=c.OUT/'MOT17/trackers/official_reference/data'/(scene+'.txt')
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
        cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        c.m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(target),cache_sha256=c.m.study.sha256(cache),
            archived_original_detection_sha256=json.loads((c.ARCHIVE/'cache_info.json').read_text())[scene]['cache_sha256'],
            note='Archived official tracker pipeline, not rerun. Normalized .10+ detector cache represents the common eligible detector boxes; official input archive .01 candidates were filtered internally. Tracker rules/output filtering differ from custom tracker.'))
        provenance[str(source)]=c.m.study.sha256(source)
    c.m.VARIANTS=('official_reference',)
    rows=c.c.evaluation.evaluate(c.OUT,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',infos)
    c.c.write(c.OUT/'reference_metrics.csv',rows)
    c.m.study.save_json(c.OUT/'reference_provenance.json',dict(archived_outputs_not_replayed=True,source_hashes=provenance,
        same_GT_windows=True,audited_identity=True,reference_scope='Tracker pipeline reference, including differing Kalman state, assignment settings, lifecycle and output filters. Not an isolated matching-rule ablation.'))
    print(rows[-1])

if __name__=='__main__':main()
