"""Declared supplemental validation search after stage1 found no guarded improvement."""
import run as r
import argparse,json
from pathlib import Path
ROOT=r.OUT;r.OUT=r.HERE/'results_stage2'
def variants():
    vv=[]
    for high in [.15,.2,.25,.3,.35]:
        for gap in [0,1]:
            for low in [.4,.5]:
                name=f'gap{gap}_iou{round(low*100):02d}'+('' if high==.3 else f'_hi{round(high*100):02d}')
                vv.append(dict(name=name,gap=gap,low_iou=low,high_iou=high))
    return vv
def freeze():
    old=json.loads((ROOT/'plan.json').read_text());plan=dict(old,variants=variants(),
        fixed='Same V12 weights/detections/KF/neural heads/birth/lifecycle. Low stage and high+confirmation IoU gates varied.',
        reason='Stage1 validation only found Frag57 at gap0_iou50 but FN+27,HOTA-.166;no nonbaseline setting passed guards.',
        stage1_selection_sha256=r.digest(ROOT/'selection.json'),stage1_plan_sha256=r.digest(ROOT/'plan.json'),
        adaptive_development_search=True,search_note='Supplemental 20-point validation grid declared before its results. No expanded-grid evaluation until frozen selection. Both stages are development, not untouched test.')
    path=r.OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:r.save(path,plan)
    layout=json.loads((r.c.OUT/'layout.json').read_text());layout['OUT']=str(r.OUT);r.save(r.OUT/'layout.json',layout)
    return plan
r.variants=variants;r.freeze=freeze
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--step',choices=['run','report'],required=True);p.add_argument('--phase',choices=['validation','evaluation'],default='validation');a=p.parse_args()
    if a.step=='run':r.main(a.phase)
    else:
        import importlib.util
        spec=importlib.util.spec_from_file_location('fragmentation_report',r.HERE/'report.py');report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
        report.OUT=r.OUT;report.main()
