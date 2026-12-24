"""Explicit trade-off comparator: validation minimum Frag, not guarded winner."""
import run as r
import json,csv
ROOT=r.OUT;r.OUT=r.HERE/'results_fragfirst'
def variants():return [dict(name='gap1_iou50',gap=1,low_iou=.5,high_iou=.3),dict(name='gap0_iou50',gap=0,low_iou=.5,high_iou=.3)]
def freeze():
    rows={}
    for folder in [ROOT,r.HERE/'results_stage2']:
        for x in csv.DictReader((folder/'tracking/validation/combined_metrics.csv').open()):
            if x['variant'] in rows:
                for k in ['Frag','FN','FP','IDSW','IDF1','HOTA']:assert x[k]==rows[x['variant']][k]
            rows[x['variant']]=x
    winner=min(rows.values(),key=lambda x:(int(x['Frag']),-float(x['HOTA']),-float(x['IDF1']),int(x['FN']),int(x['FP'])))
    assert winner['variant']=='gap0_iou50'
    old=json.loads((ROOT/'plan.json').read_text());plan=dict(old,variants=variants(),
        selection='Supplemental diagnostic comparator: minimum validation Frag over all36 distinct settings;ties HOTA,IDF1,FN,FP. Does not satisfy original FN/HOTA guard;not promoted as balanced winner.',
        evaluation='Only validation minimum-Frag comparator and baseline; frozen before this additional evaluation; no evaluation-driven threshold adjustment.',
        purpose='User asks to reduce Frag; explicitly measure the cost of the best raw-Frag setting separately from guarded winner.',
        baseline='gap1_iou50',validation_unique_settings=len(rows),validation_only_choice=winner,
        earlier_balanced_evaluation_already_seen=True,development_only=True)
    path=r.OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:r.save(path,plan)
    layout=json.loads((r.c.OUT/'layout.json').read_text());layout['OUT']=str(r.OUT);r.save(r.OUT/'layout.json',layout)
    selection=dict(winner=winner,baseline=rows['gap1_iou50'],not_guarded_winner=True,selected_on='validation minimumFrag only; chosen before this comparator evaluation')
    path=r.OUT/'selection.json'
    if path.exists():assert json.loads(path.read_text())==selection
    else:r.save(path,selection)
    frozen=r.OUT/'selection_frozen.json';value=dict(sha256=r.digest(path))
    if frozen.exists():assert json.loads(frozen.read_text())==value
    else:r.save(frozen,value)
    return plan
r.variants=variants;r.freeze=freeze
if __name__=='__main__':freeze();r.main('evaluation')
