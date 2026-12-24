"""Offline descriptor signal check on fixed adjacent-frame GT crop pairs."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("appearance_probe_context",HERE/"run_study.py")
context=importlib.util.module_from_spec(spec);sys.modules[spec.name]=context;spec.loader.exec_module(context)
from appearance import descriptor


def main():
    rows=[]
    for benchmark,root,infos in context.m.datasets():
        for info in infos:
            gt=np.loadtxt(root/"gt"/info["name"]/"gt/gt.txt",delimiter=",",ndmin=2)
            gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)]
            for f in [max(1,round(info["frames"]*fraction)) for fraction in (.1,.5,.9)]:
                first=gt[gt[:,0]==f];second=gt[gt[:,0]==f+1]
                images=[cv2.imread(str(Path(info["image_dir"])/f'{frame:06}{info["extension"]}')) for frame in (f,f+1)]
                if any(image is None for image in images):raise ValueError((info["name"],f))
                hist=[]
                for records,image in zip((first,second),images):
                    current={}
                    for r in records:
                        h=descriptor(image,np.r_[r[2:4],r[2:4]+r[4:6]])
                        if h.sum()>0:current[int(r[1])]=(r,np.sqrt(h))
                    hist.append(current)
                for gid,(before,template) in hist[0].items():
                    if gid not in hist[1] or len(hist[1])<2:continue
                    after,current=hist[1][gid]
                    center=after[2:4]+after[4:6]/2
                    others=[(oid,r,h) for oid,(r,h) in hist[1].items() if oid!=gid]
                    oid,r,negative=min(others,key=lambda x:np.linalg.norm(x[1][2:4]+x[1][4:6]/2-center))
                    positive=float(np.clip(template@current,0,1))
                    different=float(np.clip(template@negative,0,1))
                    rows.append(dict(benchmark=benchmark,sequence=info["name"],frame=f,gt_id=gid,nearest_other_gt_id=oid,
                        same_identity_similarity=positive,nearest_other_similarity=different,
                        same_greater=positive>different,same_equal=abs(positive-different)<1e-7,
                        minimum_pair_visibility=min(before[8],after[8])))
            print(benchmark,info["name"],"fixed GT-crop appearance probe complete",flush=True)
    context.m.study.write_rows(context.OUT/"probe_pairs.csv",rows)
    summaries=[]
    for benchmark in ("MOT17","MOT20"):
        for visibility in ("all","<0.30",">=0.30"):
            local=[r for r in rows if r["benchmark"]==benchmark and
                   (visibility=="all" or (r["minimum_pair_visibility"]<.3)==(visibility=="<0.30"))]
            if not local:continue
            summaries.append(dict(benchmark=benchmark,visibility=visibility,pairs=len(local),
                mean_same_similarity=float(np.mean([r["same_identity_similarity"] for r in local])),
                mean_other_similarity=float(np.mean([r["nearest_other_similarity"] for r in local])),
                same_greater_pct=100*sum(r["same_greater"] for r in local)/len(local),
                near_tie_pct=100*sum(r["same_equal"] for r in local)/len(local)))
    context.m.study.write_rows(context.OUT/"probe_summary.csv",summaries)
    context.m.study.save_json(context.OUT/"probe_notes.json",dict(
        frames="10%,50%,90% and the following frame in each of eleven scenes (33 frame pairs)",
        negatives="Nearest different GT person by current-frame image-plane center distance.",
        scope="GT used offline only. Clean GT crop and one-frame change are easier than stale/misaligned tracking templates. This is not ReID accuracy, tracking performance or a threshold-selection study.",
        source_sha256=context.m.study.sha256(Path(__file__))))
    for r in summaries:print(r)


if __name__=="__main__":main()
