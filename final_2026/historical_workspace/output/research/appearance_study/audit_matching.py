"""Observe how often appearance changes eligible assignments; no decisions changed."""
from collections import Counter
import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("appearance_audit_context",HERE/"run_study.py")
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
import appearance as app


def main():
    real=app.ranked_assign
    summaries=[]
    for benchmark,root,infos in c.m.datasets():
        for info in infos:
            scene=info["name"]
            with np.load(root/"cache"/(scene+".npz")) as d:boxes,offsets=d["boxes"],d["offsets"]
            with np.load(c.OUT/"features"/(benchmark+"_"+scene+".npz")) as d:hist=d["histograms"]
            tracker=app.create(.25,info["fps"])
            counts=Counter();state={"frame":0,"high_calls":0}
            def observe(tracks,detections,predictions,min_iou,min_scores,features,weight):
                result=real(tracks,detections,predictions,min_iou,min_scores,features,weight)
                if state["frame"]!=tracker.frame:
                    state.update(frame=tracker.frame,high_calls=0)
                if min_iou==.30:
                    state["high_calls"]+=1
                    if state["high_calls"]==1:
                        return result  # Diagnostic joint pass, not an actual priority assignment.
                if not tracks or not detections:return result
                overlaps=c.m.original.iou_matrix(np.stack([predictions[t.id] for t in tracks]),np.stack([d.xyxy for d in detections]))
                allowed=(overlaps>=min_iou)&(np.array([d.score for d in detections])[None]>=np.asarray(min_scores)[:,None])
                plain=c.m.original.assign(tracks,detections,predictions,min_iou,min_scores)
                counts["nonempty_assignment_calls"]+=1
                counts["eligible_edges"]+=int(allowed.sum())
                counts["calls_with_ambiguous_row_or_column"]+=bool(np.any(allowed.sum(axis=0)>1) or np.any(allowed.sum(axis=1)>1))
                counts["weighted_matches"]+=len(result)
                counts["calls_with_different_assignment"]+=set(result)!=set(plain)
                counts["weighted_pairs_not_in_iou_assignment"]+=len(set(result)-set(plain))
                counts["matched_pairs_with_valid_appearance"]+=sum(tracks[r].appearance.sum()>0 and features[id(detections[k])].sum()>0 for r,k in result)
                return result
            app.ranked_assign=observe
            rows=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=tracker.update([c.m.original.Detection(d[:4],float(d[4])) for d in boxes[start:end]],hist[start:end])
                for o in obs:
                    x,y,r,b=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,b-y,o.detection.score,-1,-1,-1])
            app.ranked_assign=real
            reference=np.loadtxt(c.OUT/benchmark/"trackers/appearance025/data"/(scene+".txt"),delimiter=",",ndmin=2)
            assert np.array_equal(np.asarray(rows),reference),(benchmark,scene)
            summaries.append(dict(benchmark=benchmark,sequence=scene,**counts))
            print(benchmark,scene,"matching audit: exact prediction replay",dict(counts),flush=True)
    c.m.study.write_rows(c.OUT/"matching_audit.csv",summaries)
    c.m.study.save_json(c.OUT/"matching_audit_notes.json",dict(
        predictions_unchanged=True,all_eleven_scenes=True,
        definition="Compare appearance and IoU assignments on each actual appearance-trajectory matching call. Exclude the unused joint diagnostic pass in priority high matching.",
        caveat="Local decision counts do not identify correct identities or explain every cross-method trajectory difference.",
        source_sha256=c.m.study.sha256(Path(__file__))))


if __name__=="__main__":main()
