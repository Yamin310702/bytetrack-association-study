"""Independent count/schema checks on the completed frozen validation artifacts."""
import csv,json
from collections import defaultdict
import numpy as np
import protocol as p


def read(path):return list(csv.DictReader(path.open()))


def main():
    plan=p.verify();rows=read(p.OUT/'metrics.csv');frames=read(p.OUT/'frame_audit.csv')
    assert len(rows)==10 and len(frames)==17862
    grouped=defaultdict(list)
    for q in frames:grouped[q['sequence'],q['variant']].append(q)
    for info in plan['input_inventory']:
        scene=info['sequence'];cache=p.OUT/'cache'/(scene+'.npz')
        meta=json.loads(cache.with_suffix('.json').read_text());assert meta['cache_sha256']==p.sha(cache)
        assert [q['frame'] for q in meta['image_hashes']]==list(range(1,info['frames']+1))
        with np.load(cache) as f:
            boxes,offsets=f['boxes'],f['offsets']
            assert boxes.shape[1]==5 and boxes.dtype==np.float32
            assert np.isfinite(boxes).all() and (boxes[:,2:4]>boxes[:,:2]).all()
            assert (boxes[:,4]>=.1).all() and (boxes[:,4]<=1).all()
            assert len(offsets)==info['frames']+1 and offsets[-1]==len(boxes)
        for method in p.METHODS:
            ff=grouped[scene,method]
            assert [int(q['frame']) for q in ff]==list(range(1,info['frames']+1))
            row=next(q for q in rows if q['sequence']==scene and q['variant']==method)
            for key in ['FP','FN','IDSW','FN_no_detection_support','FN_with_detection_support']:
                assert sum(int(q[key]) for q in ff)==int(row[key])
            path=p.OUT/'MOT20/trackers'/method/'data'/(scene+'.txt')
            md=json.loads(path.with_suffix('.json').read_text())
            assert md['prediction_sha256']==p.sha(path) and md['cache_sha256']==p.sha(cache)
    for method in p.METHODS:
        rr=[q for q in rows if q['variant']==method and q['sequence']!='COMBINED_SEQ']
        combined=next(q for q in rows if q['variant']==method and q['sequence']=='COMBINED_SEQ')
        for key in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN','low_visibility_gt','low_visibility_matched',
                    'FN_no_detection_support','FN_with_detection_support']:
            assert sum(int(q[key]) for q in rr)==int(combined[key]),(method,key)
        tp,fp,fn=[float(combined[k]) for k in ['IDTP','IDFP','IDFN']]
        assert abs(float(combined['IDF1'])-100*2*tp/(2*tp+fp+fn))<1e-8
    assert all(json.loads((p.OUT/'tracking_checks.json').read_text())['all8931_E1_frames_exact_to_original_tracker'].values())
    text=(p.OUT/'report_my.html').read_text();assert 'data:image/png;base64,' in text
    p.save(p.OUT/'verification.json',dict(all4_caches_images_and_prediction_hashes=True,
        all17862_frame_indices_complete=True,all_frame_FP_FN_IDSW_and_support_sums_exact=True,
        combined_count_metrics_are_sequence_sums=True,combined_IDF1_reconstructed_from_identity_counts=True,
        original_E1_controls_exact=True,frozen_sources_verified=True,portable_chart_embedded=True))
    manifest={str(x.relative_to(p.HERE)):p.sha(x) for x in sorted(p.HERE.rglob('*'))
              if x.is_file() and '__pycache__' not in str(x) and x.name!='manifest.json'}
    p.save(p.OUT/'manifest.json',manifest)
    print('VERIFIED: all 4 caches, 8931 frames, 17862 audits, 10 metric rows, frozen sources, paired control and combined identity counts.')


if __name__=='__main__':main()
