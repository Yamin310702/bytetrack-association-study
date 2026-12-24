"""Check a global eligibility limitation of locally correct same-person labels."""
import hashlib
import json
import protocol as p
from tracker import Tracker
from collect import snapshot, unique_owner
import numpy as np


def key(scene, frame, pair, query, source, candidates):
    h = hashlib.sha256(f'{scene}:{frame}'.encode())
    for a in [pair, query, source, candidates]:
        h.update(np.asarray(a, np.float32).tobytes())
    return h.hexdigest()


def main():
    groups = json.loads((p.OUT / 'groups.json').read_text())
    known = {key(g['scene'], g['frame'], g['pair'], g['query'], g['source_vector'], g['candidate_vectors']): g for g in groups}
    matched = {}
    split = json.loads(p.SPLIT.read_text())
    for scene in p.TRAIN + p.VALIDATION:
        snapshots = []
        cache = np.load(p.OUT / 'source_caches' / (scene + '.npz'))
        trackers = {mode: Tracker(split[scene]['fps'], mode=mode,
                    observer=snapshot(scene, mode, snapshots)) for mode in ['off', 'heuristic']}
        for start, end in zip(cache['offsets'][:-1], cache['offsets'][1:]):
            for tracker in trackers.values():
                tracker.update(cache['boxes'][start:end], cache['vectors'][start:end])
        gt = np.loadtxt(p.DATA / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
        for q in snapshots:
            if len(q['pair']) == 0:
                continue
            k = key(scene, q['frame'], q['pair'], q['query'], q['source_vector'], q['candidate_vectors'])
            if k not in known:
                continue
            g = known[k]
            owners = {unique_owner(box, q['frame'], gt) for box in q['reserved_boxes']}
            row = dict(group_id=g['group_id'], partition=g['partition'], scene=scene, frame=q['frame'],
                       status=g['status'], source_GT=g['source_GT'],
                       source_person_already_output=g['source_GT'] in owners)
            if g['group_id'] in matched:
                assert matched[g['group_id']] == row
            matched[g['group_id']] = row
    assert len(matched) == len(groups)
    rows = sorted(matched.values(), key=lambda r: r['group_id'])
    p.write(p.OUT / 'claimed_person_label_audit.csv', rows)
    summary = {}
    for part in ['train', 'validation']:
        positive = [r for r in rows if r['partition'] == part and r['status'].startswith('positive')]
        summary[part] = dict(positive_groups=len(positive),
                            source_person_already_output=sum(r['source_person_already_output'] for r in positive))
    p.save(p.OUT / 'claimed_person_checks.json', dict(all149_retained_input_groups_reproduced=True,
           labels_not_changed=True, summary=summary,
           meaning='Same-person pair label can be true while late recovery is ineligible because original stages already output that GT person. GT used only offline, never as an online gate.',
           scope='Post-hoc label/action eligibility diagnostic, not a retuned experiment.'))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
