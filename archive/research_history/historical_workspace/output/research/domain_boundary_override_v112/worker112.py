"""Parallel orchestration of the unmodified frozen mine112 implementation."""
import argparse,copy,json
import common112 as c
q=argparse.ArgumentParser();q.add_argument('--scene',required=True,choices=c.NEW);args=q.parse_args();root=c.OUT;p=c.verify();assert not (root/'mining_complete.json').exists();worker=root/'workers'/args.scene;worker.mkdir(parents=True,exist_ok=True);assert not (worker/'plan.json').exists();p=copy.deepcopy(p);p['new_inputs']=[r for r in p['new_inputs'] if r['sequence']==args.scene];p['worker_scene']=args.scene;p['parent_extraction_plan_sha256']=c.sha(root/'plan.json');c.save(worker/'plan.json',p);c.save(worker/'plan_lock.json',dict(sha256=c.sha(worker/'plan.json')));c.OUT=worker
import mine112
mine112.main()
