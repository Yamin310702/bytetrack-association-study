"""Bound observation records only. No network, gate, or ID-rule changes."""
from common_bounded import base
from stream_bounded import BoundedStream
from features129 import Context
import time

class BoundedContext(Context):
    def step(self,events,d,v):
        super().step(events,d,v)
        for tid in {e['track_id'] for e in events}:
            if len(self.hist[tid])>12:del self.hist[tid][:-12]

class BoundedOwn(base.Own):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.stream=BoundedStream(self.tracker.fps);self.stream.max_source_missed=int(2*self.tracker.fps)
        self.context=BoundedContext(self.tracker.fps)
        self.retention_counters=dict(pruned_ids=0,pruned_track_records=0)

    def compact(self):
        # After all current-frame queries and state updates. Never change Replica
        # or decoder aliases: their original output semantics remain untouched.
        keep={q.id for q in self.tracker.tracks}|set(self.replica.tracks)
        for q in self.tracker.tracks:
            extra=max(0,len(q.history)-2)
            if extra:del q.history[:-2];self.retention_counters['pruned_track_records']+=extra
        for obj,fields in [(self.stream,['hist','gallery','birth','observation_counts']),
                           (self.context,['hist','gallery'])]:
            for name in fields:
                store=getattr(obj,name)
                retired=store.keys()-keep
                for tid in retired:del store[tid]
                if name=='hist':self.retention_counters['pruned_ids']+=len(retired)
        retired=self.tracker.gallery.keys()-keep
        for tid in retired:del self.tracker.gallery[tid]

    def update(self,*args,**kwargs):
        final,parts=super().update(*args,**kwargs)
        start=time.perf_counter_ns();self.compact();parts['retention_ms']=(time.perf_counter_ns()-start)/1e6
        return final,parts

def invariants(own):
    assert all(len(q.history)<=2 for q in own.tracker.tracks)
    assert all(len(h)<=2 for h in own.stream.hist.values())
    assert all(len(h)<=12 for h in own.context.hist.values())
    assert all(len(g['high'])<=2 for g in own.stream.gallery.values())
    keep={q.id for q in own.tracker.tracks}|set(own.replica.tracks)
    assert all(set(getattr(obj,name))<=keep for obj,names in [(own.stream,['hist','gallery','birth','observation_counts']),(own.context,['hist','gallery'])] for name in names)
    assert all(own.stream.observation_counts[k]>=len(h) for k,h in own.stream.hist.items())

def online_state(own):
    return dict(tracks=own.tracker.tracks,gallery=own.tracker.gallery,maps=own.maps,config=own.tracker.config,
        next_id=own.tracker.next_id,frame=own.tracker.frame,stream=own.stream,context=own.context,
        replica=own.replica,aliases=own.decoder.aliases,last_queries=own.guard.queries,
        retention_counters=getattr(own,'retention_counters',None))

def counts(own):
    return dict(raw_track_records=sum(len(q.history) for q in own.tracker.tracks),stream_records=sum(len(v) for v in own.stream.hist.values()),
        context_records=sum(len(v) for v in own.context.hist.values()),stream_IDs=len(own.stream.hist),context_IDs=len(own.context.hist),
        max_track_records=max((len(q.history) for q in own.tracker.tracks),default=0),
        max_stream_records=max(map(len,own.stream.hist.values()),default=0),
        max_context_records=max(map(len,own.context.hist.values()),default=0),
        aliases=sum(map(len,own.decoder.aliases.values())),P3_maps=len(own.maps))
