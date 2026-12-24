"""Prototype retrieval component, not a deployed tracking or ID policy.

Ranks all current cached descriptors BEFORE source-specific IoU exclusion.
No threshold, GT, future observation, model fitting or forced identity commit.
The caller still needs calibrated rejection, global ownership and lifecycle handling.
"""
import numpy as np
def rank_current_detections(memory_vectors,memory_frames,current_vectors,current_frame):
 memory=np.asarray(memory_vectors,np.float32);current=np.asarray(current_vectors,np.float32);frames=np.asarray(memory_frames)
 if memory.ndim!=2 or current.ndim!=2 or memory.shape[1]!=current.shape[1]:raise ValueError('Descriptor matrices must share their feature dimension.')
 if len(memory)!=len(frames) or not np.all(frames<current_frame):raise ValueError('Every source descriptor must have a strictly past frame.')
 if not np.isfinite(memory).all() or not np.isfinite(current).all():raise ValueError('Descriptors must be finite.')
 if len(memory)<2:return np.zeros(0,np.int64),np.full(len(current),-np.inf,np.float32)
 # Existing OSNet cache descriptors are normalized. Match the diagnostic exactly.
 prototype=memory[-2:].mean(0);norm=float(np.linalg.norm(prototype))
 if norm<=1e-12:return np.zeros(0,np.int64),np.full(len(current),-np.inf,np.float32)
 scores=current@(prototype/norm);valid=np.linalg.norm(current,axis=1)>0;scores=np.where(valid,scores,-np.inf);order=np.argsort(-scores,kind='stable');return order[valid[order]],scores
