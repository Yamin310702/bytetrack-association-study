"""GT-free matching geometry; no filter-state or covariance mutation."""
import numpy as np


def hold_observed_size(predicted_box, last_observed_box):
    pred=np.asarray(predicted_box,dtype=float)
    last=np.asarray(last_observed_box,dtype=float)
    if pred.shape!=(4,) or last.shape!=(4,) or not np.isfinite([pred,last]).all():
        raise ValueError('Two finite xyxy boxes required')
    size=last[2:]-last[:2]
    if (size<=0).any():raise ValueError('Last observed box must have positive size')
    center=(pred[:2]+pred[2:])/2
    return np.r_[center-size/2,center+size/2]
