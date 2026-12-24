"""Own rectangular Hungarian assignment and IoU/greedy controls.
SciPy is NOT called here. Verification tests use SciPy as an external numerical oracle.
"""
import numpy as np

def hungarian(cost):
    """Minimum-cost one-to-one assignment, rectangular, finite matrix.
    Primal-dual shortest augmenting paths, with row/column potentials.
    Returns min(n_rows,n_cols) pairs. Matching wrapper below supplies dummy unmatched columns.
    """
    matrix = np.asarray(cost, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite 2-D cost matrix')
    if min(matrix.shape) == 0:
        return []
    transposed = matrix.shape[0] > matrix.shape[1]
    a = matrix.T if transposed else matrix
    nr,nc = a.shape
    u,v = np.zeros(nr+1),np.zeros(nc+1)
    owner,previous = np.zeros(nc+1,dtype=int),np.zeros(nc+1,dtype=int)
    for row in range(1,nr+1):
        owner[0] = row
        current = 0
        distance = np.full(nc+1,np.inf)
        used = np.zeros(nc+1,dtype=bool)
        while True:
            used[current] = True
            active = owner[current]
            delta,next_col = np.inf,0
            for col in range(1,nc+1):
                if used[col]:
                    continue
                reduced = a[active-1,col-1]-u[active]-v[col]
                if reduced < distance[col]:
                    distance[col],previous[col] = reduced,current
                if distance[col] < delta:
                    delta,next_col = distance[col],col
            for col in range(nc+1):
                if used[col]:
                    u[owner[col]] += delta
                    v[col] -= delta
                else:
                    distance[col] -= delta
            current = next_col
            if owner[current] == 0:
                break
        while current:
            predecessor = previous[current]
            owner[current] = owner[predecessor]
            current = predecessor
    pairs = [(int(owner[j]-1),j-1) for j in range(1,nc+1) if owner[j]]
    return sorted((j,i) if transposed else (i,j) for i,j in pairs)

def iou_matrix(boxes_a, boxes_b):
    a = np.asarray(boxes_a,dtype=float).reshape(-1,4)
    b = np.asarray(boxes_b,dtype=float).reshape(-1,4)
    wh = np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0.)
    intersection = wh.prod(-1)
    aa = np.maximum(a[:,2:]-a[:,:2],0.).prod(-1)
    bb = np.maximum(b[:,2:]-b[:,:2],0.).prod(-1)
    union = np.add(aa[:,None],bb[None,:])-intersection
    return np.divide(intersection,union,out=np.zeros_like(union),where=union>0)

def match_overlaps(overlap, minimum, method):
    overlap = np.asarray(overlap,dtype=float)
    if overlap.ndim!=2 or not np.isfinite(overlap).all():
        raise ValueError('Invalid IoU matrix')
    nr,nc = overlap.shape
    if not nr or not nc:
        return []
    allowed = overlap >= minimum
    if method == 'greedy':
        order = sorted(zip(*np.nonzero(allowed)),key=lambda ij:(-overlap[ij],ij[0],ij[1]))
        rows,cols,pairs = set(),set(),[]
        for i,j in order:
            if i not in rows and j not in cols:
                pairs.append((int(i),int(j)));rows.add(i);cols.add(j)
        return pairs
    if method != 'hungarian':
        raise ValueError(method)
    # Cardinality first, summed IoU second. Dummy columns allow every track to be unmatched.
    # This explicit objective is a design choice, not official ByteTrack's cost-limited LAP.
    bonus = min(nr,nc)+1
    cost = np.zeros((nr,nc+nr))
    cost[:,:nc] = np.where(allowed,-(bonus+overlap),0.)
    return [(i,j) for i,j in hungarian(cost) if j<nc and allowed[i,j]]
