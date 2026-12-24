"""Own NumPy linear Kalman filter; no OpenCV filtering calls.
State [cx,cy,w,h,vx,vy,vw,vh]; measurement [cx,cy,w,h].
This constant-velocity model is our modular baseline, not official ByteTrack's xyah filter.
"""
import numpy as np

def measurement(box):
    left, top, right, bottom = np.asarray(box, dtype=float)
    return np.array([(left+right)/2, (top+bottom)/2, right-left, bottom-top])

class KalmanFilter:
    def __init__(self, box):
        z = measurement(box)
        self.x = np.concatenate((z, np.zeros(4)))
        self.F = np.block([[np.eye(4), np.eye(4)], [np.zeros((4,4)), np.eye(4)]])
        self.H = np.eye(4,8)
        height = max(z[3], 1.)
        self.P = np.diag((height*np.array([.1]*4+[.0625]*4))**2)
        self.R = np.eye(4)*(height*.05)**2

    def predict(self):
        height = max(self.x[3], 1.)
        Q = np.diag((height*np.array([.05]*4+[.00625]*4))**2)
        self.R = np.eye(4)*(height*.05)**2
        # x^- = F x; P^- = F P F^T + Q
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q
        return self.box()

    def update(self, box):
        z = measurement(box)
        residual = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Solve instead of explicitly computing S^-1.
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x = self.x + K @ residual
        A = np.eye(8) - K @ self.H
        # Joseph covariance update is symmetric/positive semidefinite in exact arithmetic.
        self.P = A @ self.P @ A.T + K @ self.R @ K.T
        self.P = (self.P + self.P.T)*.5

    def box(self):
        cx,cy,w,h = self.x[:4]
        w,h = max(w,1.),max(h,1.)
        return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
