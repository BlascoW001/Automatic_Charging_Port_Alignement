"""Kalman filter for the pose of the charging face in the camera frame.
Translation: linear Kalman filter, constant-velocity model (state: position, velocity).
Orientation: multiplicative quaternion Kalman filter, constant-angular-velocity model
(nominal rotation + 3-vector error state, angular velocity)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot


class PoseKalman:
    def __init__(self, R0, t0, dt=1.0, sig_t=20.0, sig_th=0.2, q_t=5.0, q_w=0.02):
        self.dt = dt
        self.R = Rot.from_matrix(R0)                       # nominal orientation (quaternion inside scipy)
        self.w = np.zeros(3)                               # angular velocity (rad / frame, camera frame)
        self.Pr = np.diag([sig_th ** 2] * 3 + [0.05 ** 2] * 3)          # orientation covariance [dtheta, dw]
        self.t = np.asarray(t0, float).copy()
        self.v = np.zeros(3)
        self.Pt = np.diag([sig_t ** 2] * 3 + [20.0 ** 2] * 3)           # translation covariance [t, v]
        self.sig_t, self.sig_th, self.q_t, self.q_w = sig_t, sig_th, q_t, q_w

    def predict(self):
        dt = self.dt
        # translation
        F = np.eye(6); F[:3, 3:] = dt * np.eye(3)
        Q = np.zeros((6, 6)); Q[:3, :3] = self.q_t ** 2 * dt ** 4 / 4 * np.eye(3)
        Q[:3, 3:] = Q[3:, :3] = self.q_t ** 2 * dt ** 3 / 2 * np.eye(3); Q[3:, 3:] = self.q_t ** 2 * dt ** 2 * np.eye(3)
        self.t = self.t + dt * self.v
        self.Pt = F @ self.Pt @ F.T + Q
        # orientation (multiplicative error state in the camera frame)
        Rw = Rot.from_rotvec(self.w * dt)
        Fr = np.eye(6); Fr[:3, :3] = Rw.as_matrix(); Fr[:3, 3:] = dt * np.eye(3)
        Qr = np.zeros((6, 6)); Qr[:3, :3] = self.q_w ** 2 * dt ** 4 / 4 * np.eye(3)
        Qr[:3, 3:] = Qr[3:, :3] = self.q_w ** 2 * dt ** 3 / 2 * np.eye(3); Qr[3:, 3:] = self.q_w ** 2 * dt ** 2 * np.eye(3)
        self.R = Rw * self.R
        self.Pr = Fr @ self.Pr @ Fr.T + Qr

    def update(self, Rm, tm):
        # translation
        Hm = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = Hm @ self.Pt @ Hm.T + self.sig_t ** 2 * np.eye(3)
        Kg = self.Pt @ Hm.T @ np.linalg.inv(S)
        x = Kg @ (np.asarray(tm) - self.t)
        self.t = self.t + x[:3]; self.v = self.v + x[3:]
        self.Pt = (np.eye(6) - Kg @ Hm) @ self.Pt
        # orientation
        dth = (Rot.from_matrix(Rm) * self.R.inv()).as_rotvec()
        S = Hm @ self.Pr @ Hm.T + self.sig_th ** 2 * np.eye(3)
        Kg = self.Pr @ Hm.T @ np.linalg.inv(S)
        x = Kg @ dth
        self.R = Rot.from_rotvec(x[:3]) * self.R
        self.w = self.w + x[3:]
        self.Pr = (np.eye(6) - Kg @ Hm) @ self.Pr

    def pose(self):
        return self.R.as_matrix(), self.t.copy()

    def ang_dist_deg(self, Rm):
        return np.degrees((Rot.from_matrix(Rm) * self.R.inv()).magnitude())