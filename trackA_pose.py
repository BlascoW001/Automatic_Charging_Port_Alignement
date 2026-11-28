"""Pose helpers for Track A: planar pose from the three keypoints (HL, HR, AC) and from ArUco marker corners."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from trackA_lib import MODEL_PTS, K, F, W, H, S_DC, rot

OBJ3 = np.array([[*MODEL_PTS[n], 0.0] for n in ("HL", "HR", "AC")], np.float64)
MK_SIDE, MK_CX, MK_CY = 32.0, 46.0, -34.0
_h = MK_SIDE / 2
OBJ4 = np.array([[MK_CX - _h, MK_CY - _h, 0], [MK_CX + _h, MK_CY - _h, 0],
                 [MK_CX + _h, MK_CY + _h, 0], [MK_CX - _h, MK_CY + _h, 0]], np.float64)


def rot_err_deg(R1, R2):
    return np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))


def tilt_deg(R, t):
    return np.degrees(np.arccos(np.clip(R[:, 2] @ t / np.linalg.norm(t), -1, 1)))


def project(obj, rvec, tvec):
    return cv2.projectPoints(obj, rvec, np.asarray(tvec, float), K, None)[0].reshape(-1, 2)


def _residual(p, kp):
    return (cv2.projectPoints(OBJ3, p[:3], p[3:], K, None)[0].reshape(-1, 2) - kp).ravel()


_ANGLES = np.deg2rad(np.arange(-60, 61, 30))


def solve_3pt(kp):
    z0 = F * S_DC / np.linalg.norm(kp[0] - kp[1])
    c = ((kp[0] + kp[1]) / 2 - np.array([W / 2, H / 2])) / F
    sols = []
    for ax in _ANGLES:
        for ay in _ANGLES:
            p0 = np.r_[cv2.Rodrigues(rot(ax, ay, 0))[0].ravel(), c[0] * z0, c[1] * z0, z0]
            r = least_squares(_residual, p0, args=(kp,), method="lm", xtol=1e-12, ftol=1e-12)
            R, t = cv2.Rodrigues(r.x[:3])[0], r.x[3:]
            if np.sqrt(np.mean(r.fun ** 2)) > 0.05 or t[2] <= 0 or R[:, 2] @ t <= 0:
                continue
            if not any(rot_err_deg(R, Q) < 0.5 and abs(t[2] - u[2]) < 1 for Q, u in sols):
                sols.append((R, t))
    return sols