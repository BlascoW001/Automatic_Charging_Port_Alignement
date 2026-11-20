from functools import lru_cache

import cv2
import numpy as np



# ---- Geometry in mm. from the Phoenix drawing (https://www.phoenixcontact.com/en-us/products/vehicle-charging-inlet-charx-t1hbi12-dc250-20m1-1211606?type=pdf). ----
S_DC = 26.0           # estimated from the Phoenix drawing (page 6), uncertainty about +/- 2 mm
H_AC = 43.0           # estimated from the Phoenix drawing (page 6), uncertainty about +/- 3 mm
DC_HOLE_D = 11.5      # visible opening of a DC contact, estimated from the diagram (contact itself 8.0 mm)
AC_SECTION_D = 46.0   # diameter of the round AC section, estimated from the diagram
# Model points in the face plane: x to the right, y downward, origin at the midpoint of the DC contacts
MODEL_PTS = {"HL": (-S_DC / 2, 0.0), "HR": (S_DC / 2, 0.0), "AC": (0.0, -H_AC)}

# ---- Virtual camera ----
W, H = 2048, 1536                    # same size as the EVCI images
F = 1400.0                           # ASSUMED focal length (px); the real camera is unknown
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
Z_NOMINAL = F * S_DC / 57.5          # distance giving 57.5 px between HL and HR (dataset mean)

# ---- Face drawing ----
PX_PER_MM = 4
X_RANGE, Y_RANGE = (-80, 80), (-100, 60)     # extent of the drawing, in mm


def draw_face():
    w = int((X_RANGE[1] - X_RANGE[0]) * PX_PER_MM)
    h = int((Y_RANGE[1] - Y_RANGE[0]) * PX_PER_MM)
    img = np.full((h, w, 3), 190, np.uint8)                      # light plate (body colour)

    def to_px(x, y):
        return (int(round((x - X_RANGE[0]) * PX_PER_MM)), int(round((y - Y_RANGE[0]) * PX_PER_MM)))

    cv2.circle(img, to_px(0, -H_AC), int(AC_SECTION_D / 2 * PX_PER_MM), (60, 60, 60), -1, cv2.LINE_AA)
    for name in ("HL", "HR"):
        x, y = MODEL_PTS[name]
        cv2.circle(img, to_px(x, y), int(DC_HOLE_D / 2 * PX_PER_MM), (15, 15, 15), -1, cv2.LINE_AA)
    return img


@lru_cache(maxsize=1)
def face():
    return cv2.GaussianBlur(draw_face(), (0, 0), 1.0)           # mild blur against aliasing


# ---- Poses ----
def rot(rx, ry, rz):                                            # angles in radians
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx



def sample_pose(rng, max_tilt_deg=40, spacing_px=None):
    a = np.deg2rad(rng.uniform(-max_tilt_deg, max_tilt_deg, 2))
    R = rot(a[0], a[1], np.deg2rad(rng.uniform(-10, 10)))
    rvec = cv2.Rodrigues(R)[0]
    z = Z_NOMINAL * rng.uniform(0.7, 1.4)
    t = np.array([0.0, 0.0, z])
    if spacing_px is not None:                 # rescale the distance to the requested apparent spacing
        pts = np.array([[*MODEL_PTS[n], 0.0] for n in ("HL", "HR")])
        kp, _ = cv2.projectPoints(pts, rvec, t, K, None)
        t[2] = z * np.linalg.norm(kp[0, 0] - kp[1, 0]) / spacing_px
    t[0] = t[2] * rng.uniform(-0.25, 0.25)     # lateral offsets proportional to the distance,
    t[1] = t[2] * rng.uniform(-0.2, 0.2)       # so that the inlet stays inside the image
    return rvec, t


# ---- Rendering ----
def plane_to_image_H(rvec, tvec):
    R = cv2.Rodrigues(rvec)[0]
    Hp = K @ np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec).reshape(3)])    # plane (mm) -> image (px)
    A = np.array([[1 / PX_PER_MM, 0, X_RANGE[0]], [0, 1 / PX_PER_MM, Y_RANGE[0]], [0, 0, 1]])  # drawing px -> mm
    return Hp @ A


def render(rvec, tvec):
    """Return the synthetic image and the exact HL, HR, AC pixel positions (3 x 2)."""
    img = cv2.warpPerspective(face(), plane_to_image_H(rvec, tvec), (W, H),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pts3d = np.array([[*MODEL_PTS[n], 0.0] for n in ("HL", "HR", "AC")])
    kp, _ = cv2.projectPoints(pts3d, rvec, np.asarray(tvec, dtype=np.float64), K, None)
    return img, kp.reshape(3, 2)