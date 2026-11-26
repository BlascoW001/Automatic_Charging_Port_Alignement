import cv2
import numpy as np

NORM_SPACING = 100.0     # the crop is rescaled so that the HL-HR spacing becomes about 100 px


def degrade(img, factor=1.0, noise=0.0, banding=0.0, blur=0.0, seed=0):
    g = np.random.default_rng(seed)
    x = img.astype(np.float32) / 255.0 * factor
    if blur > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur)
    if noise > 0:
        x = x + g.normal(0, noise, x.shape).astype(np.float32)
    if banding > 0:
        x = x + g.normal(0, banding, (x.shape[0], 1, 1)).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def crop_around(img, center, half):
    h, w = img.shape[:2]
    x0, y0 = max(int(center[0]) - half, 0), max(int(center[1]) - half, 0)
    x1, y1 = min(int(center[0]) + half, w), min(int(center[1]) + half, h)
    return img[y0:y1, x0:x1], (x0, y0)


_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))


def apply_filter(g, name):
    if name == "none":
        return g
    if name == "gaussian":
        return cv2.GaussianBlur(g, (5, 5), 1.5)
    if name == "median":
        return cv2.medianBlur(g, 5)
    if name == "bilateral":
        return cv2.bilateralFilter(g, 7, 50, 7)
    if name == "clahe":
        return _CLAHE.apply(g)
    raise ValueError(name)


def detect_dc_contacts(crop_bgr, offset, sp_prior, filt="median", param2=18):
    """Return ((hl_x, hl_y), (hr_x, hr_y)) in full-image pixels, or None if no valid pair is found."""
    s = NORM_SPACING / sp_prior
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    g = apply_filter(g, filt)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.abs(gx) + np.abs(gy)
    p1 = float(np.clip(np.percentile(mag, 97) * 0.6, 10, 250))        # adaptive Canny threshold
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=35, param1=p1, param2=param2,
                         minRadius=13, maxRadius=34)
    if c is None:
        return None
    c = c[0][:12]                                                       # sorted by accumulator votes
    best, best_cost = None, 1e9
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            d = np.hypot(c[i, 0] - c[j, 0], c[i, 1] - c[j, 1])
            ratio = max(c[i, 2], c[j, 2]) / min(c[i, 2], c[j, 2])
            dy = abs(c[i, 1] - c[j, 1])
            if 55 <= d <= 160 and ratio <= 1.5 and dy <= 0.6 * d:
                cost = i + j + abs(d - NORM_SPACING) / NORM_SPACING
                if cost < best_cost:
                    best, best_cost = (c[i], c[j]), cost
    if best is None:
        return None
    a, b = sorted(best, key=lambda q: q[0])
    to_full = lambda q: (offset[0] + q[0] / s, offset[1] + q[1] / s)
    return to_full(a), to_full(b)