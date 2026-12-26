"""The same measure for the photo's boards and ours. Every figure is a ratio or an angle, so it does not move with
the exposure: hue (degrees) and chroma/lightness of each board's mean colour in Oklab, the spread of lightness
between boards, and the light-dark range inside a board."""
import numpy as np

M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)

def oklab(c): return np.cbrt(np.clip(c, 0, None) @ M1.T) @ M2.T

def oklab_inv(q):
    lms = (q @ np.linalg.inv(M2).T.astype(np.float32)) ** 3
    return np.clip(lms @ np.linalg.inv(M1).T.astype(np.float32), 0, 1)

def box(a, r, axis):
    if r < 1: return a
    pad = [(r + 1, r) if i == axis else (0, 0) for i in range(a.ndim)]
    c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    return ((np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis) - np.take(c, range(0, n), axis)) / (2 * r + 1)).astype(np.float32)

def inside(lin_rgb):
    """rows run across the board, columns along it: relative lightness range after the slow change along the board
    (light falling off, about 8 cm and more) is taken out. Returns std and the 5th-95th span."""
    L = oklab(lin_rgb)[..., 0]
    L = box(box(L, 1, 0), 1, 1)                                      # the photo's own softness: about 3 px
    low = box(box(L, 40, 1), 40, 1).mean(axis=0, keepdims=True)
    d = L / np.maximum(low, 1e-4)
    d /= d.mean()
    return float(d.std()), float(np.percentile(d, 95) - np.percentile(d, 5))

def measure(boards):
    """boards: list of linear RGB strips (across, along, 3)."""
    means = np.array([b.reshape(-1, 3).mean(0) for b in boards], np.float32)
    q = oklab(means)
    hue = np.degrees(np.arctan2(q[:, 2], q[:, 1])); cl = np.hypot(q[:, 1], q[:, 2]) / q[:, 0]; L = q[:, 0]
    ins = [inside(b) for b in boards]
    return dict(n=len(boards), hue_mean=round(float(hue.mean()), 2), hue_sd=round(float(hue.std()), 2),
                hue_min=round(float(hue.min()), 1), hue_max=round(float(hue.max()), 1),
                chroma_over_L_mean=round(float(cl.mean()), 4), chroma_over_L_rel_sd=round(float(cl.std() / cl.mean()), 4),
                L_rel_sd=round(float(L.std() / L.mean()), 4), darker_share=round(float((L < np.median(L) * 0.86).mean()), 3),
                inside_sd=round(float(np.median([a for a, _ in ins])), 4), inside_span=round(float(np.median([b for _, b in ins])), 4),
                boards=[dict(hue=round(float(h), 1), cl=round(float(c), 3), L=round(float(l), 3), inside_sd=round(i[0], 3))
                        for h, c, l, i in zip(hue, cl, L, ins)])
