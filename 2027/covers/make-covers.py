"""Original cover textures for the 2027 journal, made entirely by code (no photos, nothing copied).
Each is a seamless tile. Leather and suede are neutral grey 'relief' tiles: the page lays them
over a flat colour, so one file serves every leather colour. The two leopards are full colour."""
import numpy as np, cv2
from scipy.spatial import cKDTree
rng = np.random.default_rng(2027)
N = 512

def wrap_points(pts):
    return np.concatenate([pts + np.array([dx, dy]) for dx in (-N, 0, N) for dy in (-N, 0, N)])

def wrapped(a, pad, fn):
    """Run a filter as if the tile repeated forever, so the result still joins up at its edges."""
    big = np.pad(a, [(pad, pad), (pad, pad)] + [(0, 0)] * (a.ndim - 2), mode='wrap')
    return fn(big)[pad:-pad, pad:-pad]

def blur(a, s):
    return wrapped(a, int(s * 4) + 2, lambda b: cv2.GaussianBlur(b, (0, 0), s))

def noise(scale, seed):
    r = np.random.default_rng(seed)
    small = r.random((N // scale, N // scale)).astype(np.float32)
    big = cv2.resize(np.tile(small, (3, 3)), (N * 3, N * 3), interpolation=cv2.INTER_CUBIC)[N:2 * N, N:2 * N]
    return big

def relief(height, strength):
    """Light a height map from the top left, as a grey image centred on mid grey."""
    gx = np.roll(height, -1, 1) - np.roll(height, 1, 1)
    gy = np.roll(height, -1, 0) - np.roll(height, 1, 0)
    lit = 0.5 - (gx + gy) * strength
    return np.clip(lit, 0, 1)

def leather():
    # Pebbled grain: irregular cells with soft creases between them, plus fine pores.
    pts = rng.random((1500, 2)) * N
    tree = cKDTree(wrap_points(pts))
    yy, xx = np.mgrid[0:N, 0:N]
    d, _ = tree.query(np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32), k=2)
    edge = (d[:, 1] - d[:, 0]).reshape(N, N).astype(np.float32)      # 0 on a crease, bigger inside a cell
    height = np.clip(edge / 5.0, 0, 1) ** 0.6
    height = blur(height, 1.1) + 0.25 * noise(4, 1) + 0.12 * noise(2, 2)
    img = relief(height, 0.6)
    img = img * 0.9 + 0.1 * blur(noise(64, 3), 6)                      # slow light and dark patches
    return img

def suede():
    # Brushed nap: very fine fibres leaning one way, and soft clouding where it has been stroked.
    fine = np.random.default_rng(5).random((N, N)).astype(np.float32)
    k = np.zeros((9, 9), np.float32); [k.__setitem__((i, 8 - i), 1) for i in range(9)]; k /= k.sum()
    nap = wrapped(fine, 8, lambda b: cv2.filter2D(b, -1, k))
    cloud = blur(noise(48, 6), 10)
    img = 0.5 + (nap - nap.mean()) * 0.8 + (cloud - cloud.mean()) * 0.06
    return np.clip(img, 0, 1)

def leopard(base, centre, spot, seed):
    r = np.random.default_rng(seed)
    S = 3                                                             # draw large, shrink for soft edges
    W = N * S
    img = np.zeros((W, W, 3), np.float32); img[:] = base
    mid = np.zeros((W, W), np.float32); dark = np.zeros((W, W), np.float32)
    pts = []
    for _ in range(4000):                                             # rosettes that keep their distance
        p = r.random(2) * N
        if all(min(abs(p[0] - q[0]), N - abs(p[0] - q[0])) ** 2 + min(abs(p[1] - q[1]), N - abs(p[1] - q[1])) ** 2 > 52 ** 2 for q in pts):
            pts.append(p)
    for p in pts:
        rad = r.uniform(12, 20); squash = r.uniform(0.7, 1.0); turn = r.uniform(0, np.pi)
        marks = int(r.choice([2, 3, 3, 4])); start = r.uniform(0, 2 * np.pi)
        jit = r.uniform(-0.35, 0.35, 4); long = r.uniform(0.5, 0.78, 4); wide = r.random(4)
        for dx in (-N, 0, N):
            for dy in (-N, 0, N):
                c = ((p[0] + dx) * S, (p[1] + dy) * S)
                if not (-80 * S < c[0] < W + 80 * S and -80 * S < c[1] < W + 80 * S): continue
                cv2.ellipse(mid, (int(c[0]), int(c[1])), (int(rad * 0.72 * S), int(rad * 0.72 * squash * S)), np.degrees(turn), 0, 360, 1, -1, cv2.LINE_AA)
                # A rosette is a few thick, uneven marks around the centre, never a neat ring.
                for g in range(marks):
                    ang = start + g * (2 * np.pi / marks) + jit[g]
                    cx = c[0] + np.cos(ang + turn) * rad * S * (0.92 + wide[g] * 0.1)
                    cy = c[1] + np.sin(ang + turn) * rad * squash * S * (0.92 + wide[g] * 0.1)
                    cv2.ellipse(dark, (int(cx), int(cy)), (int(rad * S * long[g]), int(rad * S * 0.4 * (0.8 + wide[g] * 0.5))),
                                np.degrees(ang + turn) + 90, 0, 360, 1, -1, cv2.LINE_AA)
    for _ in range(140):                                              # small solid flecks between them
        p = r.random(2) * N
        if all(min(abs(p[0] - q[0]), N - abs(p[0] - q[0])) ** 2 + min(abs(p[1] - q[1]), N - abs(p[1] - q[1])) ** 2 > 30 ** 2 for q in pts):
            pts.append(p)
            for dx in (-N, 0, N):
                for dy in (-N, 0, N):
                    cv2.ellipse(dark, (int((p[0] + dx) * S), int((p[1] + dy) * S)), (int(r.uniform(3, 6) * S), int(r.uniform(2.5, 4.5) * S)), r.uniform(0, 180), 0, 360, 1, -1, cv2.LINE_AA)
    # Wobble the edges so nothing looks drawn with a compass.
    def wob(m, s):
        small = np.random.default_rng(s).random((W // 6, W // 6)).astype(np.float32)
        rough = cv2.resize(np.tile(small, (3, 3)), (W * 3, W * 3))[W:2 * W, W:2 * W] - 0.5   # repeats cleanly
        return (blur(m + rough * 0.9, 3.5) > 0.5).astype(np.float32)
    mid = blur(wob(mid, seed + 1), 1.6 * S)
    dark = blur(wob(dark, seed + 2), 0.9 * S)
    img = img * (1 - mid[..., None]) + np.array(centre, np.float32) * mid[..., None]
    img = img * (1 - dark[..., None]) + np.array(spot, np.float32) * dark[..., None]
    img = cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA)
    # Short fur: fine streaks all leaning the same way, and gentle shading.
    fine = np.random.default_rng(seed + 3).random((N, N)).astype(np.float32)
    k = np.zeros((7, 7), np.float32); [k.__setitem__((i, 6 - i), 1) for i in range(7)]; k /= k.sum()
    fur = wrapped(fine, 8, lambda b: cv2.filter2D(b, -1, k)) - 0.5
    shade = blur(noise(64, seed + 4), 8) - 0.5
    img = img * (1 + fur[..., None] * 0.32 + shade[..., None] * 0.16)
    return np.clip(img, 0, 255)

def hexrgb(h): return [int(h[i:i + 2], 16) for i in (5, 3, 1)]           # BGR for OpenCV

import os
out = os.path.dirname(os.path.abspath(__file__)) + '/'
cv2.imwrite(out + 'leather.webp', (leather() * 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 82])
cv2.imwrite(out + 'suede.webp', (suede() * 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 80])
cv2.imwrite(out + 'leopard.webp', leopard(hexrgb('#B5854A'), hexrgb('#8A5A26'), hexrgb('#1A110C'), 11).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 84])
cv2.imwrite(out + 'midnight-leopard.webp', leopard(hexrgb('#1B1016'), hexrgb('#2A161E'), hexrgb('#5E3442'), 23).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 84])
