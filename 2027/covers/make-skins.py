"""More original cover textures for the 2027 journal, made entirely by code (no photos, nothing
copied): a bolder leopard, cow print, glossy embossed scales in two colours, a soft snake print
and hammered silver. Each is a seamless full-colour tile.   python3 make-skins.py"""
import os
import numpy as np, cv2
from scipy.spatial import cKDTree

N = 512
out = os.path.dirname(os.path.abspath(__file__)) + '/'
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)

def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (5, 3, 1)], np.float32)   # BGR for OpenCV

def smooth_noise(cut, seed):
    """Seamless cloudy noise from 0 to 1. `cut` is how many blobs fit across the tile."""
    r = np.random.default_rng(seed)
    f = np.fft.fft2(r.standard_normal((N, N)))
    fy, fx = np.meshgrid(np.fft.fftfreq(N) * N, np.fft.fftfreq(N) * N, indexing='ij')
    f *= np.exp(-(fx ** 2 + fy ** 2) / (2 * cut ** 2))
    a = np.real(np.fft.ifft2(f)); a -= a.min(); return (a / a.max()).astype(np.float32)

def wblur(a, s):
    p = int(s * 4) + 2
    big = np.pad(a, [(p, p), (p, p)] + [(0, 0)] * (a.ndim - 2), mode='wrap')
    return cv2.GaussianBlur(big, (0, 0), s)[p:-p, p:-p]

def fur(seed, length=9):
    """Fine hairs all leaning one way, centred on zero."""
    fine = np.random.default_rng(seed).random((N, N)).astype(np.float32)
    k = np.zeros((length, length), np.float32)
    for i in range(length): k[i, length - 1 - i] = 1
    k /= k.sum()
    p = length
    return cv2.filter2D(np.pad(fine, p, mode='wrap'), -1, k)[p:-p, p:-p] - 0.5

def cells(pts):
    """For every pixel: distance to the nearest point, the gap to the second nearest (0 on a border), and which point."""
    wrapped = np.concatenate([pts + np.array([dx, dy]) for dx in (-N, 0, N) for dy in (-N, 0, N)])
    d, i = cKDTree(wrapped).query(np.stack([xx.ravel(), yy.ravel()], 1), k=2)
    return d[:, 0].reshape(N, N).astype(np.float32), (d[:, 1] - d[:, 0]).reshape(N, N).astype(np.float32), (i[:, 0] % len(pts)).reshape(N, N)

def light(height, strength):
    gx = np.roll(height, -1, 1) - np.roll(height, 1, 1)
    gy = np.roll(height, -1, 0) - np.roll(height, 1, 0)
    return -(gx + gy) * strength

def save(name, img, q=84):
    cv2.imwrite(out + name, np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, q])

def blotches(seed, big, cover, rough=0.35):
    """Organic blobs: clouds cut off at a level, with ragged hair-like edges. 1 inside a blob."""
    a = smooth_noise(big, seed) + (smooth_noise(big * 4, seed + 1) - 0.5) * rough
    level = np.quantile(a, 1 - cover)
    edge = fur(seed + 2, 7) * 0.10
    return np.clip((a + edge - level) * 40, 0, 1)

def leopard():
    # Bold, close-set markings: broken dark rings with a warmer middle, big enough to read at a glance.
    r = np.random.default_rng(31)
    pts = []
    for _ in range(6000):
        p = r.random(2) * N
        if all(min(abs(p[0] - q[0]), N - abs(p[0] - q[0])) ** 2 + min(abs(p[1] - q[1]), N - abs(p[1] - q[1])) ** 2 > 58 ** 2 for q in pts):
            pts.append(p)
    pts = np.array(pts)
    d, gap, who = cells(pts)
    size = (20 + 9 * np.random.default_rng(32).random(len(pts)))[who]            # each rosette its own size
    wobble = (smooth_noise(10, 33) - 0.5) * 16
    ring = np.abs(d + wobble - size) < (5.5 + 3 * smooth_noise(6, 34))            # an uneven band round each centre
    breaks = smooth_noise(9, 35) > 0.56                                            # gaps, so no ring is whole
    dark = (ring & ~breaks & (gap > 5)).astype(np.float32)
    flecks = ((smooth_noise(26, 36) > 0.80) & (d > size + 12)).astype(np.float32) # small solid spots between
    dark = np.clip(wblur(np.maximum(dark, flecks), 1.6) * 1.6 + fur(37, 7) * 0.5 - 0.25, 0, 1)
    dark = np.clip(dark * 3, 0, 1)
    middle = np.clip((size - 3 - d - wobble) / 8, 0, 1)
    img = np.zeros((N, N, 3), np.float32) + rgb('#C9995A')
    img = img * (1 - middle[..., None] * 0.75) + rgb('#9A6428') * middle[..., None] * 0.75
    img = img * (1 - dark[..., None]) + rgb('#17100B') * dark[..., None]
    img *= (1 + fur(38)[..., None] * 0.30 + (smooth_noise(3, 39)[..., None] - 0.5) * 0.18)
    return img

def cow():
    b = blotches(41, 2.6, 0.42)
    img = (np.zeros((N, N, 3), np.float32) + rgb('#F1E9DC')) * (1 - b[..., None]) + rgb('#151210') * b[..., None]
    img *= (1 + fur(42, 11)[..., None] * 0.22 + (smooth_noise(3, 43)[..., None] - 0.5) * 0.10)
    return img

def scales(base, deep, shine, seed, across=7, down=9):
    # Glossy embossed tiles in loose rows: rounded, with dark grooves and a highlight on each.
    r = np.random.default_rng(seed)
    pts = []
    for row in range(down):
        for col in range(across):
            x = (col + 0.5 + (0.5 if row % 2 else 0) + r.uniform(-0.24, 0.24)) * N / across
            y = (row + 0.5 + r.uniform(-0.2, 0.2)) * N / down
            pts.append((x % N, y % N))
    d, gap, who = cells(np.array(pts))
    dome = np.clip(gap / 11.0, 0, 1) ** 0.55                                        # 0 in a groove, 1 on top
    dome = wblur(dome, 1.2)
    shade = light(dome, 1.5)
    tone = (np.random.default_rng(seed + 1).random(len(pts)).astype(np.float32) - 0.5)[who] * 0.12
    img = (np.zeros((N, N, 3), np.float32) + base) * (0.72 + 0.28 * dome[..., None] + tone[..., None])
    img = img * dome[..., None] ** 0.8 + deep * (1 - dome[..., None] ** 0.8)
    # A soft sheen across each tile, and a small bright glint near its top-left shoulder.
    gloss = np.clip(shade * 2.2, 0, 1) ** 1.1
    glint = np.clip(wblur(np.clip(shade * 3 - 0.5, 0, 1), 2.0) * 1.6, 0, 1)
    img = img + shine * (gloss[..., None] * 0.34 + glint[..., None] * 0.2)
    img *= (1 + (smooth_noise(40, seed + 2)[..., None] - 0.5) * 0.10)
    return img

def snake():
    # Small diamond scales, with soft grey-brown patches drifting across a blush ground.
    r = np.random.default_rng(61)
    across, down, pts = 20, 26, []
    for row in range(down):
        for col in range(across):
            pts.append((((col + (0.5 if row % 2 else 0)) * N / across + r.uniform(-1.5, 1.5)) % N, (row * N / down + r.uniform(-1.5, 1.5)) % N))
    d, gap, who = cells(np.array(pts))
    dome = wblur(np.clip(gap / 5.0, 0, 1) ** 0.7, 0.7)
    patch = np.clip((smooth_noise(2.4, 62) - 0.52) * 7, 0, 1)                       # where the darker markings fall
    per = wblur(patch, 6)[np.clip(np.array(pts)[:, 1].astype(int), 0, N - 1), np.clip(np.array(pts)[:, 0].astype(int), 0, N - 1)][who]
    img = (np.zeros((N, N, 3), np.float32) + rgb('#D9B9B4')) * (1 - per[..., None]) + rgb('#6E5A58') * per[..., None]
    img = img * (0.62 + 0.38 * dome[..., None]) + rgb('#FFFFFF') * np.clip(light(dome, 0.9), 0, 1)[..., None] * 0.25
    img *= (1 + (smooth_noise(3, 63)[..., None] - 0.5) * 0.12)
    return img

def silver():
    # Hammered metal: shallow dimples that each catch the light.
    pts = np.random.default_rng(71).random((1100, 2)) * N
    d, gap, who = cells(pts)
    dome = wblur(np.clip(gap / 6.0, 0, 1) ** 0.6, 1.4)
    shade = light(dome, 2.2)
    sweep = (smooth_noise(1.6, 72) - 0.5) * 0.35                                      # broad bands of reflection
    v = np.clip(0.66 + shade + sweep + (dome - 0.6) * 0.10, 0.18, 1.0)
    return v[..., None] * rgb('#D9DADC')

save('leopard.webp', leopard())
save('cow.webp', cow())
save('scales-burgundy.webp', scales(rgb('#5A1622'), rgb('#1C0509'), rgb('#F0B0B8'), 51))
save('scales-black.webp', scales(rgb('#1B1A1D'), rgb('#030303'), rgb('#C8CCD4'), 52))
save('snake.webp', snake())
save('silver.webp', silver())
