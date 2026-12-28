"""More original cover textures for the 2027 journal, made entirely by code (no photos, nothing
copied): a leopard, zebra and cow print, glossy embossed scales in two colours, a soft snake print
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

def warp(img, strength, cut, seed):
    """Push the picture around by smooth noise, so drawn shapes go organic. Still seamless."""
    dx = (smooth_noise(cut, seed) - 0.5) * strength
    dy = (smooth_noise(cut, seed + 1) - 0.5) * strength
    return cv2.remap(img, (xx + dx) % N, (yy + dy) % N, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

def stamp(mask, x, y, rx, ry, angle):
    """A soft-edged oval, repeated at the tile's edges so the pattern joins up."""
    for ox in (-N, 0, N):
        for oy in (-N, 0, N):
            cx, cy = x + ox, y + oy
            if -90 < cx < N + 90 and -90 < cy < N + 90:
                cv2.ellipse(mask, (int(cx * 4), int(cy * 4)), (int(rx * 4), int(ry * 4)), angle, 0, 360, 1.0, -1, cv2.LINE_AA, shift=2)

def leopard():
    # Rosettes the way they grow on a real coat: a warm brown patch, hugged by two to four thick
    # black blotches that never quite close the ring; each a different size and leaning its own
    # way, packed close, with small solid spots in the gaps and soft, hairy edges.
    r = np.random.default_rng(131)
    pts = []
    for _ in range(9000):
        p = r.random(2) * N
        size = r.uniform(17, 30)
        if all(min(abs(p[0] - q[0]), N - abs(p[0] - q[0])) ** 2 + min(abs(p[1] - q[1]), N - abs(p[1] - q[1])) ** 2 > (size + q[2] + 9) ** 2 for q in pts):
            pts.append((p[0], p[1], size))
    black = np.zeros((N, N), np.float32); patch = np.zeros((N, N), np.float32)
    for x, y, size in pts:
        lean = r.uniform(0, 180); squash = r.uniform(0.68, 1.0)
        stamp(patch, x, y, size * 0.74, size * 0.74 * squash, lean)
        pieces = int(r.choice([2, 3, 3, 3, 4])); start = r.uniform(0, 360); share = 360 / pieces
        for k in range(pieces):
            mid = np.radians(start + k * share + r.uniform(-14, 14))
            span = share * r.uniform(0.5, 0.82)                         # how much of its share this blotch covers
            for t in np.linspace(-span / 2, span / 2, 6):               # a blotch is a short run of fat ovals
                a = mid + np.radians(t)
                reach = size * r.uniform(0.92, 1.08)
                bx = x + np.cos(a) * reach * np.cos(np.radians(lean)) - np.sin(a) * reach * squash * np.sin(np.radians(lean))
                by = y + np.cos(a) * reach * np.sin(np.radians(lean)) + np.sin(a) * reach * squash * np.cos(np.radians(lean))
                fat = size * r.uniform(0.2, 0.33)
                stamp(black, bx, by, fat, fat * r.uniform(0.75, 1.0), r.uniform(0, 180))
    spots = 0
    for _ in range(5000):                                               # solid spots in the spaces between
        p = r.random(2) * N
        if all(min(abs(p[0] - q[0]), N - abs(p[0] - q[0])) ** 2 + min(abs(p[1] - q[1]), N - abs(p[1] - q[1])) ** 2 > (q[2] * 1.38 + 8) ** 2 for q in pts):
            stamp(black, p[0], p[1], r.uniform(3.5, 7), r.uniform(3, 5.5), r.uniform(0, 180)); pts.append((p[0], p[1], 5)); spots += 1
            if spots > 110: break
    black = warp(wblur(black, 1.0), 13, 9, 132); patch = warp(wblur(patch, 3.0), 13, 9, 132)
    hair = fur(133, 7)
    black = np.clip((black + hair * 0.55 - 0.42) * 7, 0, 1)             # cut to a crisp shape with hairy edges
    patch = np.clip((patch - 0.30) * 2.4, 0, 1)
    ground = np.zeros((N, N, 3), np.float32) + rgb('#D6A867')
    ground = ground * (1 - 0.30 * smooth_noise(2.2, 134)[..., None]) + rgb('#EBCB96') * 0.30 * smooth_noise(2.2, 134)[..., None]   # paler and deeper areas
    img = ground * (1 - patch[..., None] * 0.86) + rgb('#99602A') * patch[..., None] * 0.86
    img = img * (1 - black[..., None]) + rgb('#1A120C') * black[..., None]
    img *= (1 + fur(135, 9)[..., None] * 0.34 + (smooth_noise(3, 136)[..., None] - 0.5) * 0.16)
    return img

def zebra():
    # Stripes that wander, fork and taper, as on a hide: straight bands bent by smooth noise, with
    # their width changing along the way. An exact number of bands fits the tile, so it joins up.
    bend = (smooth_noise(2.0, 141) - 0.5) * 150 + (smooth_noise(5.5, 142) - 0.5) * 34
    wave = np.sin((xx + bend + yy * 0.0) * (2 * np.pi * 7 / N))
    width = (smooth_noise(3.0, 143) - 0.5) * 1.1                       # thicker here, thinner there; forks where it flips
    edge = fur(144, 9) * 0.5
    dark = np.clip((wave + width + edge) * 5 + 0.5, 0, 1)
    img = (np.zeros((N, N, 3), np.float32) + rgb('#F2EBDD')) * (1 - dark[..., None]) + rgb('#17130F') * dark[..., None]
    img *= (1 + fur(145, 11)[..., None] * 0.24 + (smooth_noise(3, 146)[..., None] - 0.5) * 0.10)
    return img

def long_fur(seed, length=17, steep=3):
    """Longer hairs lying mostly downwards (a coat brushed one way), centred on zero."""
    fine = np.random.default_rng(seed).random((N, N)).astype(np.float32)
    k = np.zeros((length, length), np.float32)
    for i in range(length): k[i, int(np.clip(length // 2 + (i - length // 2) / steep, 0, length - 1))] = 1
    k /= k.sum()
    return cv2.filter2D(np.pad(fine, length, mode='wrap'), -1, k)[length:-length, length:-length] - 0.5

def deer():
    # A fawn's coat: warm chestnut fur lying one way, with soft white spots in loose, uneven rows.
    # The spots are feathered into the coat hair by hair, not stamped on.
    r = np.random.default_rng(151)
    spots = np.zeros((N, N), np.float32)
    rows, per = 7, 6
    for row in range(rows):
        for col in range(per):
            if r.random() < 0.12: continue                               # a gap here and there
            x = (col + 0.5 + (0.5 if row % 2 else 0) + r.uniform(-0.28, 0.28)) * N / per
            y = (row + 0.5 + r.uniform(-0.3, 0.3)) * N / rows
            stamp(spots, x % N, y % N, r.uniform(6.5, 11), r.uniform(9, 15.5), r.uniform(-14, 14))
    spots = warp(wblur(spots, 2.6), 9, 8, 152)
    hair = long_fur(153)
    spots = np.clip((spots + hair * 0.9 - 0.36) * 4.2, 0, 1)             # ragged, hairy edges
    tone = smooth_noise(1.8, 154)[..., None]
    coat = (np.zeros((N, N, 3), np.float32) + rgb('#A9682F')) * (1 - tone * 0.55) + rgb('#C98E52') * tone * 0.55
    coat = coat * (1 - 0.22 * smooth_noise(5, 155)[..., None]) + rgb('#7C4520') * 0.22 * smooth_noise(5, 155)[..., None]
    img = coat * (1 - spots[..., None] * 0.93) + rgb('#F6EBDA') * spots[..., None] * 0.93
    img *= (1 + long_fur(156)[..., None] * 0.62 + fur(157, 7)[..., None] * 0.14)
    return img

def giraffe():
    # Big uneven patches with pale lines running between them, each patch darker towards its middle.
    r = np.random.default_rng(161)
    pts = []
    for _ in range(4000):
        p = r.random(2) * N
        if all(min(abs(p[0] - q[0]), N - abs(p[0] - q[0])) ** 2 + min(abs(p[1] - q[1]), N - abs(p[1] - q[1])) ** 2 > 78 ** 2 for q in pts):
            pts.append(p)
    d, gap, who = cells(np.array(pts))
    gap = warp(gap, 10, 7, 162)
    line = 9 + 5 * smooth_noise(4, 163)                                  # the pale lines are wider in places
    patch = np.clip((gap - line + fur(164, 7) * 3) / 2.5, 0, 1)
    deep = np.clip((gap - line) / 46, 0, 1)[..., None]
    each = (np.random.default_rng(165).random(len(pts)).astype(np.float32) - 0.5)[who][..., None] * 0.16
    brown = (rgb('#B26A2C') * (1 - deep * 0.5) + rgb('#7A3F18') * deep * 0.5) * (1 + each)
    img = (np.zeros((N, N, 3), np.float32) + rgb('#F1DDB6')) * (1 - patch[..., None]) + brown * patch[..., None]
    img *= (1 + fur(166, 9)[..., None] * 0.28 + (smooth_noise(3, 167)[..., None] - 0.5) * 0.12)
    return img

def hide():
    # A brown-and-cream cowhide: the same kind of blotch as the black cow print, in chestnut.
    b = blotches(171, 2.4, 0.46)
    tone = smooth_noise(3, 172)[..., None]
    brown = rgb('#8B4A22') * (1 - tone * 0.4) + rgb('#B06A35') * tone * 0.4
    img = (np.zeros((N, N, 3), np.float32) + rgb('#F3E9D9')) * (1 - b[..., None]) + brown * b[..., None]
    img *= (1 + long_fur(173, 15, 2)[..., None] * 0.5 + (smooth_noise(3, 174)[..., None] - 0.5) * 0.10)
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
save('zebra.webp', zebra())
save('deer.webp', deer())
save('giraffe.webp', giraffe())
save('hide.webp', hide())
save('cow.webp', cow())
save('scales-burgundy.webp', scales(rgb('#5A1622'), rgb('#1C0509'), rgb('#F0B0B8'), 51))
save('scales-black.webp', scales(rgb('#1B1A1D'), rgb('#030303'), rgb('#C8CCD4'), 52))
save('snake.webp', snake())
save('silver.webp', silver())
