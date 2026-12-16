"""ASCII black hole reel: 1080x1920, 30 fps, seamless loop, synthesized sound.

    python reel.py                   render black_hole_reel.mp4
    python reel.py --stills 2.8 5 9  save single frames (seconds) as PNG
"""
import argparse
import math
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

HERE = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30
CW, CH = 10, 20                 # ascii cell, px
SX, SY = 4, 6                   # rays per cell
COLS, ROWS = W // CW, H // CH
FONT = "C:/Windows/Fonts/consolab.ttf"

# ---- story, seconds ----
T_ENTER, T_SUCK, T_BOOM = 1.05, 1.75, 4.0
T_PLUNGE, T_BLACK, T_END = 14.2, 16.7, 17.6
BEATS = (6.4, 8.0, 9.6, 11.2, 12.8, 14.2)
COMMAND = "python black_hole.py"

#            t    dist  tilt  azim  roll  zoom (tan of half width)
CAMERA = [(4.0, 11.0, 5, 0, -24, .52),
          (5.4, 29.0, 9, 25, -14, .40),
          (7.4, 24.0, 14, 60, 12, .41),
          (9.6, 19.0, 40, 120, 26, .46),
          (11.3, 13.0, 9, 185, -10, .56),
          (12.8, 12.5, -13, 240, -22, .60),
          (14.2, 17.0, -30, 285, 0, .52),
          (15.4, 10.0, -46, 330, 50, .60),
          (16.7, 1.25, -62, 400, 170, .95)]
_c = np.array(CAMERA, float)
camera = PchipInterpolator(_c[:, 0], _c[:, 1:])


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- textures
def fbm(shape, sigmas, seed, mode="wrap"):
    rnd, out = np.random.default_rng(seed), np.zeros(shape)
    for s, w in sigmas:
        n = gaussian_filter(rnd.standard_normal(shape), s, mode=mode)
        out += w * n / n.std()
    return out / math.sqrt(sum(w * w for _, w in sigmas))


def gas_texture():
    # rows = radius, columns = angle; stretched along the orbit
    n = fbm((192, 1536), [((7, 130), 1), ((3, 60), .9), ((1.3, 24), .7),
                          ((.7, 9), .45)], 3)
    rings = gaussian_filter1d(np.random.default_rng(5).standard_normal(192), 1.6)
    n = n + .7 * (rings / rings.std())[:, None]
    return np.clip(np.exp(.75 * n - .25), .04, 5).astype(np.float32)


def sky_texture():
    h, w = 1024, 2048
    lat = np.linspace(-1, 1, h)[:, None]
    lon = np.linspace(0, 2 * np.pi, w, endpoint=False)[None]
    band = np.exp(-((lat - .28 * np.sin(lon + .6)) / .20) ** 2)
    cloud = np.exp(.8 * fbm((h, w), [(60, 1), (25, .8), (9, .5), (4, .3)], 11))
    dust = np.clip(1 - .8 * np.exp(.9 * fbm((h, w), [(30, 1), (10, .7)], 12) - 1), 0, 1)
    tint = np.clip(.5 + .3 * fbm((h, w), [(90, 1), (40, .5)], 13), 0, 1)[..., None]
    col = tint * np.array([.10, .22, .95]) + (1 - tint) * np.array([.75, .10, .60])
    sky = (band * cloud * dust * .085)[..., None] * col
    sky += (.004 * cloud)[..., None] * np.array([.15, .3, 1])
    rnd = np.random.default_rng(21)
    n = 9000
    y = (h * np.arccos(rnd.uniform(-1, 1, n)) / np.pi).astype(int) % h
    x = rnd.integers(0, w, n)
    mag = .12 * rnd.uniform(.004, 1, n) ** -.75
    hue = rnd.choice(3, n, p=[.6, .25, .15])
    stars = np.zeros((h, w, 3))
    stars[y, x] = mag[:, None] * np.array([[.6, .78, 1], [1, 1, 1], [1, .7, .4]])[hue]
    sky += gaussian_filter(stars, (.7, .7, 0), mode="wrap") * 5
    return sky.astype(np.float32)


def glyph_atlas(w, h):
    size = h
    while ImageFont.truetype(FONT, size).getlength("M") > w:
        size -= 1
    font = ImageFont.truetype(FONT, size)
    asc, desc = font.getmetrics()
    out = np.zeros((95, h, w), np.float32)
    for i in range(95):
        im = Image.new("L", (w, h))
        ImageDraw.Draw(im).text((0, (h - asc - desc) / 2), chr(32 + i), 255, font)
        out[i] = np.asarray(im, np.float32) / 255
    return out


def glyph_patterns(atlas):
    """Coverage of every glyph on the ray grid: lets us match shape, not only tone."""
    a = np.stack([gaussian_filter(g, 1.3, mode="constant") for g in atlas])
    ys = np.linspace(0, CH, SY + 1).astype(int)
    xs = np.linspace(0, CW, SX + 1).astype(int)
    p = np.zeros((95, SY, SX), np.float32)
    for j in range(SY):
        for i in range(SX):
            p[:, j, i] = a[:, ys[j]:ys[j + 1], xs[i]:xs[i + 1]].mean((1, 2))
    return (p / np.sort(p.mean((1, 2)))[-3]).reshape(95, -1)


# ---------------------------------------------------------------- ray tracer
@njit(fastmath=True)
def ramp(t):
    """Hot gas colour, linear light: crimson, orange, gold, white, blue-white."""
    if t < .35:
        k = t / .35
        return .30 * k + .05, .012 * k, .012 * k + .01
    if t < .65:
        k = (t - .35) / .3
        return .35 + .65 * k, .012 + .20 * k, .022
    if t < 1.0:
        k = (t - .65) / .35
        return 1.0, .212 + .42 * k, .022 + .20 * k
    k = min(1.0, (t - 1.0) / .55)
    return 1.0 - .25 * k, .632 + .26 * k, .222 + .85 * k


@njit(fastmath=True)
def gas_at(tex, row, col):
    nr, nc = tex.shape
    r0 = min(nr - 2, max(0, int(row)))
    fr = min(1.0, max(0.0, row - r0))
    c = col % nc
    c0 = int(c)
    fc = c - c0
    c0 %= nc
    c1 = (c0 + 1) % nc
    return ((tex[r0, c0] * (1 - fc) + tex[r0, c1] * fc) * (1 - fr)
            + (tex[r0 + 1, c0] * (1 - fc) + tex[r0 + 1, c1] * fc) * fr)


@njit(fastmath=True)
def sky_at(sky, x, y, z):
    h, w, _ = sky.shape
    v = math.acos(min(1.0, max(-1.0, y))) / math.pi * (h - 1.001)
    u = (math.atan2(z, x) / (2 * math.pi) + .5) * w
    j, i = int(v), int(u)
    fv, fu = v - j, u - i
    i0, i1 = i % w, (i + 1) % w
    a, b = (1 - fu) * (1 - fv), fu * (1 - fv)
    c, d = (1 - fu) * fv, fu * fv
    p, q, r, s = sky[j, i0], sky[j, i1], sky[j + 1, i0], sky[j + 1, i1]
    return (a * p[0] + b * q[0] + c * r[0] + d * s[0],
            a * p[1] + b * q[1] + c * r[1] + d * s[1],
            a * p[2] + b * q[2] + c * r[2] + d * s[2])


RIN = 2.5


@njit(fastmath=True)
def trace(x, y, z, vx, vy, vz, t, rout, power, jet, jet_h, waves, spots, tex, sky):
    hx, hy, hz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    k = -1.5 * (hx * hx + hy * hy + hz * hz)
    R = G = B = 0.0
    trans = 1.0
    nr, nc = tex.shape
    cyc = 16.0
    t1, t2 = t % cyc, (t + cyc / 2) % cyc
    w1 = 1 - abs(2 * t1 / cyc - 1)
    for _ in range(420):
        r2 = x * x + y * y + z * z
        if r2 < 1.0:
            return R, G, B
        r = math.sqrt(r2)
        if r > 48 and x * vx + y * vy + z * vz > 0:
            break
        dt = .055 * r
        rho2 = x * x + z * z
        ay = abs(y)
        if jet > 0 and ay < jet_h + 2 and rho2 < (1.5 + .3 * ay) ** 2:
            dt = min(dt, .28 + .02 * ay)
        a = k / (r2 * r2 * r) * dt
        vx += a * x
        vy += a * y
        vz += a * z
        nx, ny, nz = x + vx * dt, y + vy * dt, z + vz * dt

        # relativistic jets
        if jet > 0 and .9 < ay < jet_h + 1:
            wj = .16 + .062 * ay
            q = rho2 / (wj * wj)
            if q < 9:
                ph = math.atan2(z, x)
                knots = .55 + .45 * math.sin(ay * 1.15 - t * 11) * math.sin(ay * .43 - t * 6.1 + 1)
                helix = .6 + .4 * math.cos(ph * 2 - ay * .8 + t * 9)
                front = min(1.0, max(0.0, jet_h + 1 - ay))
                d = jet * knots * helix * front / (1 + .07 * ay) * dt * trans
                core = math.exp(-q * 2.2) * d
                halo = math.exp(-q * .6) * d
                R += .85 * core + .10 * halo
                G += 1.05 * core + .22 * halo
                B += 1.5 * core + .85 * halo

        if (y > 0) != (ny > 0):
            f = y / (y - ny)
            qx, qz = x + (nx - x) * f, z + (nz - z) * f
            q = math.sqrt(qx * qx + qz * qz)
            # shock waves running through the disk plane
            for i in range(waves.shape[0]):
                d = (q - waves[i, 0]) / waves[i, 1]
                if abs(d) < 3 and q > 1.5:
                    e = math.exp(-d * d) * waves[i, 2] * trans
                    R += e * .55
                    G += e * .80
                    B += e * 1.3
            if RIN < q < rout:
                beta = math.sqrt(.5 / (q - 1))
                vn = math.sqrt(vx * vx + vy * vy + vz * vz)
                toward = -(qz * vx - qx * vz) / (q * vn) * beta
                g = math.sqrt(1 - beta * beta) / (1 - toward) * math.sqrt(1 - 1 / q)
                phi = math.atan2(qz, qx)
                om = 4.6 * q ** -1.5
                row = (q - RIN) / (9.6 - RIN) * (nr - 1)
                c = phi / (2 * math.pi) * nc
                o = om / (2 * math.pi) * nc
                n = w1 * gas_at(tex, row, c + o * t1) + (1 - w1) * gas_at(tex, row, c + o * t2)
                edge = min(1.0, (q - RIN) / .25) * min(1.0, (rout - q) / 2.2)
                hot = 0.0
                for i in range(spots.shape[0]):
                    dr = (q - spots[i, 0]) / .30
                    if abs(dr) < 3:
                        # bright head, tail stretched behind it
                        dp = (phi + spots[i, 1] + spots[i, 2] * t) % (2 * math.pi)
                        hot += math.exp(-dr * dr) * (math.exp(-dp * 2.6)
                                                     + math.exp(-(2 * math.pi - dp) * 14))
                fall = (RIN / q) ** 1.5
                e = (n * fall * 2.6 + hot * 2.8 * (RIN / q) ** .6) * edge * power * g ** 3
                cr, cg, cb = ramp((RIN / q) ** .62 * g * (.80 + .18 * min(2.0, n) + .3 * hot)
                                  * (.9 + .1 * power))
                R += cr * e * trans
                G += cg * e * trans
                B += cb * e * trans
                trans *= 1 - edge * min(.93, .35 + .45 * n)
                if trans < .02:
                    return R, G, B
        x, y, z = nx, ny, nz
    vn = math.sqrt(vx * vx + vy * vy + vz * vz)
    sr, sg, sb = sky_at(sky, vx / vn, vy / vn, vz / vn)
    return R + sr * trans, G + sg * trans, B + sb * trans


@njit(parallel=True, fastmath=True)
def trace_image(cam, right, up, fwd, zoom, t, rout, power, jet, jet_h, waves, spots, tex, sky):
    nw, nh = COLS * SX, ROWS * SY
    out = np.empty((nh, nw, 3), np.float32)
    for j in prange(nh):
        py = (1 - 2 * (j + .5) / nh) * zoom * H / W
        for i in range(nw):
            px = (2 * (i + .5) / nw - 1) * zoom
            dx = fwd[0] + right[0] * px + up[0] * py
            dy = fwd[1] + right[1] * px + up[1] * py
            dz = fwd[2] + right[2] * px + up[2] * py
            n = math.sqrt(dx * dx + dy * dy + dz * dz)
            r, g, b = trace(cam[0], cam[1], cam[2], dx / n, dy / n, dz / n, t, rout, power,
                            jet, jet_h, waves, spots, tex, sky)
            out[j, i, 0] = r
            out[j, i, 1] = g
            out[j, i, 2] = b
    return out


@njit(parallel=True, fastmath=True)
def to_ascii(rays, atlas, pats, prev, exposure):
    """Ray image -> glyph per cell (best match of shape and tone) -> linear picture."""
    img = np.zeros((H, W, 3), np.float32)
    ns = SX * SY
    for cy in prange(ROWS):
        p = np.empty(ns, np.float32)
        for cx in range(COLS):
            r = g = b = 0.0
            for j in range(SY):
                for i in range(SX):
                    c = rays[cy * SY + j, cx * SX + i]
                    r += c[0]
                    g += c[1]
                    b += c[2]
                    lum = (.35 * c[0] + .45 * c[1] + .2 * c[2]) * exposure
                    p[j * SX + i] = 1.05 * (1 - math.exp(-2.6 * lum)) ** .55
            r, g, b = r * exposure / ns, g * exposure / ns, b * exposure / ns
            best, bi, ep = 1e9, 0, 1e9
            for q in range(pats.shape[0]):
                e = 0.0
                for m in range(ns):
                    d = p[m] - pats[q, m]
                    e += d * d
                if q == prev[cy, cx]:
                    ep = e
                if e < best:
                    best, bi = e, q
            if ep < best * 1.12 + .05:      # keep the old glyph: less noise
                bi = prev[cy, cx]
            prev[cy, cx] = bi
            top = max(r, g, b, 1e-6)
            v = 1 - math.exp(-2.2 * top)
            gain = (.34 + 1.75 * v) * min(1.0, top * 22) / top
            white = max(0.0, v - .80) * 2.2
            fr, fg, fb = r * gain + white, g * gain + white, b * gain + white
            fill = .11 * v * v / top
            for y in range(CH):
                for x in range(CW):
                    a = atlas[bi, y, x]
                    img[cy * CH + y, cx * CW + x, 0] = fr * a + r * fill * (1 - a)
                    img[cy * CH + y, cx * CW + x, 1] = fg * a + g * fill * (1 - a)
                    img[cy * CH + y, cx * CW + x, 2] = fb * a + b * fill * (1 - a)
    return img


# ---------------------------------------------------------------- flying text
@njit(fastmath=True)
def draw_glyphs(img, atlas, ids, xs, ys, scale, rot, cols):
    _, gh, gw = atlas.shape
    for n in range(len(ids)):
        s = scale[n]
        if s < .04:
            continue
        ca, sa = math.cos(rot[n]) / s, math.sin(rot[n]) / s
        rad = s * .5 * math.sqrt(gh * gh + gw * gw) + 1
        g = atlas[ids[n]]
        for y in range(max(0, int(ys[n] - rad)), min(H, int(ys[n] + rad) + 1)):
            for x in range(max(0, int(xs[n] - rad)), min(W, int(xs[n] + rad) + 1)):
                dx, dy = x + .5 - xs[n], y + .5 - ys[n]
                u = dx * ca + dy * sa + gw / 2 - .5
                v = -dx * sa + dy * ca + gh / 2 - .5
                if u < 0 or v < 0 or u >= gw - 1 or v >= gh - 1:
                    continue
                i, j = int(u), int(v)
                fu, fv = u - i, v - j
                a = ((g[j, i] * (1 - fu) + g[j, i + 1] * fu) * (1 - fv)
                     + (g[j + 1, i] * (1 - fu) + g[j + 1, i + 1] * fu) * fv)
                for c in range(3):
                    img[y, x, c] += a * cols[n, c]


class Text:
    """Typed command, flood of source code, then everything spirals into a point."""
    GW, GH = 18, 36
    BW, BH = 44, 88

    def __init__(self):
        self.small, self.big = glyph_atlas(self.GW, self.GH), glyph_atlas(self.BW, self.BH)
        src = [s.strip() for s in Path(__file__).read_text("utf-8").splitlines()]
        src = [s for s in src if len(s) > 14][40:]
        cols, rows = W // self.GW, H // self.GH + 1
        rnd = np.random.default_rng(1)
        ids, pos, col = [], [], []
        blue, white, gold, green = (.10, .42, 1), (.55, .62, .75), (1, .42, .06), (.08, .75, .30)
        k = 0
        for r in range(rows):
            text = ""
            while len(text) < cols:     # pack lines so the screen is full
                text += src[k % len(src)] + "  "
                k += 1
            c = white
            for i, ch in enumerate(text[:cols]):
                if ch in "([{=+-*/<>,.:)]}":
                    cc = blue
                elif ch.isdigit():
                    cc = gold
                else:
                    if i == 0 or text[i - 1] == " ":
                        c = (white, white, green, blue, gold)[rnd.integers(5)]
                    cc = c
                if 32 < ord(ch) < 127:
                    ids.append(ord(ch) - 32)
                    pos.append(((i + .5) * self.GW, (r + .5) * self.GH))
                    col.append(cc)
        self.ids, self.pos, self.col = np.array(ids), np.array(pos, float), np.array(col) * .55
        self.rnd = rnd.uniform(0, 1, len(ids))
        d = self.pos - (W / 2, H / 2)
        self.r0, self.a0 = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])

    def command(self, img, typed, cursor=True, fly=0.0):
        s = "> " + COMMAND[:typed]
        n = len(s)
        x0 = (W - (len(COMMAND) + 2.5) * self.BW) / 2
        ids = np.array([ord(c) - 32 for c in s])
        xs = x0 + (np.arange(n) + .5) * self.BW
        ys = np.full(n, H / 2.0)
        col = np.tile(np.array([.85, .92, 1.0]), (n, 1))
        col[0] = (1, .42, .06)
        sc, ro = np.ones(n), np.zeros(n)
        if fly > 0:
            dx = xs - W / 2
            u = np.clip(fly * 1.5 - np.abs(dx) / W, 0, 1) ** 2.5
            r = np.abs(dx) * (1 - u)
            base = np.where(dx > 0, 0, np.pi)
            a = base + 2.0 * np.log((np.abs(dx) + 12) / (r + 12))
            xs, ys = W / 2 + r * np.cos(a), H / 2 + r * np.sin(a)
            sc, ro = (1 - u) ** .7, a - base
            col = col * (1 + 2 * u[:, None])
        draw_glyphs(img, self.big, ids, xs, ys, sc, ro, col)
        if cursor:
            x = int(x0 + n * self.BW)
            img[H // 2 - 34:H // 2 + 34, x + 4:x + self.BW - 4] += (1, .42, .06)

    def flood(self, img, t):
        rows = self.pos[:, 1] / H
        # code pours down the screen
        age = (t - T_ENTER) / .55 - rows * .8 - self.rnd * .25
        ids = np.where((age < .25) | (self.rnd > .985),
                       (self.ids * 7 + int(t * 30) * 13 + (self.rnd * 900).astype(int)) % 94 + 1,
                       self.ids)
        sub = 6 if t > T_SUCK else 1
        for k in range(sub):            # motion blur along the spiral
            tt = t - k / sub / FPS * 1.3
            delay = self.r0 / self.r0.max() * 1.05 + self.rnd * .22
            u = np.clip((tt - T_SUCK - delay) / .78, 0, 1)
            pull = smooth((tt - T_SUCK) / 1.2)
            r = self.r0 * (1 - u ** 2.4) * (1 - .10 * pull * np.exp(-self.r0 / 420))
            a = self.a0 + 1.9 * np.log((self.r0 + 30) / (r + 30)) + .10 * pull * np.exp(-self.r0 / 500)
            jit = 2.5 * pull * (1 - u)
            xs = W / 2 + r * np.cos(a) + jit * np.sin(tt * 70 + self.rnd * 99)
            ys = H / 2 + r * np.sin(a) + jit * np.cos(tt * 83 + self.rnd * 77)
            vis = (age > 0) * (u < 1) * (1 + 2.5 * np.exp(-np.maximum(age, 0) * 7))
            h = (u ** 1.5)[:, None]
            col = self.col * (1 - h) + h * np.array([2.6, .95, .22]) * (1 + 1.5 * h)
            draw_glyphs(img, self.small, ids, xs, ys,
                        (1 - u ** 3) ** .6 * (vis > 0), a - self.a0,
                        col * vis[:, None] / sub * (1 + .6 * (sub > 1)))


@njit(parallel=True, fastmath=True)
def add_glow(img, cx, cy, size, r, g, b):
    for y in prange(H):
        for x in range(W):
            d = ((x - cx) ** 2 + (y - cy) ** 2) / (size * size)
            e = 1 / (1 + d) ** 1.6
            # anamorphic streak
            e += .5 * math.exp(-abs(y - cy) / (size * .10 + 1)) / (1 + ((x - cx) / (size * 6)) ** 2)
            img[y, x, 0] += r * e
            img[y, x, 1] += g * e
            img[y, x, 2] += b * e


# ---------------------------------------------------------------- lens and film
@njit(parallel=True, fastmath=True)
def shrink(img):
    h, w = H // 4, W // 4
    out = np.zeros((h, w, 3), np.float32)
    for y in prange(h):
        for x in range(w):
            for c in range(3):
                s = 0.0
                for j in range(4):
                    for i in range(4):
                        s += img[y * 4 + j, x * 4 + i, c]
                out[y, x, c] = s / 16
    return out


@njit(fastmath=True)
def sample(a, x, y, c):
    h, w, _ = a.shape
    i = min(w - 2, max(0, int(x)))
    j = min(h - 2, max(0, int(y)))
    fx, fy = min(1.0, max(0.0, x - i)), min(1.0, max(0.0, y - j))
    return ((a[j, i, c] * (1 - fx) + a[j, i + 1, c] * fx) * (1 - fy)
            + (a[j + 1, i, c] * (1 - fx) + a[j + 1, i + 1, c] * fx) * fy)


@njit(parallel=True, fastmath=True)
def finish(img, bloom, dx, dy, aberr, flash, gain):
    out = np.empty((H, W, 3), np.uint8)
    for y in prange(H):
        ny = y / H - .5
        for x in range(W):
            nx = x / W - .5
            rr = nx * nx + ny * ny
            vig = 1 - .55 * rr
            for c in range(3):
                k = 1 + (c - 1) * aberr * (.15 + rr)
                sx = (nx * k + .5) * W + dx
                sy = (ny * k + .5) * H + dy
                v = sample(img, sx, sy, c) + sample(bloom, sx / 4 - .375, sy / 4 - .375, c)
                v = max(0.0, v * vig * gain + flash)
                v = v * v / (v + .022)                     # deep blacks
                v = v * (1 + .12 * v) / (1 + .62 * v)      # soft shoulder
                out[y, x, c] = int(min(1.0, v * 1.12) ** (1 / 2.2) * 255 + .5)
    return out


def post(img, t, strength=1.0, shake=0.0, aberr=.002, flash=0.0, gain=1.0):
    s = shrink(img)
    bloom = sum(w * gaussian_filter(s, (sg, sg, 0), truncate=3)
                for sg, w in ((2, .34), (6, .22), (20, .13)))
    dx = shake * (math.sin(t * 91) + .6 * math.sin(t * 57 + 2))
    dy = shake * (math.cos(t * 83) + .6 * math.sin(t * 49))
    return finish(img, (bloom * strength).astype(np.float32), dx, dy, aberr, flash, gain)


# ---------------------------------------------------------------- director
def beat(t, decay=3.0):
    return sum(math.exp(-(t - b) * decay) for b in BEATS if t >= b)


class Reel:
    def __init__(self):
        self.text = Text()
        self.atlas = glyph_atlas(CW, CH)
        self.pats = glyph_patterns(self.atlas)
        self.tex, self.sky = gas_texture(), sky_texture()
        self.prev = np.zeros((ROWS, COLS), np.int64)
        rnd = np.random.default_rng(8)
        r = np.array([3.1, 3.9, 4.8, 5.9, 7.2])
        self.spots = np.stack([r, rnd.uniform(0, 6.28, 5), 4.6 * r ** -1.5], 1)

    def hole(self, t):
        s = t - T_BOOM
        dist, tilt, az, roll, zoom = map(float, camera(min(t, T_BLACK)))
        tilt, az, roll = map(math.radians, (tilt, az, roll))
        cam = dist * np.array([math.cos(tilt) * math.sin(az), math.sin(tilt),
                               -math.cos(tilt) * math.cos(az)])
        fwd = -cam / dist
        right = np.array([math.cos(az), 0, math.sin(az)])
        up = np.cross(fwd, right)
        cr, sr = math.cos(roll), math.sin(roll)
        right, up = right * cr + up * sr, up * cr - right * sr
        b = beat(t)
        waves = [(1.5 + 15 * s, .5 + .35 * s, 5 * math.exp(-1.1 * s)),
                 (1.5 + 8 * s, .3 + .2 * s, 4 * math.exp(-1.3 * s))]
        waves += [(1.5 + 9 * (t - q), .22 + .25 * (t - q), 1.5 * math.exp(-2.2 * (t - q)))
                  for q in BEATS if 0 <= t - q < 2.5]
        rout = RIN + .05 + 7.0 * (1 - math.exp(-2.1 * s))
        power = (1 + 2.2 * math.exp(-1.6 * s)) * (1 + .45 * b)
        jet = .50 * smooth(s / .25) * (1 + .9 * b) + 1.0 * math.exp(-1.5 * s)
        jet *= 1 - smooth((t - 15.3) / .8)      # nothing but the shadow at the end
        rays = trace_image(cam, right, up, fwd, zoom, t, rout, power, jet,
                           1 + 26 * s, np.array(waves), self.spots, self.tex, self.sky)
        img = to_ascii(rays, self.atlas, self.pats, self.prev, .95)
        dive = clamp((t - T_PLUNGE) / (T_BLACK - T_PLUNGE))
        boom = math.exp(-2.2 * s)
        return post(img, t, 1.0 + .5 * b,
                    shake=26 * boom + 5 * b * math.exp(-b) + 9 * dive ** 3,
                    aberr=.003 + .05 * boom + .010 * min(1, b) + .04 * dive ** 3,
                    flash=3.0 * math.exp(-12 * s),
                    gain=1 - smooth((t - T_BLACK + .28) / .28))

    def frame(self, t):
        if T_BOOM <= t < T_BLACK:
            return self.hole(t)
        img = np.zeros((H, W, 3), np.float32)
        if t >= T_BLACK:                                        # back to the prompt
            if t > T_BLACK + .25:
                self.text.command(img, 0, cursor=(t % .5) < .3 or t > T_END - .2)
            return post(img, t)
        if t < T_ENTER:
            self.text.command(img, int(clamp((t - .12) / .70) * len(COMMAND) + .001))
            return post(img, t)
        self.text.flood(img, t)
        k = clamp((t - T_SUCK) / (3.80 - T_SUCK))
        if t < T_SUCK + 1.0:
            # keep the command readable over the code
            fly = clamp((t - T_SUCK - .1) / .9)
            img[H // 2 - 60:H // 2 + 60] *= .12 + .88 * smooth(fly * 3)
            self.text.command(img, len(COMMAND), cursor=False, fly=fly)
        if k > 0:
            out = smooth((t - 3.62) / .22)                      # collapse before the blast
            e = k ** 3 * 5 * (1 - out)
            add_glow(img, W / 2, H / 2, (6 + 46 * k ** 2) * (1 - .9 * out), e, e * .62, e * .30)
        return post(img, t, 1.1, shake=7 * k ** 2, aberr=.002 + .03 * k ** 3,
                    flash=.25 * math.exp(-(t - T_ENTER) * 14),
                    gain=1 - smooth((t - 3.76) / .1))


# ---------------------------------------------------------------- sound
def soundtrack(path):
    sr = 48000
    n = int(T_END * sr)
    t = np.arange(n) / sr
    rnd = np.random.default_rng(4)
    dry, wet = np.zeros((n, 2)), np.zeros((n, 2))

    def put(bus, sig, at, gain=1.0, pan=0.0):
        i = int(at * sr)
        sig = sig[:max(0, n - i)]
        bus[i:i + len(sig), 0] += sig * gain * math.sqrt((1 - pan) / 2)
        bus[i:i + len(sig), 1] += sig * gain * math.sqrt((1 + pan) / 2)

    def band(x, lo, hi):
        return sosfilt(butter(2, (lo, hi), "band", fs=sr, output="sos"), x)

    def span(a, b):
        return np.clip((t - a) / (b - a), 0, 1)

    # keys
    for i in range(len(COMMAND)):
        m = np.arange(int(.05 * sr)) / sr
        key = band(rnd.standard_normal(len(m)), 1500, 6000) * np.exp(-m * 160)
        key += .5 * np.sin(2 * np.pi * rnd.uniform(170, 230) * m) * np.exp(-m * 90)
        put(dry, key, .12 + .70 * i / len(COMMAND) + rnd.uniform(0, .012), .30, rnd.uniform(-.3, .3))
    m = np.arange(int(.4 * sr)) / sr
    put(wet, np.sin(2 * np.pi * 75 * m) * np.exp(-m * 14) + band(rnd.standard_normal(len(m)), 800, 4000)
        * np.exp(-m * 60), T_ENTER, .8)
    # data pouring
    for i in range(70):
        m = np.arange(int(.03 * sr)) / sr
        put(wet, np.sin(2 * np.pi * rnd.choice([1175, 1397, 1760, 2349, 2794]) * m) * np.exp(-m * 130),
            rnd.uniform(T_ENTER, T_SUCK + .5), .055, rnd.uniform(-.9, .9))
    # suction: noise and tone rising, cut dead before the blast
    k = span(T_ENTER + .3, 3.80)
    gate = (t < 3.80) * k ** 2.5
    for c in range(2):
        x = rnd.standard_normal(n)
        dry[:, c] += (band(x, 200, 900) * (1 - k) + band(x, 1500, 7000) * k) * gate * .55
    ph = 2 * np.pi * np.cumsum(55 * 2 ** (3.2 * k ** 1.6)) / sr
    dry += ((np.sin(ph) + .5 * np.sin(ph * 1.5) + .3 * np.sin(ph * 2.01)) * gate * .22
            * (.7 + .3 * np.sin(2 * np.pi * np.cumsum(4 + 22 * k) / sr)))[:, None]

    def impact(size):
        m = np.arange(int((1.0 + 2.6 * size) * sr)) / sr
        f = 30 + 85 * np.exp(-m * (11 - 5 * size))
        s = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-m * (3.8 - 2.5 * size))
        return np.tanh(2.2 * s) + band(rnd.standard_normal(len(m)), 60, 1500) * np.exp(-m * 6) * .9 * size

    put(dry, impact(1), T_BOOM, 1.15)
    put(wet, impact(1), T_BOOM, .8)
    for b in BEATS:
        put(dry, impact(.15), b, .62)
        put(wet, impact(.2), b, .35)
        m = np.arange(int(.5 * sr)) / sr    # breath before the hit
        put(wet, band(rnd.standard_normal(len(m)), 500, 5000) * (m / .5) ** 4, b - .5, .22)
    # pad
    body = span(T_BOOM, T_BOOM + 1.6) * (1 - span(T_BLACK - .12, T_BLACK))
    swell = .55 + .45 * span(6, 14)
    chords = [(4.0, (36.71, 73.42, 110.0, 174.61, 220.0)), (8.0, (29.14, 58.27, 116.54, 174.61, 233.08)),
              (11.2, (32.70, 65.41, 130.81, 164.81, 196.0)), (14.2, (36.71, 73.42, 146.83, 220.0, 293.66))]
    for i, (at, notes) in enumerate(chords):
        end = chords[i + 1][0] if i + 1 < len(chords) else T_END + 1
        env = span(at - .25, at + .25) * (1 - span(end - .25, end + .25)) * body * swell
        for j, f in enumerate(notes):
            for c in range(2):
                x = sum(np.sin(2 * np.pi * f * h * (1 + d) * t + rnd.uniform(0, 6)) / h ** 1.5
                        for h in (1, 2, 3, 4) for d in (-.0022, .0019))
                wet[:, c] += x * env * (.085 if j < 2 else .042)
        # glassy arpeggio, doubles in speed for the second half
        step = .2 if at >= 8 else .4
        tones = [notes[2] * 4, notes[3] * 4, notes[4] * 4, notes[3] * 8, notes[4] * 4, notes[3] * 4]
        for q in range(int(round((min(end, T_BLACK - .2) - max(at, 5.6)) / step))):
            m = np.arange(int(.9 * sr)) / sr
            tone = (np.sin(2 * np.pi * tones[q % 6] * m) + .25 * np.sin(4 * np.pi * tones[q % 6] * m)) \
                * np.exp(-m * 5.5) * np.minimum(1, m * 200)
            put(wet, tone, max(at, 5.6) + q * step, .062, .6 * math.sin(q * 1.7))
    # plunge: everything slides down
    k = span(T_PLUNGE, T_BLACK)
    gate = k ** 2.2 * (t < T_BLACK)
    for c in range(2):
        x = rnd.standard_normal(n)
        dry[:, c] += (band(x, 150, 700) + band(x, 900, 5000) * k) * gate * .55
    ph = 2 * np.pi * np.cumsum(220 * 2 ** (-2.6 * k)) / sr
    dry += (np.sin(ph) * gate * .35)[:, None]
    # hall
    m = np.arange(int(2.6 * sr)) / sr
    for c in range(2):
        ir = band(rnd.standard_normal(len(m)), 120, 5500) * np.exp(-m * 2.6)
        ir /= np.sqrt((ir ** 2).sum())
        wet[:, c] = wet[:, c] * .8 + fftconvolve(wet[:, c], ir)[:n] * .55
    # vacuum before the blast and after the horizon
    duck = 1 - span(3.79, 3.81) * (t < T_BOOM) * .97
    duck *= 1 - span(T_BLACK - .03, T_BLACK + .04) * .93
    mix = np.tanh((dry + wet) * duck[:, None] * 1.1)
    mix *= np.minimum(1, (T_END - t) / .25)[:, None]
    mix *= .93 / np.abs(mix).max()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((mix * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", type=float, nargs="+")
    ap.add_argument("--out", default=str(HERE / "black_hole_reel.mp4"))
    a = ap.parse_args()
    reel = Reel()
    if a.stills:
        for t in a.stills:
            Image.fromarray(reel.frame(t)).save(Path(a.out).with_name(f"still_{t:05.2f}.png"))
        return
    wav = Path(a.out).with_suffix(".wav")
    soundtrack(wav)
    total = round(T_END * FPS)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(wav),
         "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow",
         "-crf", "17", "-maxrate", "25M", "-bufsize", "50M", "-pix_fmt", "yuv420p",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(total):
        ff.stdin.write(reel.frame(i / FPS).tobytes())
        if i % 60 == 59:
            print(f"{i + 1}/{total}  {time.time() - t0:.0f}s", flush=True)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    wav.unlink()
    print(a.out)


if __name__ == "__main__":
    main()
