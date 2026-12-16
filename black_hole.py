#!/usr/bin/env python3
"""ASCII black hole in your terminal. Standard library only.

Light rays are bent by Schwarzschild gravity (horizon radius = 1), so the far
side of the disk shows up above and below the shadow. Ray paths are computed
once per window size; only the gas changes from frame to frame.

    python black_hole.py              animation (Ctrl+C quits; q or Esc on Windows)
    python black_hole.py --tilt 25    camera tilt above the disk, degrees
    python black_hole.py --once       a single frame
"""
import argparse
import math
import os
import random
import shutil
import sys
import time

RAMP = " .,:;-~=+*coxOX#%8@"
DISK_IN, DISK_OUT = 2.6, 9.0
CAM = 24.0
TEX_R, TEX_PHI = 48, 512
CYCLE = 24.0  # gas pattern refresh, so it never winds up forever
TAU = 2 * math.pi


def palette():
    """256 colours of hot gas: dark red, orange, white."""
    stops = [(0, (50, 8, 4)), (.3, (170, 45, 8)), (.55, (255, 125, 25)),
             (.8, (255, 205, 110)), (1, (255, 250, 235))]
    out = []
    for i in range(256):
        v = i / 255
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if v <= b:
                k = (v - a) / (b - a)
                rgb = [int(x + (y - x) * k) for x, y in zip(ca, cb)]
                break
        out.append("\x1b[38;2;%d;%d;%dm" % tuple(rgb))
    return out


def gas_texture():
    """Clumpy gas pattern, stretched along the orbits, seamless around the circle."""
    rnd = random.Random(7)
    waves = [(rnd.randint(1, 14), rnd.uniform(-2.5, 2.5), rnd.uniform(0, TAU),
              rnd.uniform(.4, 1)) for _ in range(16)]
    norm = math.sqrt(sum(a * a for *_, a in waves) / 2)
    tex = []
    for i in range(TEX_R):
        r = DISK_IN + (DISK_OUT - DISK_IN) * i / (TEX_R - 1)
        ring = .85 + .15 * math.sin(r * 9)
        tex.append([ring * min(1.7, max(.2, 1 + .38 / norm * sum(
            a * math.sin(m * j / TEX_PHI * TAU + k * r + p)
            for m, k, p, a in waves))) for j in range(TEX_PHI)])
    return tex


def trace(px, py, tilt):
    """Follow a ray from the camera. Returns (disk hits, whether it escaped)."""
    s, c = math.sin(tilt), math.cos(tilt)
    # camera at (0, CAM*s, -CAM*c), looking at the centre
    x, y, z = 0.0, CAM * s, -CAM * c
    vx, vy, vz = px / CAM, -s + py / CAM * c, c + py / CAM * s
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    vx, vy, vz = vx / n, vy / n, vz / n
    hx, hy, hz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    k = -1.5 * (hx * hx + hy * hy + hz * hz)
    hits = []
    for _ in range(600):
        r2 = x * x + y * y + z * z
        if r2 < 1.0:
            return hits, False
        if r2 > CAM * CAM * 1.1:
            break
        r = math.sqrt(r2)
        dt = min(.8, .07 * r)
        a = k / (r2 * r2 * r) * dt
        vx, vy, vz = vx + a * x, vy + a * y, vz + a * z
        nx, ny, nz = x + vx * dt, y + vy * dt, z + vz * dt
        if (y > 0) != (ny > 0):
            f = y / (y - ny)
            qx, qz = x + (nx - x) * f, z + (nz - z) * f
            q = math.hypot(qx, qz)
            if DISK_IN < q < DISK_OUT:
                hits.append((qx, qz, q, vx / math.sqrt(vx*vx + vy*vy + vz*vz)
                             , vz / math.sqrt(vx*vx + vy*vy + vz*vz)))
        x, y, z = nx, ny, nz
    return hits, True


def shade(hit):
    """Constant part of the glow of a disk point, plus data to rotate it."""
    x, z, r, vx, vz = hit
    beta = math.sqrt(.5 / (r - 1))
    # gas moves along (z, -x)/r; the ray leaves the camera, hence the minus
    toward = -(z * vx - x * vz) / r * beta
    g = math.sqrt(1 - beta * beta) / (1 - toward) * math.sqrt(1 - 1 / r)
    edge = min(1, (r - DISK_IN) / .35) * min(1, (DISK_OUT - r) / 2.5)
    glow = 2.1 * (DISK_IN / r) ** 1.15 * g ** 2.2 * edge
    row = int((r - DISK_IN) / (DISK_OUT - DISK_IN) * (TEX_R - 1))
    return (glow, row, math.atan2(z, x) / TAU * TEX_PHI,
            3.2 * r ** -1.5 / TAU * TEX_PHI)


def build(w, h, tilt, progress=None):
    """Screen map: disk points and an optional star for every cell."""
    unit = max(21.5 / w, 12.5 / (2 * h))  # cell width; height is twice that
    rnd = random.Random(42)
    rows = []
    for j in range(h):
        py = ((h - 1) / 2 - j) * 2 * unit
        half = [trace((i - (w - 1) / 2) * unit, py, tilt)
                for i in range((w + 1) // 2)]
        # ray paths are symmetric: mirror the right half
        right = [([(-x, z, r, -vx, vz) for x, z, r, vx, vz in hs], esc)
                 for hs, esc in reversed(half[:w // 2])]
        row = []
        for hs, esc in half + right:
            star = None
            if esc and not hs and rnd.random() < .035:
                star = (rnd.choice("...''`+*"), rnd.uniform(0, TAU),
                        rnd.uniform(.5, 2.5))
            row.append(([shade(p) for p in hs], star))
        rows.append(row)
        if progress:
            progress((j + 1) / h)
    return rows


def render(rows, tex, pal, t, color):
    t1, t2 = t % CYCLE, (t + CYCLE / 2) % CYCLE
    w1 = 1 - abs(2 * t1 / CYCLE - 1)
    w2 = 1 - w1
    top = len(RAMP) - 1
    lines = []
    for row in rows:
        out, last = [], None
        for hits, star in row:
            if hits:
                v = 0.0
                for glow, ri, phi, om in hits:
                    line = tex[ri]
                    v += glow * (w1 * line[int(phi + om * t1) % TEX_PHI]
                                 + w2 * line[int(phi + om * t2) % TEX_PHI])
                v = 1 - math.exp(-1.25 * v)
                ch, code = RAMP[int(v * top + .5)], pal[int(v * 255)]
            elif star:
                b = int(120 + 75 * math.sin(star[1] + t * star[2]))
                ch, code = star[0], "\x1b[38;2;%d;%d;%dm" % (b, b, b + 50)
            else:
                out.append(" ")
                continue
            if color and code != last:
                out.append(code)
                last = code
            out.append(ch)
        lines.append("".join(out))
    return lines


def quit_pressed():
    if os.name != "nt" or not sys.stdin.isatty():
        return False
    import msvcrt
    while msvcrt.kbhit():
        if msvcrt.getwch().lower() in ("q", "й", "\x1b"):
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description="ASCII black hole")
    ap.add_argument("--tilt", type=float, default=9, help="camera tilt, 1..80")
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--once", action="store_true", help="print one frame and exit")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--size", help="e.g. 100x32; default is the window size")
    args = ap.parse_args()
    tilt = math.radians(min(80, max(1, args.tilt)))
    fixed = tuple(map(int, args.size.lower().split("x"))) if args.size else None

    def size():
        if fixed:
            return fixed
        c, l = shutil.get_terminal_size((100, 32))
        return max(20, c - 1), max(8, l - 1)

    if os.name == "nt":
        os.system("")  # enables ANSI codes in the old Windows console
    tex, pal = gas_texture(), palette()
    if args.once:
        print("\n".join(render(build(*size(), tilt), tex, pal, 5, not args.no_color))
              + ("" if args.no_color else "\x1b[0m"))
        return

    out = sys.stdout

    def progress(p):
        n = int(p * 24)
        out.write("\x1b[H\x1b[0m gravity [" + "#" * n + "." * (24 - n) + "]")
        out.flush()

    out.write("\x1b[?1049h\x1b[?25l")
    try:
        cur, rows, start = None, None, time.perf_counter()
        while not quit_pressed():
            t0 = time.perf_counter()
            if size() != cur:
                cur = size()
                out.write("\x1b[0m\x1b[2J")
                rows = build(*cur, tilt, progress)
            frame = render(rows, tex, pal, time.perf_counter() - start,
                           not args.no_color)
            out.write("\x1b[?2026h\x1b[H" + "\x1b[K\n".join(frame)
                      + "\x1b[K\x1b[?2026l")
            out.flush()
            time.sleep(max(0, 1 / args.fps - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        out.flush()


if __name__ == "__main__":
    main()
