"""Video cartoon: ¿Cómo se formó el Cerro San Cristóbal? (Santiago de Chile)

Genera los cuadros con Pillow, la música con numpy y une todo con ffmpeg.
Uso:  python3 render.py            -> cerro_san_cristobal.mp4
      python3 render.py preview    -> PNG de muestra de cada escena
"""
import math
import random
import subprocess
import sys
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W, H = 1280, 720
SS = 2  # supersampling para bordes suaves
FPS = 24
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OUT = (40, 30, 45)  # color de contorno cartoon

_fonts = {}


def font(size):
    key = max(2, int(size * SS))
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_B, key)
    return _fonts[key]


# ---------------------------------------------------------------- utilidades
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out_back(x):
    x = clamp(x)
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def P(pts):
    return [(x * SS, y * SS) for x, y in pts]


def poly(d, pts, fill, outline=OUT, w=4):
    d.polygon(P(pts), fill=fill, outline=outline if w else None, width=int(w * SS) if w else 0)


def ell(d, cx, cy, rx, ry, fill, outline=OUT, w=4):
    d.ellipse([(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, (cy + ry) * SS],
              fill=fill, outline=outline if w else None, width=int(w * SS) if w else 0)


def line(d, pts, fill=OUT, w=4):
    d.line(P(pts), fill=fill, width=int(w * SS), joint="curve")


def rrect(d, x0, y0, x1, y1, r, fill, outline=OUT, w=4):
    d.rounded_rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], radius=r * SS, fill=fill,
                        outline=outline if w else None, width=int(w * SS) if w else 0)


def text(d, x, y, s, size, fill=(255, 255, 255), stroke=OUT, sw=5, anchor="mm"):
    d.text((x * SS, y * SS), s, font=font(size), fill=fill, anchor=anchor,
           stroke_width=int(sw * SS), stroke_fill=stroke)


def face(d, cx, cy, s, t, mood="happy", look=(0, 0)):
    """Cara cartoon: dos ojos con brillo y boca."""
    blink = (t % 3.7) < 0.12
    for sx in (-1, 1):
        ex = cx + sx * s * 0.55
        if blink:
            line(d, [(ex - s * 0.3, cy), (ex + s * 0.3, cy)], w=max(2, s * 0.12))
        else:
            ell(d, ex, cy, s * 0.36, s * 0.44, (255, 255, 255), w=max(2, s * 0.09))
            px, py = ex + look[0] * s * 0.12, cy + look[1] * s * 0.12
            ell(d, px, py, s * 0.19, s * 0.23, OUT, w=0)
            ell(d, px + s * 0.07, py - s * 0.09, s * 0.07, s * 0.07, (255, 255, 255), w=0)
    my = cy + s * 0.75
    if mood == "happy":
        d.arc([(cx - s * 0.45) * SS, (my - s * 0.4) * SS, (cx + s * 0.45) * SS, (my + s * 0.25) * SS],
              20, 160, fill=OUT, width=int(max(2, s * 0.12) * SS))
    elif mood == "wow":
        ell(d, cx, my, s * 0.2, s * 0.26, (120, 30, 40), w=max(2, s * 0.09))
    elif mood == "push":
        line(d, [(cx - s * 0.35, my), (cx + s * 0.35, my - s * 0.05)], w=max(2, s * 0.12))
        for sx in (-1, 1):  # cejas decididas
            ex = cx + sx * s * 0.55
            line(d, [(ex - s * 0.3, cy - s * 0.65 + (0 if sx < 0 else -s * 0.15)),
                     (ex + s * 0.3, cy - s * 0.65 + (-s * 0.15 if sx < 0 else 0))], w=max(2, s * 0.1))
    if mood in ("happy", "wow"):  # mejillas
        for sx in (-1, 1):
            ell(d, cx + sx * s * 1.0, cy + s * 0.55, s * 0.18, s * 0.11, (255, 140, 150), w=0)


def vgrad(c_top, c_bot):
    a = np.linspace(0, 1, H * SS)[:, None, None]
    arr = (np.array(c_top)[None, None, :] * (1 - a) + np.array(c_bot)[None, None, :] * a)
    arr = np.repeat(arr, W * SS, axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


_bg_cache = {}


def bg(c_top, c_bot):
    k = (c_top, c_bot)
    if k not in _bg_cache:
        _bg_cache[k] = vgrad(c_top, c_bot)
    return _bg_cache[k].copy()


def cloud(d, x, y, s, col=(255, 255, 255)):
    for dx, dy, r in ((-0.9, 0.2, 0.55), (0, 0, 0.8), (0.9, 0.2, 0.6), (0.4, 0.35, 0.5), (-0.4, 0.35, 0.5)):
        ell(d, x + dx * s, y + dy * s, r * s, r * s * 0.85, col, w=3)
    for dx, dy, r in ((-0.9, 0.2, 0.55), (0, 0, 0.8), (0.9, 0.2, 0.6), (0.4, 0.35, 0.5), (-0.4, 0.35, 0.5)):
        ell(d, x + dx * s, y + dy * s, r * s - 3, r * s * 0.85 - 3, col, w=0)


def caption(d, s, alpha_t=1.0):
    """Subtítulo/narración en caja redondeada inferior."""
    if not s or alpha_t <= 0:
        return
    words = s.split()
    lines, cur = [], ""
    f = font(30)
    for wd in words:
        test = (cur + " " + wd).strip()
        if d.textlength(test, font=f) / SS > 1060:
            lines.append(cur)
            cur = wd
        else:
            cur = test
    lines.append(cur)
    lh = 40
    bh = lh * len(lines) + 28
    y1 = H - 22 + (1 - ease(alpha_t)) * 60
    y0 = y1 - bh
    rrect(d, 70, y0, W - 70, y1, 22, (255, 250, 235), w=5)
    for i, ln in enumerate(lines):
        text(d, W / 2, y0 + 14 + lh * (i + 0.5), ln, 30, fill=OUT, sw=0)


def scene_caption(d, caps, t):
    for a, b, s in caps:
        if a <= t < b:
            caption(d, s, min((t - a) / 0.35, (b - t) / 0.25, 1.0))


def badge(d, s, t, x=W / 2, y=60):
    k = ease_out_back(t / 0.6)
    if k <= 0:
        return
    sz = 34 * k
    tw = d.textlength(s, font=font(34)) / SS
    rrect(d, x - tw / 2 - 26, y - 30 * k, x + tw / 2 + 26, y + 30 * k, 26 * k, (255, 205, 60), w=5)
    text(d, x, y, s, sz, fill=OUT, sw=0)


def arrow(d, x0, y0, x1, y1, col, w=14):
    ang = math.atan2(y1 - y0, x1 - x0)
    hx, hy = x1 - math.cos(ang) * w * 1.8, y1 - math.sin(ang) * w * 1.8
    nx, ny = -math.sin(ang), math.cos(ang)
    pts = [(x0 + nx * w / 2, y0 + ny * w / 2), (hx + nx * w / 2, hy + ny * w / 2), (hx + nx * w * 1.3, hy + ny * w * 1.3),
           (x1, y1), (hx - nx * w * 1.3, hy - ny * w * 1.3), (hx - nx * w / 2, hy - ny * w / 2), (x0 - nx * w / 2, y0 - ny * w / 2)]
    poly(d, pts, col, w=4)


# -------------------------------------------------------------- personajes
def mascot(d, x, y, s, t, mood="happy", wave_arm=True, look=(0, 0)):
    """'Piedrín', una piedrita volcánica que narra la historia."""
    bob = math.sin(t * 5) * 4 * s
    y = y + bob
    pts = []
    for i in range(14):
        a = i / 14 * 2 * math.pi
        r = 1 + 0.08 * math.sin(i * 2.3)
        pts.append((x + math.cos(a) * 62 * s * r, y + math.sin(a) * 52 * s * r))
    if wave_arm:
        ang = math.sin(t * 8) * 0.5 - 0.6
        hx, hy = x + 60 * s + math.cos(ang) * 50 * s, y - 10 * s + math.sin(ang) * 50 * s
        line(d, [(x + 50 * s, y), (hx, hy)], w=8 * s)
        ell(d, hx, hy, 11 * s, 11 * s, (150, 140, 160), w=4 * s)
    line(d, [(x - 50 * s, y + 5 * s), (x - 85 * s, y + 30 * s)], w=8 * s)
    ell(d, x - 85 * s, y + 30 * s, 11 * s, 11 * s, (150, 140, 160), w=4 * s)
    poly(d, pts, (150, 140, 160), w=5 * s)
    for (dx, dy, r) in ((-30, 22, 7), (28, -28, 5), (35, 25, 6)):  # manchitas
        ell(d, x + dx * s, y + dy * s, r * s, r * s, (120, 110, 130), w=0)
    face(d, x, y - 12 * s, 24 * s, t, mood, look)
    # casco de explorador
    poly(d, [(x - 52 * s, y - 40 * s), (x + 52 * s, y - 40 * s), (x + 40 * s, y - 52 * s), (x - 40 * s, y - 52 * s)],
         (230, 190, 90), w=4 * s)
    d.pieslice([(x - 38 * s) * SS, (y - 90 * s) * SS, (x + 38 * s) * SS, (y - 22 * s) * SS], 180, 360,
               fill=(240, 205, 105), outline=OUT, width=int(4 * s * SS))


def speech(d, x, y, s, size=26):
    tw = d.textlength(s, font=font(size)) / SS
    rrect(d, x - tw / 2 - 20, y - 30, x + tw / 2 + 20, y + 30, 20, (255, 255, 255), w=4)
    poly(d, [(x - 15, y + 28), (x + 10, y + 28), (x - 25, y + 55)], (255, 255, 255), w=0)
    line(d, [(x - 15, y + 30), (x - 25, y + 55), (x + 10, y + 30)], w=4)
    text(d, x, y, s, size, fill=OUT, sw=0)


def hill_shape(cx, base, wdt, hgt, steps=40, wob=0.0, seed=1):
    rnd = random.Random(seed)
    jit = [rnd.uniform(-1, 1) for _ in range(steps + 1)]
    pts = []
    for i in range(steps + 1):
        u = i / steps
        xx = cx - wdt / 2 + u * wdt
        prof = math.sin(u * math.pi) ** 1.3
        # dos cumbres suaves como el San Cristóbal
        prof *= 1 + 0.08 * math.sin(u * math.pi * 3)
        pts.append((xx, base - hgt * prof + jit[i] * wob))
    return pts


# ------------------------------------------------------------------ escenas
def s_title(img, d, t, dur):
    # cielo
    for i, (cx, cy, s) in enumerate(((200, 120, 50), (1050, 90, 40), (700, 170, 30))):
        cloud(d, (cx + t * 15 * (i + 1)) % 1500 - 100, cy, s)
    # Andes al fondo
    poly(d, [(0, 470), (120, 330), (230, 400), (380, 250), (520, 380), (650, 280), (800, 390), (950, 240),
             (1100, 360), (1280, 280), (1280, 520), (0, 520)], (140, 150, 200), w=4)
    for px, py in ((380, 250), (950, 240), (650, 280)):
        poly(d, [(px, py), (px - 38, py + 35), (px - 12, py + 28), (px, py + 40), (px + 15, py + 26), (px + 40, py + 38)],
             (255, 255, 255), w=0)
    # suelo y cerro
    poly(d, [(0, 520), (1280, 520), (1280, 720), (0, 720)], (150, 200, 90), w=0)
    k = ease_out_back((t - 0.3) / 1.2)
    hp = hill_shape(640, 560, 760, 300 * k, seed=3)
    poly(d, hp + [(1020, 720), (260, 720)], (110, 165, 80), w=5)
    for i, (tx, ty) in enumerate(((420, 470), (500, 420), (760, 430), (840, 480), (600, 455))):
        ell(d, tx, ty + (1 - k) * 300, 26, 22, (70, 135, 60), w=3)
    if k > 0.5:
        face(d, 640, 440 + (1 - k) * 300, 30, t, "happy", look=(math.sin(t), 0))
    # título
    k2 = ease_out_back((t - 1.0) / 0.8)
    if k2 > 0:
        rot_y = 120 + math.sin(t * 2) * 4
        text(d, 640, rot_y, "¿Cómo se formó el", 50 * k2, fill=(255, 220, 70), sw=7)
        text(d, 640, rot_y + 70, "CERRO SAN CRISTÓBAL?", 70 * k2, fill=(255, 255, 255), sw=8)
    k3 = ease((t - 2.0) / 0.6)
    if k3 > 0:
        text(d, 640, 290, "Santiago de Chile", 32, fill=mix((150, 200, 90), (255, 255, 255), k3), sw=5 * k3)
    mascot(d, 1110 + (1 - ease((t - 2.5) / 0.8)) * 400, 600, 0.9, t, "happy")
    if t > 3.6:
        speech(d, 1010, 480, "¡Hola! Soy Piedrín")


def s_plates(img, d, t, dur):
    # corte del planeta: océano a la izquierda, continente a la derecha
    poly(d, [(0, 250), (560, 250), (560, 300), (0, 300)], (70, 150, 220), w=0)  # mar
    for i in range(6):
        xx = (i * 110 + t * 30) % 560
        d.arc([(xx - 25) * SS, 238 * SS, (xx + 25) * SS, 262 * SS], 200, 340, fill=(220, 240, 255), width=3 * SS)
    # manto
    poly(d, [(0, 420), (1280, 420), (1280, 720), (0, 720)], (240, 120, 60), w=0)
    for i in range(10):  # burbujas de manto
        ph = (t * 0.25 + i * 0.13) % 1
        ell(d, 60 + i * 130, 700 - ph * 220, 14 + 6 * math.sin(i), 14, (255, 160, 80), w=0)
    # placa sudamericana
    sa = [(520, 250), (620, 200), (800, 150), (1000, 175), (1280, 160), (1280, 470), (900, 470), (650, 330)]
    poly(d, sa, (210, 170, 110), w=5)
    poly(d, [(620, 200), (800, 150), (1000, 175), (1280, 160), (1280, 190), (1000, 205), (800, 180), (630, 225)],
         (120, 180, 80), w=0)
    # placa de Nazca (se mueve hacia la derecha y se hunde)
    slab = [(0, 300), (520, 300), (680, 360), (900, 520), (860, 560), (640, 410), (500, 360), (0, 360)]
    poly(d, slab, (90, 100, 140), w=5)
    # rayas de movimiento sobre la placa
    off = (t * 60) % 80
    for i in range(-1, 8):
        xx = i * 80 + off
        if xx < 480:
            line(d, [(xx, 315), (xx + 30, 315)], (170, 180, 220), w=6)
            line(d, [(xx + 20, 342), (xx + 50, 342)], (170, 180, 220), w=6)
    face(d, 250, 330, 15, t, "push", look=(1, 0))
    face(d, 1050, 300, 22, t, "wow" if t > 6 else "happy", look=(-1, 0.3))
    # flechas de empuje
    a = ease((t - 1) / 0.6)
    if a > 0:
        wig = math.sin(t * 6) * 6
        arrow(d, 120 + wig, 390, 120 + 180 * a + wig, 390, (255, 220, 60), 18)
        arrow(d, 650, 380, 650 + 140 * a, 380 + 120 * a, (255, 220, 60), 16)
    # magma que sube desde la placa hundida
    if t > 7:
        for i in range(5):
            ph = ((t - 7) * 0.4 + i * 0.2) % 1
            x0, y0 = 820 - i * 10, 480
            yy = lerp(y0, 190, ph)
            r = 16 * (1 - ph * 0.5)
            ell(d, x0 + math.sin(ph * 9 + i) * 15, yy, r, r * 1.2, (255, 110, 30), outline=(150, 40, 20), w=3)
    # etiquetas
    text(d, 220, 270 - 40, "Océano Pacífico", 26, fill=(255, 255, 255), sw=4)
    text(d, 260, 400 - 20, "", 1)
    rrect(d, 120, 440, 400, 485, 14, (90, 100, 140), w=4)
    text(d, 260, 463, "Placa de Nazca", 26, sw=0)
    rrect(d, 900, 230, 1230, 275, 14, (210, 170, 110), w=4)
    text(d, 1065, 253, "Placa Sudamericana", 26, fill=OUT, sw=0)
    text(d, 1100, 505, "Manto caliente", 26, fill=(255, 235, 200), sw=4)
    badge(d, "Hace ~30 millones de años", t)
    scene_caption(d, [
        (0.3, 7.0, "Hace unos 30 millones de años no existía el cerro... ¡ni Santiago! El paisaje era muy distinto."),
        (7.0, 15.0, "La placa de Nazca, bajo el océano, empujaba y se hundía debajo de Sudamérica. Allí abajo, la roca se derretía en magma."),
    ], t)


def volcano(d, cx, base, wdt, hgt, col, t, erupt=True, seed=0):
    top_w = wdt * 0.14
    pts = [(cx - wdt / 2, base), (cx - top_w, base - hgt), (cx + top_w, base - hgt), (cx + wdt / 2, base)]
    poly(d, pts, col, w=5)
    if erupt:
        # lava bajando
        lv = [(cx - top_w, base - hgt), (cx - top_w * 1.6, base - hgt * 0.6), (cx - top_w * 0.6, base - hgt * 0.45),
              (cx, base - hgt * 0.7), (cx + top_w * 0.7, base - hgt * 0.35), (cx + top_w * 1.3, base - hgt * 0.65),
              (cx + top_w, base - hgt)]
        poly(d, lv, (255, 110, 30), outline=(170, 50, 20), w=3)
        rnd = random.Random(seed)
        for i in range(9):  # bombas de lava
            ph = (t * 0.9 + rnd.random()) % 1
            vx = rnd.uniform(-160, 160)
            vy = rnd.uniform(380, 520)
            xx = cx + vx * ph
            yy = base - hgt - vy * ph + 520 * ph * ph
            r = rnd.uniform(6, 12)
            ell(d, xx, yy, r, r, (255, 150 + int(60 * (1 - ph)), 40), outline=(160, 50, 20), w=2)
        for i in range(5):  # columna de ceniza
            ph = (t * 0.35 + i / 5) % 1
            s = lerp(20, 70, ph)
            g = int(lerp(110, 190, ph))
            ell(d, cx + math.sin(i * 2 + t) * 25 * ph, base - hgt - 30 - ph * 260, s, s * 0.8, (g, g, g + 8), w=3)
        face(d, cx, base - hgt * 0.45, hgt * 0.07, t, "wow")


def s_volcanoes(img, d, t, dur):
    shake = math.sin(t * 40) * 3 if (t % 4) < 1.2 else 0
    sun_y = 120
    ell(d, 1150, sun_y, 50, 50, (255, 170, 80), w=0)
    # capas acumuladas (crecen con el tiempo)
    layers = [(170, 120, 110), (110, 100, 105), (200, 150, 120), (140, 90, 90), (190, 175, 160), (120, 120, 130)]
    grow = ease(t / (dur - 1))
    n = 1 + int(grow * (len(layers) - 1) + 0.999)
    base_y = 620
    lh = 24
    top = base_y - n * lh * grow
    for i in range(n):
        y1 = base_y - i * lh * grow
        y0 = y1 - lh * grow
        pts = [(0, y1 + shake)]
        for xx in range(0, 1281, 80):
            pts.append((xx, y0 + math.sin(xx * 0.01 + i) * 5 + shake))
        pts.append((1280, y1 + shake))
        poly(d, pts, layers[i % len(layers)], w=3)
    poly(d, [(0, base_y + shake), (1280, base_y + shake), (1280, 720), (0, 720)], (90, 70, 70), w=3)
    by = top + 4
    volcano(d, 260, by + shake, 360, 230, (120, 95, 90), t, seed=1)
    volcano(d, 680, by + shake, 460, 300, (100, 85, 85), t + 0.4, seed=2)
    volcano(d, 1080, by + shake, 330, 200, (130, 100, 95), t + 0.8, seed=3)
    if t > 7.5:
        k = ease_out_back((t - 7.5) / 0.6)
        rrect(d, 900, 300 * k + 100 * (1 - k), 1240, 370, 16, (255, 245, 220), w=4) if k > 0.3 else None
        if k > 0.3:
            text(d, 1070, 335, "Formación Abanico", 26, fill=OUT, sw=0)
            arrow(d, 1070, 375, 1000, base_y - 30, (255, 220, 60), 12)
    badge(d, "¡Época de volcanes!", t)
    scene_caption(d, [
        (0.3, 7.5, "Ese magma subió y formó muchos volcanes que hacían erupción una y otra vez."),
        (7.5, 15.0, "Lava y ceniza se apilaron capa tras capa: son las rocas de la Formación Abanico, ¡de las que está hecho el cerro!"),
    ], t)


def s_uplift(img, d, t, dur):
    amp = ease((t - 1) / 8) * 130
    cx = 640
    layers = [(170, 120, 110), (110, 100, 105), (200, 150, 120), (140, 90, 90), (190, 175, 160), (120, 120, 130)]
    lh = 34
    sq = ease((t - 1) / 8) * 120  # compresión lateral
    x0, x1 = 120 + sq, 1160 - sq

    def ytop(xx, i):
        u = (xx - x0) / (x1 - x0)
        bump = math.exp(-((u - 0.5) ** 2) / 0.05) * amp + math.sin(u * math.pi * 3) * amp * 0.15
        return 600 - (i + 1) * lh - bump

    for i in range(len(layers) - 1, -1, -1):
        pts = [(x0, 600)]
        for k in range(41):
            xx = lerp(x0, x1, k / 40)
            pts.append((xx, ytop(xx, i)))
        pts.append((x1, 600))
        poly(d, pts, layers[i], w=4)
    poly(d, [(x0, 600), (x1, 600), (x1, 640), (x0, 640)], (90, 70, 70), w=4)
    # cara en la roca
    face(d, cx, ytop(cx, 5) + 60, 24, t, "wow" if amp > 60 else "happy")
    # flechas empuje
    wig = math.sin(t * 7) * 8
    arrow(d, x0 - 140 + wig, 520, x0 - 15 + wig, 520, (255, 220, 60), 22)
    arrow(d, x1 + 140 - wig, 520, x1 + 15 - wig, 520, (255, 220, 60), 22)
    text(d, x0 - 80, 470, "¡Empuje!", 26, fill=(255, 220, 60), sw=5)
    text(d, x1 + 80, 470, "¡Empuje!", 26, fill=(255, 220, 60), sw=5)
    # flecha hacia arriba
    if t > 3:
        bob = math.sin(t * 4) * 8
        arrow(d, cx, 200 - amp * 0.3 + bob, cx, 110 - amp * 0.3 + bob, (120, 220, 120), 20)
    badge(d, "Hace ~20 a 5 millones de años", t)
    scene_caption(d, [
        (0.3, 6.5, "Las placas siguieron chocando y apretaron esas capas de roca como un acordeón."),
        (6.5, 13.0, "Las rocas se doblaron y subieron: así creció la Cordillera de los Andes... y entre sus rocas, ¡nuestro cerro!"),
    ], t)


def s_erosion(img, d, t, dur):
    # Andes al fondo
    poly(d, [(0, 360), (100, 230), (220, 300), (360, 170), (500, 290), (640, 200), (780, 300), (920, 160),
             (1060, 280), (1180, 190), (1280, 250), (1280, 520), (0, 520)], (110, 115, 160), w=4)
    for px, py in ((360, 170), (920, 160), (1180, 190), (640, 200)):
        poly(d, [(px, py), (px - 34, py + 32), (px - 10, py + 25), (px, py + 36), (px + 14, py + 24), (px + 36, py + 34)],
             (255, 255, 255), w=0)
    # el cerro (roca dura) — erosión lo va suavizando
    er = ease(t / 8)
    hgt = lerp(330, 250, er)
    hp = hill_shape(640, 640, lerp(620, 560, er), hgt, wob=lerp(25, 4, er), seed=5)
    poly(d, hp + [(960, 720), (320, 720)], (150, 120, 110), w=5)
    for i in range(4):  # vetas de roca volcánica
        yy = 640 - hgt * (0.2 + i * 0.18)
        line(d, [(640 - 200 + i * 40, yy + 10), (640 + 200 - i * 40, yy)], (120, 95, 90), w=4)
    face(d, 640, 640 - hgt * 0.62, 24, t, "push" if t < 8 else "happy")
    # relleno del valle (gravas y arenas) que sube
    fill = ease((t - 4) / 9)
    fy = 720 - fill * 200
    rnd = random.Random(7)
    pts = [(0, 720), (0, fy)]
    for xx in range(0, 1281, 64):
        pts.append((xx, fy + math.sin(xx * 0.02 + t) * 4))
    pts += [(1280, fy), (1280, 720)]
    poly(d, pts, (205, 175, 120), w=4)
    for i in range(70):
        px, py = rnd.uniform(0, 1280), rnd.uniform(0, 1)
        yy = lerp(fy + 10, 720, py)
        if yy < 715:
            ell(d, px, yy, rnd.uniform(3, 8), rnd.uniform(3, 6), (160, 130, 90), w=0)
    # río Mapocho
    ry = fy - 2
    if fill > 0.05:
        rpts = []
        for k in range(30):
            xx = k / 29 * 1280
            rpts.append((xx, ry + 10 + math.sin(k * 0.6 - t * 3) * 3))
        poly(d, rpts + [(1280, ry + 30), (0, ry + 30)], (80, 160, 230), outline=(40, 90, 160), w=3)
        text(d, 1100, ry + 60, "Río Mapocho", 24, fill=(255, 255, 255), sw=4)
    # lluvia
    if t < 10:
        rnd2 = random.Random(3)
        for i in range(90):
            x = rnd2.uniform(0, 1300)
            ph = (t * 1.5 + rnd2.random()) % 1
            y = ph * 760 - 40
            line(d, [(x - y * 0.1, y), (x - y * 0.1 - 6, y + 22)], (150, 190, 255), w=3)
        for i, cx in enumerate((200, 560, 950)):
            cloud(d, cx + math.sin(t + i) * 20, 90, 70, (150, 155, 175))
    else:
        k = ease_out_back((t - 10) / 0.6)
        if k > 0:
            speech(d, 640, 640 - hgt - 70, "¡Resistí!", int(30 * max(k, 0.3)))
    badge(d, "Millones de años de erosión", t, y=60 if t >= 10 else 200)
    scene_caption(d, [
        (0.3, 5.5, "Durante millones de años, la lluvia, los ríos y los glaciares fueron gastando las montañas."),
        (5.5, 11.0, "Los ríos Mapocho y Maipo rellenaron el valle con piedras, arena y barro..."),
        (11.0, 16.0, "...pero la roca volcánica dura resistió: ¡el cerro quedó como una isla en medio del valle!"),
    ], t)


def s_today(img, d, t, dur):
    # sol y nubes
    ell(d, 1120, 110, 55, 55, (255, 225, 90), outline=(240, 170, 60), w=4)
    for i, (cx, cy, s) in enumerate(((150, 110, 45), (520, 70, 35))):
        cloud(d, (cx + t * 12 * (i + 1)) % 1500 - 100, cy, s)
    # Andes nevados
    poly(d, [(0, 380), (130, 220), (260, 300), (420, 160), (560, 290), (700, 190), (860, 300), (1000, 150),
             (1150, 270), (1280, 200), (1280, 480), (0, 480)], (140, 150, 200), w=4)
    for px, py in ((130, 220), (420, 160), (700, 190), (1000, 150), (1280, 200)):
        poly(d, [(px, py), (px - 45, py + 42), (px - 15, py + 32), (px, py + 46), (px + 18, py + 30), (px + 46, py + 44)],
             (255, 255, 255), w=0)
    # el cerro
    hp = hill_shape(560, 600, 640, 270, seed=9)
    poly(d, hp + [(880, 720), (240, 720)], (100, 160, 75), w=5)
    rnd = random.Random(4)
    for i in range(18):
        u = rnd.uniform(0.15, 0.85)
        xx = 240 + u * 640
        yy = 600 - 270 * math.sin(u * math.pi) ** 1.3 * rnd.uniform(0.2, 0.85) + 10
        ell(d, xx, yy, 20, 17, (60, 125, 55), w=3)
    # funicular: vía y carrito
    track = [(380, 600), (470, 470), (545, 352)]
    line(d, track, (90, 70, 60), w=6)
    ph = (t * 0.12) % 1
    seg = 0 if ph < 0.5 else 1
    u = (ph % 0.5) * 2
    fx = lerp(track[seg][0], track[seg + 1][0], u)
    fy = lerp(track[seg][1], track[seg + 1][1], u)
    rrect(d, fx - 22, fy - 30, fx + 22, fy, 6, (220, 60, 60), w=4)
    rrect(d, fx - 15, fy - 24, fx + 15, fy - 12, 3, (200, 230, 255), w=2)
    # Virgen en la cumbre (silueta blanca estilizada)
    vx, vy = 560, 330
    k = ease_out_back((t - 1.0) / 0.8)
    if k > 0:
        rrect(d, vx - 18, vy - 10, vx + 18, vy + 6, 3, (230, 230, 230), w=3)  # pedestal
        poly(d, [(vx, vy - 85 * k), (vx - 16, vy - 10), (vx + 16, vy - 10)], (255, 255, 255), w=3)
        line(d, [(vx - 4, vy - 55 * k), (vx - 26, vy - 75 * k)], (255, 255, 255), w=6)
        line(d, [(vx + 4, vy - 55 * k), (vx + 26, vy - 75 * k)], (255, 255, 255), w=6)
        ell(d, vx, vy - 90 * k, 9 * k, 9 * k, (255, 255, 255), w=3)
        for i in range(8):
            a = i / 8 * math.pi * 2 + t
            line(d, [(vx + math.cos(a) * 18, vy - 90 * k + math.sin(a) * 18),
                     (vx + math.cos(a) * 26, vy - 90 * k + math.sin(a) * 26)], (255, 230, 120), w=3)
    face(d, 600, 470, 26, t, "happy", look=(0.5, 0))
    # ciudad que va apareciendo
    rnd = random.Random(11)
    bx = -10
    i = 0
    while bx < 1300:
        bw = rnd.randint(40, 80)
        bh = rnd.randint(60, 170)
        if 260 < bx < 820:
            bh = rnd.randint(30, 70)
        if 950 < bx < 1010:
            bw, bh = 55, 300  # torre alta
        delay = 2 + i * 0.12
        kk = ease_out_back((t - delay) / 0.5)
        if kk > 0:
            h2 = bh * kk
            col = [(240, 200, 120), (200, 150, 200), (140, 190, 230), (240, 150, 120), (180, 210, 150)][i % 5]
            rrect(d, bx, 720 - h2, bx + bw, 730, 4, col, w=4)
            for wy in range(int(720 - h2 + 14), 700, 26):
                for wx in range(bx + 10, bx + bw - 12, 18):
                    rrect(d, wx, wy, wx + 9, wy + 12, 2, (255, 250, 200), w=0)
        bx += bw + rnd.randint(4, 16)
        i += 1
    if t > 4:
        k2 = ease_out_back((t - 4) / 0.6)
        rrect(d, 880, 380 - 40 * k2 + 40, 1240, 440, 16, (255, 245, 220), w=4) if k2 > 0.3 else None
        if k2 > 0.3:
            text(d, 1060, 410, "≈ 880 m sobre el mar", 28, fill=OUT, sw=0)
    mascot(d, 160, 330, 0.75, t, "happy")
    badge(d, "¡HOY!", t)
    scene_caption(d, [
        (0.3, 8.0, "Hoy es el Cerro San Cristóbal, en Santiago de Chile: se eleva a unos 880 metros sobre el nivel del mar."),
        (8.0, 16.0, "Con la Virgen en su cumbre, el funicular y el Parque Metropolitano, ¡es un pedacito de la historia de la Tierra!"),
    ], t)


def s_end(img, d, t, dur):
    steps = [("1", "Placas que chocan", (90, 100, 140)), ("2", "Volcanes y capas", (230, 110, 60)),
             ("3", "Rocas que suben", (150, 120, 110)), ("4", "Erosión del valle", (80, 160, 230))]
    text(d, 640, 90, "En resumen", 56, fill=(255, 220, 70), sw=7)
    for i, (n, s, c) in enumerate(steps):
        k = ease_out_back((t - 0.4 - i * 0.35) / 0.5)
        if k <= 0:
            continue
        x = 190 + i * 300
        ell(d, x, 260, 70 * k, 70 * k, c, w=5)
        text(d, x, 260, n, 60 * k, sw=5)
        text(d, x, 370, s, 24 * k, sw=4)
    k = ease_out_back((t - 2.2) / 0.6)
    if k > 0.1:
        text(d, 640, 500, "¡FIN!", 90 * k, fill=(255, 255, 255), sw=9)
    mascot(d, 1120, 600, 0.8, t, "happy")
    if t > 2.8:
        speech(d, 1000, 500, "¡Chao, amigos!")


SCENES = [  # (función, duración, colores de cielo)
    (s_title, 7.0, ((120, 200, 250), (210, 240, 255))),
    (s_plates, 15.0, ((140, 210, 255), (200, 235, 255))),
    (s_volcanoes, 15.0, ((255, 140, 90), (120, 60, 80))),
    (s_uplift, 13.0, ((150, 190, 240), (230, 220, 255))),
    (s_erosion, 16.0, ((110, 120, 150), (180, 190, 210))),
    (s_today, 16.0, ((110, 190, 250), (255, 225, 190))),
    (s_end, 6.0, ((60, 50, 120), (150, 90, 160))),
]
TOTAL = sum(s[1] for s in SCENES)


def render_frame(fi):
    tg = fi / FPS
    acc = 0
    for fn, dur, (c0, c1) in SCENES:
        if tg < acc + dur or fn is SCENES[-1][0]:
            t = tg - acc
            img = bg(c0, c1)
            d = ImageDraw.Draw(img)
            fn(img, d, t, dur)
            out = img.resize((W, H), Image.LANCZOS)
            # transiciones: fundido desde/hacia negro
            fade = min(t / 0.4, (dur - t) / 0.3, 1.0)
            if fn is SCENES[0][0]:
                fade = min(t / 0.8, (dur - t) / 0.3, 1.0)
            if fade < 1:
                out = Image.blend(Image.new("RGB", (W, H)), out, clamp(fade))
            return out.tobytes()
        acc += dur


# -------------------------------------------------------------------- audio
SR = 44100


def pluck(freq, dur, amp=0.3, seed=0):
    n = int(SR * dur)
    p = max(2, int(SR / freq))
    rng = np.random.default_rng(seed)
    buf = rng.uniform(-1, 1, p)
    out = np.zeros(n)
    for i in range(n):  # Karplus-Strong
        out[i] = buf[i % p]
        buf[i % p] = 0.996 * 0.5 * (buf[i % p] + buf[(i + 1) % p])
    return out * amp


def note(m):
    return 440 * 2 ** ((m - 69) / 12)


def music():
    total = int(SR * (TOTAL + 1))
    mixb = np.zeros(total)
    bpm = 104
    beat = 60 / bpm
    chords = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]]  # C G Am F
    melody = [72, 74, 76, 79, 76, 74, 72, 67, 71, 74, 79, 74, 71, 67, 71, 74,
              72, 76, 81, 76, 72, 69, 72, 76, 77, 76, 74, 72, 69, 72, 74, 77]
    cache = {}

    def get(m, dur, a):
        k = (m, dur, a)
        if k not in cache:
            cache[k] = pluck(note(m), dur, a, seed=m)
        return cache[k]

    b = 0
    while b * beat < TOTAL:
        bar = int(b // 4) % 4
        pos = int(SR * b * beat)
        ch = chords[bar]
        if b % 1 == 0:
            for j, m in enumerate(ch):  # rasgueo
                s = get(m, 1.2, 0.12)
                st = pos + j * 400
                e = min(total, st + len(s))
                mixb[st:e] += s[:e - st]
            bass = get(ch[0] - 24, 0.9, 0.25)
            e = min(total, pos + len(bass))
            mixb[pos:e] += bass[:e - pos]
        for half in (0, 1):  # melodía en corcheas
            idx = int(b * 2 + half) % len(melody)
            if (b * 2 + half) % 3 == 2:
                continue
            m = melody[idx]
            s = get(m, 0.6, 0.14)
            st = pos + int(half * SR * beat / 2)
            e = min(total, st + len(s))
            if st < total:
                mixb[st:e] += s[:e - st]
        b += 1
    # efectos: retumbe volcánico y lluvia
    rng = np.random.default_rng(1)
    t0 = SCENES[0][1] + SCENES[1][1]
    n = int(SR * SCENES[2][1])
    noise = rng.normal(0, 1, n)
    rumble = np.convolve(noise, np.ones(400) / 400, mode="same")
    tt = np.arange(n) / SR
    env = np.clip(((tt % 4) < 1.2) * 1.0, 0, 1) * np.minimum(1, tt / 0.5)
    env = np.convolve(env, np.ones(2000) / 2000, mode="same")
    mixb[int(SR * t0):int(SR * t0) + n] += rumble * env * 2.5
    t1 = sum(s[1] for s in SCENES[:4])
    n = int(SR * 10)
    rain = rng.normal(0, 1, n)
    rain = rain - np.convolve(rain, np.ones(8) / 8, mode="same")
    env = np.minimum(1, np.arange(n) / SR / 1.0) * np.minimum(1, (10 - np.arange(n) / SR) / 1.5)
    mixb[int(SR * t1):int(SR * t1) + n] += rain * env * 0.05
    # fundido final
    fo = int(SR * 3)
    end = int(SR * TOTAL)
    mixb[end - fo:end] *= np.linspace(1, 0, fo)
    mixb[end:] = 0
    mixb /= np.max(np.abs(mixb)) * 1.1
    return (mixb[:end] * 32767).astype(np.int16)


def write_wav(path, data):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        prev = HERE / "preview"
        prev.mkdir(exist_ok=True)
        acc = 0
        for i, (fn, dur, _) in enumerate(SCENES):
            for frac in (0.35, 0.8):
                fi = int((acc + dur * frac) * FPS)
                Image.frombytes("RGB", (W, H), render_frame(fi)).save(prev / f"s{i}_{int(frac*100)}.png")
            acc += dur
        return
    wav = HERE / "music.wav"
    print("Generando música...", flush=True)
    write_wav(wav, music())
    out = HERE / "cerro_san_cristobal.mp4"
    nframes = int(TOTAL * FPS)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for i, fr in enumerate(pool.imap(render_frame, range(nframes), chunksize=8)):
            ff.stdin.write(fr)
            if i % 240 == 0:
                print(f"cuadro {i}/{nframes}", flush=True)
    ff.stdin.close()
    ff.wait()
    wav.unlink()
    print("Listo:", out)


if __name__ == "__main__":
    main()
