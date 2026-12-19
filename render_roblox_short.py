import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.io import wavfile
import imageio_ffmpeg

W, H = 1080, 1920
FPS = 30
DURATION = 20.5
TOTAL_FRAMES = int(FPS * DURATION)

OUT_DIR = "/home/user/roblox_short"
VOICE_MP3 = os.path.join(OUT_DIR, "voiceover.mp3")
BGM_WAV = os.path.join(OUT_DIR, "cinematic_bgm.wav")
FINAL_MP4 = os.path.join(OUT_DIR, "roblox-in-this-world.mp4")

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

CAPTIONS = [
    (0.00, 1.35, ["IN", "THIS", "WORLD,"], "#FFE047"),
    (1.35, 4.15, ["EVERYONE", "IS", "BORN", "WITH", "A", "GLOWING", "NUMBER"], "#38BDF8"),
    (4.15, 6.20, ["THAT'S", "HOW", "MANY", "LIES", "YOU", "HAVE", "LEFT"], "#FFE047"),
    (6.20, 8.35, ["BEFORE", "YOU", "VANISH", "FOREVER."], "#FF3B5C"),
    (8.35, 10.15, ["MOST", "PLAYERS", "START", "WITH", "100."], "#34D399"),
    (10.15, 11.95, ["MY", "BEST", "FRIEND", "HAD", "50."], "#38BDF8"),
    (11.95, 14.00, ["BUT", "IN", "THE", "MIRROR", "TODAY..."], "#FFE047"),
    (14.00, 15.85, ["MY", "COUNTER", "SAID", "ZERO."], "#FF2A4B"),
    (15.85, 17.55, ["AND", "THE", "SCARIEST", "PART?"], "#FFE047"),
    (17.55, 19.55, ["I", "JUST", "TOLD", "HIM...", "\"I'M", "FINE.\""], "#FF2A4B"),
]

def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))

def ease_out_cubic(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3

def lerp(a, b, t):
    return a + (b - a) * clamp(t)

def lerp_color(c1, c2, t):
    t = clamp(t)
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

def make_sky_gradient(top_rgb, bot_rgb):
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    top = np.array(top_rgb, dtype=np.float32)[None, None, :]
    bot = np.array(bot_rgb, dtype=np.float32)[None, None, :]
    arr = (top * (1.0 - y) + bot * y).astype(np.uint8)
    arr = np.broadcast_to(arr, (H, W, 3)).copy()
    return Image.fromarray(arr, mode="RGB")

def draw_3d_box(draw, x, y, w, h, depth, front_col, side_col=None, top_col=None, outline=(18, 18, 24)):
    if side_col is None:
        side_col = tuple(max(0, int(c * 0.72)) for c in front_col)
    if top_col is None:
        top_col = tuple(min(255, int(c * 1.18 + 14)) for c in front_col)
    dx = int(depth * 0.65)
    dy = int(depth * 0.42)
    draw.polygon([(x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y)], fill=top_col, outline=outline)
    draw.polygon([(x + w, y), (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h)], fill=side_col, outline=outline)
    draw.rectangle([x, y, x + w, y + h], fill=front_col, outline=outline, width=3)
    draw.line([(x + 3, y + 3), (x + w - 3, y + 3)], fill=top_col, width=2)

def draw_roblox_studs_floor(draw, horizon_y, t, accent=(56, 189, 248), dark_mode=False):
    base_top = (28, 34, 48) if dark_mode else (45, 56, 74)
    base_bot = (14, 17, 26) if dark_mode else (24, 30, 44)
    steps = 28
    for i in range(steps):
        f0, f1 = i / steps, (i + 1) / steps
        y0, y1 = int(lerp(horizon_y, H, f0)), int(lerp(horizon_y, H, f1))
        draw.rectangle([0, y0, W, y1], fill=lerp_color(base_top, base_bot, f0))
    cx = W // 2
    grid_col = (accent[0] // 3, accent[1] // 3, accent[2] // 3)
    for gx in range(-10, 11):
        draw.line([(cx + gx * 48, horizon_y), (cx + gx * 260, H)], fill=grid_col, width=2)
    scroll = (t * 0.55) % 1.0
    for i in range(1, 14):
        f = ((i - scroll) / 13.0) ** 1.8
        y = int(lerp(horizon_y, H, f))
        draw.line([(0, y), (W, y)], fill=grid_col, width=2)
        stud_r = max(2, int(2 + f * 9))
        stud_col = tuple(min(255, c + 16) for c in lerp_color(base_top, base_bot, f))
        for gx in range(-5, 6):
            sx = int(cx + gx * (54 + f * 185))
            if -20 <= sx <= W + 20:
                draw.ellipse([sx - stud_r, y - stud_r // 2, sx + stud_r, y + stud_r // 2], fill=stud_col)

def draw_city_skyline(draw, horizon_y, t, glow_col=(56, 189, 248)):
    buildings = [
        (30, 150, 320), (165, 130, 440), (280, 140, 290),
        (430, 120, 380), (620, 140, 460), (770, 150, 340), (910, 160, 410),
    ]
    for idx, (bx, bw, bh) in enumerate(buildings):
        top_y = horizon_y - bh
        draw_3d_box(draw, bx, top_y, bw, bh, 22, (20, 24, 38), (13, 16, 26), (30, 36, 54), outline=(10, 12, 20))
        for wy in range(top_y + 24, horizon_y - 30, 38):
            for wx in range(bx + 18, bx + bw - 24, 30):
                if (wx + wy + idx * 17) % 5 != 0:
                    wcol = glow_col if (wx * wy) % 7 == 0 else (255, 225, 130)
                    draw.rectangle([wx, wy, wx + 14, wy + 20], fill=wcol)

def draw_roblox_avatar(draw, cx, feet_y, scale=1.0, torso_col=(37, 99, 235), leg_col=(30, 41, 59), skin_col=(250, 214, 108), hair_col=(30, 26, 28), walk_phase=0.0, expression="neutral", alpha_dissolve=0.0):
    s = scale
    bob = int(math.sin(walk_phase * 2) * 6 * s)
    leg_swing = int(math.sin(walk_phase) * 14 * s)
    arm_swing = int(math.sin(walk_phase) * 16 * s)
    sh_w, sh_h = int(95 * s), int(24 * s)
    draw.ellipse([cx - sh_w, feet_y - sh_h // 2, cx + sh_w, feet_y + sh_h // 2], fill=(8, 10, 16))

    leg_w, leg_h = int(48 * s), int(112 * s)
    torso_w, torso_h = int(104 * s), int(118 * s)
    arm_w, arm_h = int(42 * s), int(108 * s)
    head_w, head_h = int(76 * s), int(74 * s)
    depth = int(28 * s)
    base_y = feet_y - bob

    if alpha_dissolve < 0.75:
        draw_3d_box(draw, cx - leg_w - int(3 * s), base_y - leg_h + leg_swing // 2, leg_w, leg_h, depth, leg_col)
        draw_3d_box(draw, cx + int(3 * s), base_y - leg_h - leg_swing // 2, leg_w, leg_h, depth, leg_col)

    torso_top = base_y - leg_h - torso_h + int(2 * s)
    if alpha_dissolve < 0.55:
        draw_3d_box(draw, cx - torso_w // 2 - arm_w - int(4 * s), torso_top + int(4 * s) - arm_swing // 2, arm_w, arm_h, int(depth * 0.85), skin_col)

    if alpha_dissolve < 0.85:
        draw_3d_box(draw, cx - torso_w // 2, torso_top, torso_w, torso_h, depth, torso_col)
        collar_col = tuple(min(255, c + 35) for c in torso_col)
        draw.rectangle([cx - int(18 * s), torso_top + int(6 * s), cx + int(18 * s), torso_top + torso_h - int(6 * s)], fill=collar_col)

    if alpha_dissolve < 0.45:
        draw_3d_box(draw, cx + torso_w // 2 + int(4 * s), torso_top + int(4 * s) + arm_swing // 2, arm_w, arm_h, int(depth * 0.85), skin_col)

    head_x, head_y = cx - head_w // 2, torso_top - head_h - int(4 * s)
    draw_3d_box(draw, head_x, head_y, head_w, head_h, int(depth * 0.9), skin_col)
    draw_3d_box(draw, head_x - int(3 * s), head_y - int(8 * s), head_w + int(6 * s), int(20 * s), int(depth * 0.95), hair_col)

    eye_y, eye_r = head_y + int(28 * s), max(3, int(6 * s))
    draw.ellipse([cx - int(16 * s) - eye_r, eye_y - eye_r, cx - int(16 * s) + eye_r, eye_y + eye_r], fill=(18, 18, 22))
    draw.ellipse([cx + int(16 * s) - eye_r, eye_y - eye_r, cx + int(16 * s) + eye_r, eye_y + eye_r], fill=(18, 18, 22))
    sh = max(1, int(2 * s))
    draw.ellipse([cx - int(17 * s), eye_y - int(3 * s), cx - int(17 * s) + sh * 2, eye_y - int(3 * s) + sh * 2], fill=(255, 255, 255))
    draw.ellipse([cx + int(15 * s), eye_y - int(3 * s), cx + int(15 * s) + sh * 2, eye_y - int(3 * s) + sh * 2], fill=(255, 255, 255))

    mouth_y = head_y + int(48 * s)
    if expression == "smile":
        draw.arc([cx - int(16 * s), mouth_y - int(10 * s), cx + int(16 * s), mouth_y + int(10 * s)], 15, 165, fill=(20, 20, 24), width=max(2, int(4 * s)))
    elif expression == "shock":
        r = max(4, int(9 * s))
        draw.ellipse([cx - r, mouth_y - r // 2, cx + r, mouth_y + r + 2], fill=(24, 18, 24))
    elif expression == "tense":
        draw.line([(cx - int(15 * s), mouth_y + int(4 * s)), (cx + int(15 * s), mouth_y + int(2 * s))], fill=(20, 20, 24), width=max(2, int(4 * s)))
    else:
        draw.arc([cx - int(12 * s), mouth_y - int(5 * s), cx + int(12 * s), mouth_y + int(6 * s)], 10, 170, fill=(20, 20, 24), width=max(2, int(3 * s)))
    return head_y

def draw_billboard_counter(img, cx, top_y, number_text, glow_rgb, sub_label="LIES LEFT", scale=1.0, pulse=0.0):
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    bw, bh = int(175 * scale), int(108 * scale)
    x0, y0 = int(cx - bw // 2), int(top_y - bh - int(28 * scale))
    x1, y1 = x0 + bw, y0 + bh
    glow_pad = int((14 + pulse * 12) * scale)
    od.rounded_rectangle([x0 - glow_pad, y0 - glow_pad, x1 + glow_pad, y1 + glow_pad], radius=int(28 * scale), fill=(glow_rgb[0], glow_rgb[1], glow_rgb[2], int(80 + pulse * 65)))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=int(14 * scale)))
    img.paste(overlay, (0, 0), overlay)

    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=int(22 * scale), fill=(14, 17, 26), outline=glow_rgb, width=max(3, int(5 * scale)))
    f_num = ImageFont.truetype(FONT_BOLD, max(20, int(52 * scale)))
    f_sub = ImageFont.truetype(FONT_MONO, max(10, int(15 * scale)))
    tw = draw.textbbox((0, 0), number_text, font=f_num)[2]
    draw.text((cx - tw // 2, y0 + int(12 * scale)), number_text, font=f_num, fill=glow_rgb)
    sw = draw.textbbox((0, 0), sub_label, font=f_sub)[2]
    draw.text((cx - sw // 2, y1 - int(26 * scale)), sub_label, font=f_sub, fill=(210, 218, 232))

def draw_speech_bubble(draw, cx, y, text, scale=1.0):
    f = ImageFont.truetype(FONT_BOLD, int(44 * scale))
    bbox = draw.textbbox((0, 0), text, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = int(34 * scale), int(22 * scale)
    x0, y0, x1, y1 = cx - tw // 2 - pad_x, y - th // 2 - pad_y, cx + tw // 2 + pad_x, y + th // 2 + pad_y
    draw.rounded_rectangle([x0, y0, x1, y1], radius=26, fill=(250, 250, 252), outline=(20, 20, 28), width=5)
    draw.polygon([(cx - 16, y1), (cx + 16, y1), (cx - 4, y1 + 26)], fill=(250, 250, 252))
    draw.text((cx - tw // 2, y - th // 2 - 4), text, font=f, fill=(18, 18, 24))

def draw_viral_caption(img, t):
    active = None
    for start, end, words, color in CAPTIONS:
        if start <= t < end:
            active = (start, end, words, color)
            break
    if not active:
        return
    start, end, words, highlight_hex = active
    progress = clamp((t - start) / max(0.01, end - start))
    active_word_idx = min(len(words) - 1, int(progress * len(words)))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_BOLD, 68)
    lines, cur = [], []
    for w in words:
        if cur and draw.textbbox((0, 0), " ".join(cur + [w]), font=font)[2] > W - 130:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)

    base_y, line_h, word_counter = 1480, 92, 0
    for li, line_words in enumerate(lines):
        total_w = draw.textbbox((0, 0), " ".join(line_words), font=font)[2]
        cursor_x = (W - total_w) // 2
        y = base_y + li * line_h
        for w in line_words:
            fill = highlight_hex if word_counter == active_word_idx else "#FFFFFF"
            draw.text((cursor_x, y), w, font=font, fill=fill, stroke_width=10, stroke_fill=(10, 10, 14))
            cursor_x += draw.textbbox((0, 0), w + " ", font=font)[2]
            word_counter += 1

def draw_particles(draw, t, count, color, y_range=(250, 1500), burst_center=None):
    for i in range(count):
        seed = i * 97.31
        if burst_center:
            ang = seed % 6.283
            spd = 140 + (i * 37) % 340
            dist = (t * spd) % 480
            px = int(burst_center[0] + math.cos(ang) * dist)
            py = int(burst_center[1] + math.sin(ang) * dist - dist * 0.25)
            sz = max(4, int(14 - dist / 45))
            draw.rectangle([px - sz, py - sz, px + sz, py + sz], fill=color)
        else:
            px = int((math.sin(seed + t * 0.5) * 0.5 + 0.5) * W)
            py = int(y_range[1] - ((t * (45 + (i % 5) * 18) + seed * 15) % (y_range[1] - y_range[0])))
            sz = 3 + (i % 4) * 2
            draw.rectangle([px, py, px + sz, py + sz], fill=color)

def draw_hud_chrome(draw, t, scene_tag):
    f_tag = ImageFont.truetype(FONT_MONO, 24)
    draw.rounded_rectangle([44, 58, 395, 112], radius=16, fill=(14, 16, 24), outline=(56, 189, 248), width=2)
    draw.ellipse([64, 77, 80, 93], fill=(239, 68, 68) if int(t * 2) % 2 == 0 else (120, 24, 24))
    draw.text((94, 71), scene_tag, font=f_tag, fill=(230, 236, 248))

def render_single_frame(frame_idx):
    t = frame_idx / FPS
    if t < 4.2:
        st = t / 4.2
        img = make_sky_gradient((16, 24, 58), (44, 34, 88))
        draw = ImageDraw.Draw(img)
        horizon = 1040
        draw_city_skyline(draw, horizon, t, (56, 189, 248))
        draw_roblox_studs_floor(draw, horizon, t, (56, 189, 248), dark_mode=False)
        draw_particles(draw, t, 22, (125, 211, 252))
        h1 = draw_roblox_avatar(draw, 225, 1190, scale=1.05, torso_col=(16, 185, 129), walk_phase=t * 3.5, expression="smile")
        h2 = draw_roblox_avatar(draw, 855, 1200, scale=1.05, torso_col=(139, 92, 246), walk_phase=t * 3.5 + 1.5, expression="neutral")
        h3 = draw_roblox_avatar(draw, 540, 1340, scale=lerp(1.22, 1.38, ease_out_cubic(st)), torso_col=(37, 99, 235), walk_phase=t * 4.0, expression="neutral")
        draw_billboard_counter(img, 225, h1, "100", (52, 211, 153), scale=0.85)
        draw_billboard_counter(img, 855, h2, "84", (56, 189, 248), scale=0.85)
        draw_billboard_counter(img, 540, h3, "100", (56, 189, 248), scale=1.12, pulse=0.5 + 0.5 * math.sin(t * 6))
        draw_hud_chrome(ImageDraw.Draw(img), t, "ROBLOX // WORLD 01")
    elif t < 8.35:
        lt = t - 4.2
        st = lt / 4.15
        img = make_sky_gradient((30, 12, 28), (12, 14, 24))
        draw = ImageDraw.Draw(img)
        horizon = 1060
        draw_city_skyline(draw, horizon, t, (244, 63, 94))
        draw_roblox_studs_floor(draw, horizon, t, (244, 63, 94), dark_mode=True)
        dissolve = clamp((st - 0.35) / 0.55)
        shake_x = int(math.sin(t * 55) * 10 * dissolve)
        h = draw_roblox_avatar(draw, 540 + shake_x, 1350, scale=1.45, torso_col=(220, 38, 38), walk_phase=0.0, expression="shock", alpha_dissolve=dissolve)
        if dissolve > 0.05:
            draw_particles(draw, lt, 45, (255, 65, 95), burst_center=(540, 1100))
        num = "1" if st < 0.35 else "0"
        col = (251, 191, 36) if st < 0.35 else (255, 42, 75)
        draw_billboard_counter(img, 540 + shake_x, h, num, col, sub_label="VANISHING..." if st >= 0.35 else "LIES LEFT", scale=1.25, pulse=0.5 + 0.5 * math.sin(t * 14))
        draw_hud_chrome(ImageDraw.Draw(img), t, "RULE // ZERO LIES")
    elif t < 11.95:
        lt = t - 8.35
        st = lt / 3.6
        img = make_sky_gradient((18, 28, 52), (48, 38, 66))
        draw = ImageDraw.Draw(img)
        horizon = 1050
        draw_city_skyline(draw, horizon, t, (251, 191, 36))
        draw_roblox_studs_floor(draw, horizon, t, (56, 189, 248), dark_mode=False)
        draw_3d_box(draw, 528, 560, 24, 520, 14, (55, 65, 81))
        draw_3d_box(draw, 495, 535, 90, 34, 18, (254, 240, 138))
        draw_particles(draw, t, 18, (253, 224, 71))
        h_me = draw_roblox_avatar(draw, 330, 1340, scale=1.32, torso_col=(37, 99, 235), walk_phase=t * 1.4, expression="smile")
        h_bf = draw_roblox_avatar(draw, 750, 1340, scale=1.32, torso_col=(245, 158, 11), leg_col=(30, 58, 138), walk_phase=t * 1.4 + 0.8, expression="smile")
        draw_billboard_counter(img, 330, h_me, "100", (52, 211, 153), sub_label="AVERAGE", scale=1.08, pulse=0.3 if st < 0.5 else 0.0)
        draw_billboard_counter(img, 750, h_bf, "50", (56, 189, 248), sub_label="BEST FRIEND", scale=1.08, pulse=0.8 if st >= 0.5 else 0.1)
        draw_hud_chrome(ImageDraw.Draw(img), t, "PLAYERS // 100 vs 50")
    elif t < 15.85:
        lt = t - 11.95
        st = lt / 3.9
        img = make_sky_gradient((14, 16, 26), (22, 16, 28))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 1260], fill=(20, 22, 34))
        draw_roblox_studs_floor(draw, 1260, t * 0.2, (244, 63, 94), dark_mode=True)
        mx0, my0, mx1, my1 = 155, 240, 925, 1180
        draw_3d_box(draw, mx0 - 24, my0 - 24, (mx1 - mx0) + 48, (my1 - my0) + 48, 22, (48, 52, 68))
        draw.rectangle([mx0, my0, mx1, my1], fill=(24, 30, 44), outline=(148, 163, 184), width=5)
        draw.polygon([(mx0 + 40, my0), (mx0 + 180, my0), (mx0, my0 + 260), (mx0, my0 + 120)], fill=(36, 46, 66))
        draw.polygon([(mx1 - 240, my1), (mx1 - 80, my1), (mx1, my1 - 240), (mx1, my1 - 360)], fill=(32, 42, 60))
        zoom = lerp(1.38, 1.62, ease_out_cubic(st))
        shake = int(math.sin(t * 42) * 8) if st > 0.45 else 0
        h_ref = draw_roblox_avatar(draw, 540 + shake, 1165, scale=zoom, torso_col=(37, 99, 235), walk_phase=0.0, expression="shock" if st > 0.4 else "tense")
        draw_billboard_counter(img, 540 + shake, h_ref, "0", (255, 32, 68), sub_label="WARNING: 0 LEFT", scale=1.28, pulse=0.5 + 0.5 * math.sin(t * 14))
        draw_hud_chrome(ImageDraw.Draw(img), t, "MIRROR // CRITICAL")
    else:
        lt = t - 15.85
        if lt > 3.65:
            img = Image.new("RGB", (W, H), (8, 8, 12))
            draw = ImageDraw.Draw(img)
            f_big = ImageFont.truetype(FONT_BOLD, 74)
            f_sm = ImageFont.truetype(FONT_MONO, 30)
            txt = "0 LIES LEFT."
            tb = draw.textbbox((0, 0), txt, font=f_big)
            draw.text(((W - (tb[2] - tb[0])) // 2, 840), txt, font=f_big, fill=(255, 42, 75))
            sub = "PART 2 COMING SOON..."
            sb = draw.textbbox((0, 0), sub, font=f_sm)
            draw.text(((W - (sb[2] - sb[0])) // 2, 950), sub, font=f_sm, fill=(180, 190, 210))
            return img.tobytes()
        st = lt / 3.65
        img = make_sky_gradient((28, 10, 18), (10, 10, 16))
        draw = ImageDraw.Draw(img)
        draw_roblox_studs_floor(draw, 1120, t * 0.25, (255, 42, 75), dark_mode=True)
        impact = st > 0.55
        shake_x = int(math.sin(t * 75) * (18 if impact else 4))
        shake_y = int(math.cos(t * 68) * (14 if impact else 3))
        h = draw_roblox_avatar(draw, 540 + shake_x, 1480 + shake_y, scale=lerp(1.75, 2.05, ease_out_cubic(st)), torso_col=(37, 99, 235), walk_phase=0.0, expression="smile" if not impact else "shock")
        if st > 0.35:
            draw_speech_bubble(draw, 740 + shake_x, 860 + shake_y, "\"I'm fine.\"", scale=1.05)
        if impact:
            draw_particles(draw, lt - 2.0, 50, (255, 42, 75), burst_center=(540, 620))
        draw_billboard_counter(img, 540 + shake_x, h + shake_y, "-1" if impact else "0", (255, 24, 58), sub_label="SYSTEM ERROR" if impact else "0 LIES LEFT", scale=1.35, pulse=1.0 if impact else 0.5 + 0.5 * math.sin(t * 16))
        draw_hud_chrome(ImageDraw.Draw(img), t, "ALERT // DISCONNECTING")
        if impact:
            arr = np.array(img)
            arr[:, 12:, 0] = arr[:, :-12, 0]
            arr[:, :-12, 2] = arr[:, 12:, 2]
            img = Image.fromarray(arr)
    draw_viral_caption(img, t)
    return img.tobytes()

def generate_cinematic_bgm():
    sr = 44100
    n = int(sr * DURATION)
    t = np.linspace(0, DURATION, n, endpoint=False)
    pad = (
        0.22 * np.sin(2 * np.pi * 73.42 * t)
        + 0.16 * np.sin(2 * np.pi * 110.0 * t)
        + 0.10 * np.sin(2 * np.pi * 174.61 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.18 * t))
        + 0.06 * np.sin(2 * np.pi * 261.63 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * t))
    )
    hb = np.zeros_like(t)
    for beat_t in np.arange(11.8, 19.2, 0.72):
        for offset, amp in [(0.0, 0.55), (0.18, 0.35)]:
            dt = t - (beat_t + offset)
            mask = (dt >= 0) & (dt < 0.16)
            hb[mask] += amp * np.exp(-dt[mask] * 26.0) * np.sin(2 * np.pi * 55.0 * dt[mask])
    dt_imp = t - 17.85
    imp_mask = (dt_imp >= 0) & (dt_imp < 2.2)
    imp = np.zeros_like(t)
    imp[imp_mask] = 0.75 * np.exp(-dt_imp[imp_mask] * 1.8) * np.sin(2 * np.pi * (95.0 * np.exp(-dt_imp[imp_mask] * 1.6) + 32.0) * dt_imp[imp_mask])
    mix = 0.28 * pad + 0.42 * hb + 0.55 * imp
    mix = np.clip(mix * np.minimum(1.0, t / 0.6) * np.minimum(1.0, (DURATION - t) / 0.8), -0.95, 0.95)
    wavfile.write(BGM_WAV, sr, (mix * 32767).astype(np.int16))

def main():
    t0 = time.time()
    generate_cinematic_bgm()
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    frames_dir = os.path.join(OUT_DIR, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # Render frames sequentially (low RAM) and save as crisp 720x1280 HD 9:16 JPEGs
    for idx in range(TOTAL_FRAMES):
        raw = render_single_frame(idx)
        im = Image.frombytes("RGB", (W, H), raw).resize((720, 1280), Image.Resampling.BILINEAR)
        im.save(os.path.join(frames_dir, f"f_{idx:04d}.jpg"), quality=92)
        if (idx + 1) % 150 == 0:
            print(f"Rendered {idx + 1}/{TOTAL_FRAMES} frames ({time.time() - t0:.1f}s)", flush=True)

    # Encode H.264 MP4 + mix ElevenLabs voiceover & cinematic BGM cleanly
    cmd = [
        ffmpeg_exe, "-y",
        "-threads", "1",
        "-framerate", str(FPS),
        "-i", os.path.join(frames_dir, "f_%04d.jpg"),
        "-i", VOICE_MP3,
        "-i", BGM_WAV,
        "-filter_complex", "[1:a]volume=1.18[vo];[2:a]volume=0.42[bg];[vo][bg]amix=inputs=2:duration=longest:dropout_transition=2[aout]",
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-t", str(DURATION),
        FINAL_MP4,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-1500:])
    print(f"DONE: {FINAL_MP4} ({os.path.getsize(FINAL_MP4)/1024/1024:.2f} MB) in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
