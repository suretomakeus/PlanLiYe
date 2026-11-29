#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_demo_visuals.py — seq_00 演示可视化（纯本地 CPU 后处理）

只新建本脚本，只输出 2 个文件到 experiments/outputs/m_report/：
  seq_00_demo_3panel.mp4   三联同步视频（100 帧 / 20 fps）
  seq_00_demo_3d.html      离线可拖拽交互 3D 网页（plotly 内联，双击即开）

铁律：
  - 不上 GPU、不重跑 B1/B2/M；m_poses/、b2_kaggle_v5_locked/、degraded/、
    m_trajectory.json、m_per_frame.csv、motion_descriptors.*、seq_00_visual.gif 等一律只读。
  - 投影口径严格沿用 seq_00_visual.gif 里已验证对齐的 direct_ydown
    （to_cam_point/to_cam_dir 的 flip_y=True；u = f*X/Z + cx, v = f*Y/Z + cy），
    以及同一个固定 180×180 局部裁剪视野框。绝不改口径、不做二次标定。
  - 轨迹源为 m_trajectory.json 的 seq_00；在本脚本内按 extract_motion_metrics.py
    同一套「逐帧连续锁定 180° + 多数票全局定向 + savgol(11,2)」重算去翻转+平滑结果，
    并与 motion_descriptors.json 的 tip_clean_cm / axis_clean 逐点核对，确保口径一致。

用法： python experiments/reconstruct/make_demo_visuals.py
"""
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
SEQ = ROOT / "data" / "v5" / "seq_00"
OUT = ROOT / "experiments" / "outputs" / "m_report"
MP4 = OUT / "seq_00_demo_3panel.mp4"
HTML = OUT / "seq_00_demo_3d.html"

TIP_Z_M = 0.0646698                 # 器械物体系尖端偏移；杆总长 L = 2 * tip_z
L_M = 2.0 * TIP_Z_M
CROP = 180                          # 与 seq_00_visual.gif 相同的固定裁剪框边长
PANEL = 500                         # 单屏 500×500，总 1500×500
SC = PANEL / CROP                   # 裁剪框 -> 单屏 的显示放大倍数
N, FPS = 100, 20
SG_WINDOW, SG_POLY = 11, 2
AXIS_LEN_M = 0.015                  # 三色局部坐标轴长度 1.5 cm


# ---------------------------------------------------------------- 坐标口径
# 与 report_b2.py / seq_00_visual.gif 逐行一致：direct_ydown
def quat_axis(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    w, qv = q[0], q[1:]
    v = np.array([0.0, 0.0, 1.0])
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))


def cam_basis(meta):
    return (np.array(meta["camL_pos"], float), np.array(meta["right"], float),
            np.array(meta["up"], float), np.array(meta["forward"], float))


def to_cam_dir(v, cam, flip_y):
    _, R, U, F = cam
    out = np.array([v @ R, v @ U, v @ F])
    if flip_y:
        out[1] = -out[1]
    return out


def to_cam_point(p, cam, flip_y):
    return to_cam_dir(np.asarray(p, float) - cam[0], cam, flip_y)


def project(P, K, ydown=True):
    """OpenCV 针孔投影；direct_ydown 时 v = f*Y/Z + cy（不额外翻 y）。"""
    X, Y, Z = np.asarray(P, float)
    q = K @ np.array([X / Z, (Y if ydown else -Y) / Z, 1.0])
    return q[:2]


# ------------------------------------------------- 去 180° 翻转 + SG 平滑
def lock_180_flips(axis, tip_m):
    """与 extract_motion_metrics.py 的 lock_180_flips 完全一致（全程不看真值）。"""
    A_raw = np.asarray(axis, float).copy()
    A_raw /= np.maximum(np.linalg.norm(A_raw, axis=1, keepdims=True), 1e-12)
    A = A_raw.copy()
    P = np.asarray(tip_m, float).copy()
    n = len(A)

    def flip(i):
        a_old = A[i].copy()
        A[i] = -a_old
        P[i] = P[i] - L_M * a_old

    flipped = []
    for t in range(1, n):
        if float(np.dot(A[t], A[t - 1])) < 0.0:
            flip(t)
            flipped.append(t)
    same = int(np.count_nonzero(np.sum(A * A_raw, axis=1) > 0.0))
    global_flip = bool(same * 2 < n)
    if global_flip:
        for i in range(n):
            flip(i)
    neg = int(np.count_nonzero(np.sum(A[1:] * A[:-1], axis=1) < 0.0))
    return A, P, dict(n_frame_flips=len(flipped), flipped_frames=flipped,
                      global_flip=global_flip, remaining_negative_axis_dots=neg)


# ------------------------------------------------------------------ 数据
def load_data():
    meta = json.load(open(SEQ / "meta.json", encoding="utf-8"))
    cam = cam_basis(meta)
    f = float(meta["f"])
    W, H = meta["res"]
    K = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]])

    frames = json.load(open(OUT / "m_trajectory.json", encoding="utf-8"))["sequences"]["seq_00"]["frames"]
    if len(frames) != N:
        raise RuntimeError(f"seq_00 帧数 {len(frames)} != {N}")
    tip_raw_m = np.asarray([x["tip_cam_m"] for x in frames], float)
    axis_raw = np.asarray([x["axis_cam"] for x in frames], float)

    axis_clean, tip_lock_m, flipinfo = lock_180_flips(axis_raw, tip_raw_m)
    tip_clean_cm = np.asarray(savgol_filter(tip_lock_m * 100.0, SG_WINDOW, SG_POLY, axis=0), float)
    tip_clean_m = tip_clean_cm / 100.0
    tail_m = tip_clean_m - L_M * axis_clean

    # 与既有去翻转+平滑产物逐点核对（只读，保证口径没漂移）
    ref = json.load(open(OUT / "motion_descriptors.json", encoding="utf-8"))["sequences"]["seq_00"]
    if not (np.allclose(tip_clean_cm, np.asarray(ref["tip_clean_cm"], float), atol=1e-4)
            and np.allclose(axis_clean, np.asarray(ref["axis_clean"], float), atol=1e-4)):
        raise RuntimeError("重算的去翻转+平滑轨迹与 motion_descriptors.json 不一致，拒绝出图")

    # 真值只用于画对照轨迹 / 显示 3D 误差，不参与任何位姿处理
    gt_m = []
    for i in range(N):
        g = json.load(open(SEQ / f"frame_{i:04d}.json", encoding="utf-8"))["instr1"]
        TC = to_cam_point(g["pos"], cam, True)
        TD = to_cam_dir(quat_axis(g["quat"]), cam, True)
        gt_m.append(TC + TD * TIP_Z_M)
    gt_m = np.asarray(gt_m, float)

    P_tip = np.stack([project(p, K) for p in tip_clean_m])
    P_tail = np.stack([project(p, K) for p in tail_m])
    P_gt = np.stack([project(p, K) for p in gt_m])

    # 固定的 180×180 局部视野框（与 seq_00_visual.gif 完全同一公式）
    mid = (P_tip + P_tail) / 2.0
    ctr = np.median(mid, axis=0)
    x0 = max(0, min(W - CROP, int(round(ctr[0] - CROP / 2))))
    y0 = max(0, min(H - CROP, int(round(ctr[1] - CROP / 2))))

    # 第 0 帧投影是否贴住器械（背景差分 mask，和 GIF 生成时同一检查）
    left0 = np.asarray(Image.open(SEQ / "left" / "frame_0000.png").convert("RGB"), float)
    bg = np.asarray(Image.open(SEQ / "bg_left.png").convert("RGB"), float)
    mask = np.linalg.norm(left0 - bg, axis=2) > float(meta["thresh"])
    ys, xs = np.nonzero(mask)
    fg = np.stack([xs, ys], axis=1).astype(float)

    def nearest(p):
        return float(np.min(np.linalg.norm(fg - np.asarray(p, float), axis=1)))

    seg = np.linspace(P_tip[0], P_tail[0], 51)
    dseg = [nearest(p) for p in seg]
    d_tip, d_tail, d_gt = nearest(P_tip[0]), nearest(P_tail[0]), nearest(P_gt[0])
    d_yup = nearest(project(tip_clean_m[0], K, ydown=False))
    print(f"[check] frame0 mask px={int(mask.sum())} bbox x={xs.min()}-{xs.max()} y={ys.min()}-{ys.max()}")
    print(f"[check] direct_ydown: pred tip {d_tip:.1f}px | rod tail {d_tail:.1f}px | "
          f"gt tip {d_gt:.1f}px | rod 51 samples median {np.median(dseg):.1f}px "
          f"max {max(dseg):.1f}px | y-up (wrong) {d_yup:.1f}px")
    if not (d_tip <= 5 and d_tail <= 5 and np.median(dseg) <= 5):
        raise RuntimeError("第 0 帧投影没贴住器械，拒绝出图")
    print(f"[check] 投影口径 = direct_ydown；固定裁剪框 {CROP}x{CROP} @ ({x0},{y0})，与 GIF 一致")

    return dict(meta=meta, K=K, W=W, H=H, x0=x0, y0=y0,
                tip_cm=tip_clean_cm, tail_cm=tail_m * 100.0, gt_cm=gt_m * 100.0,
                tip_m=tip_clean_m, tail_m=tail_m, gt_m=gt_m,
                axis=axis_clean, P_tip=P_tip, P_tail=P_tail, P_gt=P_gt,
                flipinfo=flipinfo, frame0_median_px=float(np.median(dseg)))


# ------------------------------------------------------------- 2D 绘图工具
def font(size=18):
    fp = Path("C:/Windows/Fonts/consola.ttf")
    return ImageFont.truetype(str(fp), size) if fp.exists() else ImageFont.load_default()


def dashed(dr, a, b, fill, width=2, dash=8, gap=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dv = b - a
    ln = float(np.linalg.norm(dv))
    if ln < 1e-6:
        return
    u = dv / ln
    s = 0.0
    while s < ln:
        e = min(s + dash, ln)
        dr.line([tuple(a + u * s), tuple(a + u * e)], fill=fill, width=width)
        s += dash + gap


def ortho_basis(a):
    """以杆伸长方向为主轴构造正交基。"""
    a = np.asarray(a, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(a @ np.array([0.0, 0.0, 1.0])) < 0.9 else np.array([1.0, 0.0, 0.0])
    e2 = np.cross(a, tmp)
    e2 /= max(np.linalg.norm(e2), 1e-12)
    e3 = np.cross(a, e2)
    return a, e2, e3


def make_2d_panels(D, t, zoom, fnt):
    def sc(p):
        return (float((p[0] - D["x0"]) * SC), float((p[1] - D["y0"]) * SC))

    P_tip, P_tail, P_gt = D["P_tip"], D["P_tail"], D["P_gt"]
    label = f"Frame {t:03d}/100"

    # 左屏：干净原图放大，只标一行字
    left = zoom.copy()
    dl = ImageDraw.Draw(left)
    dl.text((10, 8), f"Original (Zoom) | {label}", fill=(255, 255, 255), font=fnt,
            stroke_width=2, stroke_fill=(0, 0, 0))

    # 中屏：同裁剪框 + 4 样元素
    mid = zoom.copy().convert("RGBA")
    ov = Image.new("RGBA", (PANEL, PANEL), (0, 0, 0, 0))
    do = ImageDraw.Draw(ov)
    # 3) 蓝色虚线真值轨迹 + 蓝色空心小圆点（全轨迹作参照）
    for i in range(1, N):
        dashed(do, sc(P_gt[i - 1]), sc(P_gt[i]), (80, 160, 255, 230), width=2)
    # 2) 红色彗星拖尾：仅最近 15 帧，透明度渐隐
    for k in range(1, 16):
        i = t - k
        if i < 1:
            continue
        alpha = int(235 * (1.0 - (k - 1) / 15.0))
        do.line([sc(P_tip[i - 1]), sc(P_tip[i])], fill=(255, 48, 48, alpha), width=3)
    mid = Image.alpha_composite(mid, ov)
    dm = ImageDraw.Draw(mid)
    # 1) 绿色细线：杆尾 -> 尖端
    dm.line([sc(P_tail[t]), sc(P_tip[t])], fill=(60, 255, 90), width=3)
    # 4) 尖端三色局部坐标轴（红=杆轴 / 绿 / 蓝），每根 1.5 cm
    axes = ortho_basis(D["axis"][t])
    for e, col in zip(axes, [(255, 70, 70), (60, 200, 90), (90, 140, 255)]):
        q = sc(project(D["tip_m"][t] + AXIS_LEN_M * e, D["K"]))
        dm.line([sc(P_tip[t]), q], fill=col, width=3)
    gx, gy = sc(P_gt[t])
    dm.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], outline=(80, 160, 255), width=2)
    px, py = sc(P_tip[t])
    dm.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 55, 55))
    err_cm = float(np.linalg.norm(D["tip_m"][t] - D["gt_m"][t]) * 100.0)
    dm.text((10, 8), f"2D Reproj | 3D Err: {err_cm:.2f} cm", fill=(255, 255, 255), font=fnt,
            stroke_width=2, stroke_fill=(0, 0, 0))
    return left, mid.convert("RGB")


# ------------------------------------------------------- 右屏 matplotlib 3D
def make_3d_renderer(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    allp = np.vstack([D["tip_cm"], D["tail_cm"], D["gt_cm"]])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    ctr = (lo + hi) / 2.0
    half = max(float(np.max(hi - lo)) / 2.0 * 1.15, L_M * 100.0 * 0.65)
    rng = [(float(ctr[k] - half), float(ctr[k] + half)) for k in range(3)]

    fig = plt.figure(figsize=(PANEL / 100, PANEL / 100), dpi=100, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.9)

    def render(t):
        ax.clear()
        P, T, G = D["tip_cm"], D["tail_cm"], D["gt_cm"]
        ax.plot(G[:, 0], G[:, 1], G[:, 2], "--", color="#2f6db3", lw=1.8, alpha=.85)
        if t > 0:
            ax.plot(P[:t + 1, 0], P[:t + 1, 1], P[:t + 1, 2], "-", color="#8c2d24", lw=3.2)
        ax.plot([T[t, 0], P[t, 0]], [T[t, 1], P[t, 1]], [T[t, 2], P[t, 2]],
                "-", color="#2eaa4c", lw=5.0)
        ax.scatter([P[t, 0]], [P[t, 1]], [P[t, 2]], color="#8c2d24", s=34, depthshade=False)
        ax.scatter([G[t, 0]], [G[t, 1]], [G[t, 2]], facecolors="none",
                   edgecolors="#2f6db3", s=42, depthshade=False)
        ax.set_xlim(*rng[0]); ax.set_ylim(*rng[1]); ax.set_zlim(*rng[2])
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X (cm)"); ax.set_ylabel("Y (cm)"); ax.set_zlabel("Z (cm)")
        ax.set_title(f"3D Virtual Space (cm) | Frame {t:03d}/100", fontsize=11, pad=2)
        ax.grid(alpha=.3)
        ax.view_init(elev=22, azim=-58)       # 视角写死，播放不跳
        fig.canvas.draw()
        arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        return Image.fromarray(arr).convert("RGB")

    def close():
        plt.close(fig)

    return render, close


# ----------------------------------------------------------------- 产出 1
def write_mp4(D):
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{3 * PANEL}x{PANEL}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(MP4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    fnt = font(18)
    render3d, close3d = make_3d_renderer(D)
    try:
        for t in range(N):
            im = Image.open(SEQ / "left" / f"frame_{t:04d}.png").convert("RGB")
            zoom = im.crop((D["x0"], D["y0"], D["x0"] + CROP, D["y0"] + CROP)).resize(
                (PANEL, PANEL), Image.Resampling.BILINEAR)
            left, mid = make_2d_panels(D, t, zoom, fnt)
            right = render3d(t)
            frame = Image.new("RGB", (3 * PANEL, PANEL), "white")
            frame.paste(left, (0, 0))
            frame.paste(mid, (PANEL, 0))
            frame.paste(right, (2 * PANEL, 0))
            proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            if t % 25 == 0:
                print(f"[mp4] frame {t:03d}/{N}", flush=True)
    finally:
        close3d()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg 失败 ({rc}): {err}")
    print(f"[mp4] {MP4} | {MP4.stat().st_size / 1024 / 1024:.2f} MB | "
          f"{N} frames @ {FPS} fps = {N / FPS:.1f}s", flush=True)


# ----------------------------------------------------------------- 产出 2
def write_html(D):
    import plotly.graph_objects as go

    P, T, G = D["tip_cm"], D["tail_cm"], D["gt_cm"]

    def line3(pts, color, width, name, dash=None, showlegend=True):
        pts = np.asarray(pts, float)
        return go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
                            line=dict(color=color, width=width, dash=dash),
                            name=name, showlegend=showlegend, hoverinfo="skip")

    def dot3(p, color, size, name, open_marker=False, showlegend=False):
        kw = dict(size=size, color=color)
        if open_marker:
            kw = dict(symbol="circle-open", size=size, color=color,
                      line=dict(color=color, width=3))
        return go.Scatter3d(x=[float(p[0])], y=[float(p[1])], z=[float(p[2])],
                            mode="markers", marker=kw, name=name,
                            showlegend=showlegend, hoverinfo="skip")

    # 0 全轨迹底衬（静态） / 1 长出中的深红轨迹 / 2 当前红点 / 3 绿色杆身
    # 4 蓝色虚线真值全轨迹（静态） / 5 当前蓝色空心点
    fig = go.Figure(data=[
        line3(P, "#c98d86", 3, "预测尖端轨迹（全）"),
        line3(P[:1], "#8c2d24", 7, "预测尖端轨迹（随帧长出）"),
        dot3(P[0], "#8c2d24", 8, "当前预测尖端"),
        line3(np.vstack([T[0], P[0]]), "#2eaa4c", 9, "当前器械杆身"),
        line3(G, "#2f6db3", 4, "真值尖端轨迹", dash="dash"),
        dot3(G[0], "#2f6db3", 9, "当前真值尖端", open_marker=True),
    ])

    frames = []
    for t in range(N):
        frames.append(go.Frame(
            name=str(t),
            data=[line3(P[:t + 1], "#8c2d24", 7, "预测尖端轨迹（随帧长出）", showlegend=False),
                  dot3(P[t], "#8c2d24", 8, "当前预测尖端"),
                  line3(np.vstack([T[t], P[t]]), "#2eaa4c", 9, "当前器械杆身", showlegend=False),
                  dot3(G[t], "#2f6db3", 9, "当前真值尖端", open_marker=True)],
            traces=[1, 2, 3, 5]))
    fig.frames = frames

    allp = np.vstack([P, T, G])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    ctr = (lo + hi) / 2.0
    half = max(float(np.max(hi - lo)) / 2.0 * 1.15, L_M * 100.0 * 0.65)
    rng = [[float(ctr[k] - half), float(ctr[k] + half)] for k in range(3)]

    def axis_cfg(title, r):
        return dict(title=title, range=r, showbackground=True,
                    backgroundcolor="rgb(250,250,250)", gridcolor="rgb(218,218,218)",
                    zerolinecolor="rgb(190,190,190)", showspikes=False)

    fig.update_layout(
        title=dict(text="seq_00 · 3D Virtual Space (cm) · 鼠标拖拽 360° 旋转 / 滚轮缩放",
                   x=0.5, font=dict(size=16)),
        template="plotly_white", paper_bgcolor="white", uirevision="fixed-view",
        margin=dict(l=0, r=0, t=48, b=0),
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.75)"),
        scene=dict(aspectmode="cube", uirevision="fixed-view", dragmode="orbit",
                   camera=dict(eye=dict(x=1.45, y=1.45, z=1.10)),
                   xaxis=axis_cfg("X (cm)", rng[0]),
                   yaxis=axis_cfg("Y (cm)", rng[1]),
                   zaxis=axis_cfg("Z (cm)", rng[2])),
        updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=0.02,
                          xanchor="left", yanchor="bottom",
                          buttons=[
                              dict(label="▶ Play", method="animate",
                                   args=[None, dict(frame=dict(duration=50, redraw=True),
                                                   fromcurrent=True, mode="immediate",
                                                   transition=dict(duration=0))]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                     mode="immediate",
                                                     transition=dict(duration=0))]),
                          ])],
        sliders=[dict(active=0, x=0.18, len=0.78, y=0.03, xanchor="left",
                      currentvalue=dict(prefix="Frame ", visible=True),
                      pad=dict(t=0, b=0),
                      steps=[dict(label=str(t), method="animate",
                                  args=[[str(t)], dict(mode="immediate",
                                                      frame=dict(duration=50, redraw=True),
                                                      transition=dict(duration=0))])
                             for t in range(N)])],
    )
    fig.write_html(str(HTML), include_plotlyjs=True, full_html=True, auto_play=False,
                   config={"scrollZoom": True, "displaylogo": False, "responsive": True},
                   div_id="demo3d")
    print(f"[html] {HTML} | {HTML.stat().st_size / 1024 / 1024:.2f} MB | "
          f"{len(fig.frames)} frames | plotly.js 已内联", flush=True)


def main():
    D = load_data()
    print(f"[data] seq_00 {N} 帧 | 逐帧锁定翻转 {D['flipinfo']['n_frame_flips']} 帧 | "
          f"残余 dot<0 {D['flipinfo']['remaining_negative_axis_dots']} | "
          f"杆长 {L_M * 100:.2f} cm", flush=True)
    write_mp4(D)
    write_html(D)
    print("[done] 只写出 2 个文件，原有位姿 / 评估 / 归档产物均未改动", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
