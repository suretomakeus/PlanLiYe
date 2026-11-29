#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trajectories_v6.py — Route A 参数化三维轨迹生成器（替代 v5 的保守随机游走）

与 collect_data_v5.py 保持完全一致的相机内参/外参、分辨率 (320x240, 30fps 等效)、
器械长度 (0.1293396 m) 与 Genesis 四元数 (w, x, y, z) 约定。

6 条序列 × 100 帧（共 600 帧，构成 3 组「熟手 expert vs 新手 novice」配对样本）：
  - seq_00 (val,   arc_expert)        vs seq_03 (val,   arc_novice)        : 弧线缝合摆动
  - seq_01 (val,   fig8_expert)       vs seq_04 (val,   fig8_novice)       : 8 字空间操作
  - seq_02 (train, depth_line_expert) vs seq_05 (train, depth_line_novice) : 深度进退+斜向扫掠

用法：
  python experiments/route_a/trajectories_v6.py --verify
  python experiments/route_a/trajectories_v6.py --verify --preview-dir experiments/outputs_route_a/local_check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ---------------- 相机与器械常数（与 collect_data_v5.py / tip.json 一致） ----------------
RES_W, RES_H, FOV = 320, 240, 60
F_PX = float((RES_H / 2) / np.tan(np.radians(FOV / 2)))
CX, CY = RES_W / 2.0, RES_H / 2.0
B_M = 0.06
THRESH = 30
LOOK_DIST = 0.8
FPS = 30.0
DT = 1.0 / FPS
N_FRAMES = 100

CAM_CENTER = np.array([0.0, -0.6, 0.35], dtype=np.float64)
FORWARD = np.array([0.0, 0.7, -0.5], dtype=np.float64)
FORWARD /= np.linalg.norm(FORWARD)
RIGHT = np.cross(FORWARD, np.array([0.0, 0.0, 1.0], dtype=np.float64))
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FORWARD)
CAM_L_POS = CAM_CENTER - RIGHT * (B_M / 2.0)
CAM_R_POS = CAM_CENTER + RIGHT * (B_M / 2.0)

TIP_Z_M = 0.0646698
ROD_LENGTH_M = 2.0 * TIP_Z_M  # 0.1293396 m

# 工作空间基准中心（靠近光轴中心并保留离地安全净空）
WORK_CENTER = np.array([0.0, -0.238, 0.144], dtype=np.float64)

SEQUENCE_SPECS = [
    dict(seq="seq_00", split="val",   task="arc",        skill="expert", seed=2000),
    dict(seq="seq_01", split="val",   task="fig8",       skill="expert", seed=2001),
    dict(seq="seq_02", split="train", task="depth_line", skill="expert", seed=2002),
    dict(seq="seq_03", split="val",   task="arc",        skill="novice", seed=2003),
    dict(seq="seq_04", split="val",   task="fig8",       skill="novice", seed=2004),
    dict(seq="seq_05", split="train", task="depth_line", skill="novice", seed=2005),
]


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _quat_from_z_and_roll(axis: np.ndarray, roll_rad: float = 0.0) -> np.ndarray:
    """构造 Genesis 四元数 (w, x, y, z)，使得局部 +z 指向 axis，且绕局部 +z 旋转 roll_rad。"""
    a = _normalize(np.asarray(axis, dtype=np.float64))
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(z, a)
    c = float(z @ a)
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        q_align = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if c >= 0 else np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    else:
        v /= s
        ang = float(np.arctan2(s, c))
        q_align = np.concatenate([[np.cos(ang / 2.0)], v * np.sin(ang / 2.0)])
    # 局部绕 z 轴转 roll: q = q_align * q_roll
    q_roll = np.array([np.cos(roll_rad / 2.0), 0.0, 0.0, np.sin(roll_rad / 2.0)], dtype=np.float64)
    w1, x1, y1, z1 = q_align
    w2, x2, y2, z2 = q_roll
    q = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def quat_to_axis(q: np.ndarray) -> np.ndarray:
    """Genesis 四元数 (w, x, y, z) → 物体局部 +z 在世界系的单位向量。"""
    q = _normalize(np.asarray(q, dtype=np.float64))
    w, qv = q[0], q[1:]
    v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return v + 2.0 * w * np.cross(qv, v) + 2.0 * np.cross(qv, np.cross(qv, v))


def _min_jerk(tau: np.ndarray) -> np.ndarray:
    """五次多项式最小加加速度时间映射，起止速度/加速度均为 0。"""
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def _novice_time_warp(tau: np.ndarray) -> np.ndarray:
    """新手操作时间轴：包含两次停顿犹豫（hesitation）与急动加速。"""
    w = tau.copy()
    # 在 tau=0.33 与 tau=0.68 附近制造平台停顿 + 补偿加速
    w += 0.032 * np.sin(2.0 * np.pi * tau) - 0.028 * np.sin(4.0 * np.pi * tau)
    w = np.clip(w, 0.0, 1.0)
    w[0], w[-1] = 0.0, 1.0
    return w


def _smoothed_noise(rng: np.random.Generator, n: int, dims: int, sigma: float, window: int = 5) -> np.ndarray:
    raw = rng.normal(0.0, sigma, size=(n, dims))
    kernel = np.hanning(window + 2)[1:-1]
    kernel /= kernel.sum()
    out = np.zeros_like(raw)
    for d in range(dims):
        out[:, d] = np.convolve(raw[:, d], kernel, mode="same")
    # 首尾渐弱，保持边界干净
    taper = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 0.5
    return out * taper[:, None]


def generate_sequence(spec: Dict, n_frames: int = N_FRAMES) -> Dict:
    """生成单条参数化轨迹：返回 positions (N,3), quats (N,4), tips (N,3), axes (N,3)。"""
    task = spec["task"]
    skill = spec["skill"]
    rng = np.random.default_rng(spec["seed"])
    tau = np.linspace(0.0, 1.0, n_frames)

    if skill == "expert":
        s = _min_jerk(tau)
    else:
        s = _novice_time_warp(tau)

    # 在相机正交基 (RIGHT, UP, FORWARD) 中构造大跨度、大幅度摆转轨迹
    if task == "arc":
        theta = (-0.65 + 1.30 * s) * (np.pi / 2.0)  # ~117 deg 大圆弧扫掠
        off_r = 0.135 * np.sin(theta)
        off_u = 0.050 * np.cos(theta) - 0.025
        off_f = -0.055 + 0.110 * np.sin(np.pi * s)
        # 长轴从左倾 ~50° 扫到右倾 ~50° + 前后俯仰（总摆角 > 95°）
        ax_r = -1.15 + 2.30 * s
        ax_u = 0.45 * np.cos(np.pi * s)
        roll = -1.40 + 2.80 * s
    elif task == "fig8":
        ph = 2.0 * np.pi * s
        off_r = 0.068 * np.sin(ph)
        off_u = 0.036 * np.sin(2.0 * ph) - 0.008
        off_f = 0.045 * np.cos(ph) - 0.010
        # 连续多轴大角度摆动（总摆角 > 80°）
        ax_r = 0.85 * np.sin(ph)
        ax_u = 0.60 * np.cos(ph)
        roll = 1.40 * np.sin(ph)
    elif task == "depth_line":
        off_r = -0.120 + 0.240 * s
        off_u = 0.044 - 0.068 * s + 0.016 * np.sin(2.0 * np.pi * s)
        # 深度大幅进退（Z 跨度 ~15 cm）
        off_f = -0.070 + 0.145 * np.sin(0.85 * np.pi * s)
        # 从前倾探入大幅扫转为后仰提拉（总摆角 > 95°）
        ax_r = -0.95 + 1.90 * s
        ax_u = 0.75 - 1.50 * s
        roll = -1.60 + 3.20 * s
    else:
        raise ValueError(f"Unknown task: {task}")

    if skill == "novice":
        # 新手抖动：生理性手部震颤 (3–6 Hz) + 过冲回撤 + 额外横向游离
        env = np.sin(np.pi * tau) ** 0.7
        off_r = off_r + env * (0.0085 * np.sin(2.0 * np.pi * 4.2 * tau) + 0.014 * np.sin(2.0 * np.pi * 2.1 * tau))
        off_u = off_u + env * (0.0065 * np.cos(2.0 * np.pi * 4.8 * tau) + 0.011 * np.sin(2.0 * np.pi * 1.7 * tau))
        off_f = off_f + env * (0.0080 * np.sin(2.0 * np.pi * 3.8 * tau) + 0.015 * np.sin(2.0 * np.pi * 2.4 * tau))
        stoch_p = _smoothed_noise(rng, n_frames, 3, sigma=0.0045, window=5)
        ax_r = ax_r + env * (0.18 * np.sin(2.0 * np.pi * 4.4 * tau + 0.4))
        ax_u = ax_u + env * (0.14 * np.cos(2.0 * np.pi * 3.9 * tau + 1.1))
        roll = roll + env * (0.26 * np.sin(2.0 * np.pi * 4.0 * tau))
        stoch_a = _smoothed_noise(rng, n_frames, 2, sigma=0.055, window=5)
    else:
        stoch_p = np.zeros((n_frames, 3), dtype=np.float64)
        stoch_a = np.zeros((n_frames, 2), dtype=np.float64)

    positions = np.zeros((n_frames, 3), dtype=np.float64)
    quats = np.zeros((n_frames, 4), dtype=np.float64)
    axes = np.zeros((n_frames, 3), dtype=np.float64)
    tips = np.zeros((n_frames, 3), dtype=np.float64)

    for i in range(n_frames):
        pos = (
            WORK_CENTER
            + off_r[i] * RIGHT
            + off_u[i] * UP
            + off_f[i] * FORWARD
            + stoch_p[i]
        )
        axis_vec = _normalize(
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            + (ax_r[i] + stoch_a[i, 0]) * RIGHT
            + (ax_u[i] + stoch_a[i, 1]) * np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        q = _quat_from_z_and_roll(axis_vec, float(roll[i]))
        ax_world = quat_to_axis(q)
        positions[i] = pos
        quats[i] = q
        axes[i] = ax_world
        tips[i] = pos + TIP_Z_M * ax_world

    return dict(
        spec=spec,
        positions=positions,
        quats=quats,
        axes=axes,
        tips=tips,
    )


def project_world_point(P: np.ndarray, cam_pos: np.ndarray) -> Tuple[float, float, float]:
    """将世界系三维点投影到左/右相机像素 (u, v) 与深度 z_cam（与 direct_ydown 一致）。"""
    d = np.asarray(P, dtype=np.float64) - cam_pos
    x = float(d @ RIGHT)
    y = float(-(d @ UP))
    z = float(d @ FORWARD)
    u = CX + F_PX * x / max(z, 1e-6)
    v = CY + F_PX * y / max(z, 1e-6)
    return u, v, z


def compute_tip_metrics_cm(tips_m: np.ndarray) -> Dict[str, float]:
    P = np.asarray(tips_m, dtype=np.float64) * 100.0
    step = np.linalg.norm(np.diff(P, axis=0), axis=1)
    v = np.diff(P, axis=0) / DT
    a = np.diff(v, axis=0) / DT
    j = np.diff(a, axis=0) / DT
    jerk_rms = float(np.sqrt(np.mean(np.sum(j**2, axis=1))))
    u_dir = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    turns = np.degrees(np.arccos(np.clip(np.sum(u_dir[:-1] * u_dir[1:], axis=1), -1.0, 1.0)))
    span = np.ptp(P, axis=0)
    return dict(
        path_length_cm=float(step.sum()),
        span_3d_cm=float(np.linalg.norm(span)),
        span_x_cm=float(span[0]),
        span_y_cm=float(span[1]),
        span_z_cm=float(span[2]),
        jerk_rms_cm_s3=jerk_rms,
        turn_mean_deg=float(np.mean(turns)),
        speed_mean_cm_s=float((step / DT).mean()),
    )


def verify_trajectories() -> Dict[str, Dict]:
    """严格核验 6 条 × 100 帧轨迹：双目投影边界、深度范围、离地高度、大摆角与熟手/新手区分度。"""
    results: Dict[str, Dict] = {}
    margin_x = 14.0
    margin_y = 14.0

    for spec in SEQUENCE_SPECS:
        seq = spec["seq"]
        tr = generate_sequence(spec)
        pos, axes, tips = tr["positions"], tr["axes"], tr["tips"]

        min_u, max_u = 1e9, -1e9
        min_v, max_v = 1e9, -1e9
        min_z_cam, max_z_cam = 1e9, -1e9
        min_world_z = 1e9
        max_axis_step_deg = 0.0

        for i in range(len(pos)):
            p_tip = pos[i] + (ROD_LENGTH_M / 2.0) * axes[i]
            p_base = pos[i] - (ROD_LENGTH_M / 2.0) * axes[i]
            min_world_z = min(min_world_z, float(p_tip[2]), float(p_base[2]))
            for cam_pos in (CAM_L_POS, CAM_R_POS):
                for pt in (p_tip, pos[i], p_base):
                    u, v, zc = project_world_point(pt, cam_pos)
                    min_u, max_u = min(min_u, u), max(max_u, u)
                    min_v, max_v = min(min_v, v), max(max_v, v)
                    min_z_cam, max_z_cam = min(min_z_cam, zc), max(max_z_cam, zc)
            if i > 0:
                ang = float(np.degrees(np.arccos(np.clip(axes[i] @ axes[i - 1], -1.0, 1.0))))
                max_axis_step_deg = max(max_axis_step_deg, ang)

        dots = np.clip(axes @ axes.T, -1.0, 1.0)
        axis_sweep_deg = float(np.degrees(np.arccos(dots.min())))

        assert margin_x <= min_u and max_u <= RES_W - margin_x, (
            f"{seq}: horizontal projection out of bounds [{min_u:.1f}, {max_u:.1f}]"
        )
        assert margin_y <= min_v and max_v <= RES_H - margin_y, (
            f"{seq}: vertical projection out of bounds [{min_v:.1f}, {max_v:.1f}]"
        )
        assert 0.28 <= min_z_cam and max_z_cam <= 0.62, (
            f"{seq}: camera Z out of bounds [{min_z_cam:.3f}, {max_z_cam:.3f}]"
        )
        assert min_world_z >= 0.015, f"{seq}: rod too close to ground plane z={min_world_z:.4f}"
        assert axis_sweep_deg >= 75.0, f"{seq}: axis sweep {axis_sweep_deg:.1f}° < 75°"

        tm = compute_tip_metrics_cm(tips)
        if spec["skill"] == "expert":
            assert 18.0 <= tm["path_length_cm"] <= 68.0, (
                f"{seq}: expert path length {tm['path_length_cm']:.2f} cm outside [18, 68]"
            )
            assert tm["span_3d_cm"] >= 15.0, f"{seq}: expert 3D span {tm['span_3d_cm']:.2f} cm < 15"

        results[seq] = dict(
            spec=spec,
            **tm,
            axis_sweep_deg=round(axis_sweep_deg, 1),
            u_range=[round(min_u, 1), round(max_u, 1)],
            v_range=[round(min_v, 1), round(max_v, 1)],
            z_cam_range_m=[round(min_z_cam, 3), round(max_z_cam, 3)],
            min_world_z_m=round(min_world_z, 4),
            max_axis_step_deg=round(max_axis_step_deg, 2),
        )

    # 校验三组配对中，每组新手都在路径长度、jerk RMS、平均转角上严格大于熟手
    pairs = [("seq_00", "seq_03"), ("seq_01", "seq_04"), ("seq_02", "seq_05")]
    for exp_seq, nov_seq in pairs:
        e, n = results[exp_seq], results[nov_seq]
        assert n["path_length_cm"] > e["path_length_cm"], f"{nov_seq} path <= {exp_seq}"
        assert n["jerk_rms_cm_s3"] > e["jerk_rms_cm_s3"], f"{nov_seq} jerk <= {exp_seq}"
        assert n["turn_mean_deg"] > e["turn_mean_deg"], f"{nov_seq} turn <= {exp_seq}"

    return results


def render_preview_plots(preview_dir: Path, summary: Dict[str, Dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preview_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 4.8))
    pairs = [("seq_00", "seq_03", "Arc"), ("seq_01", "seq_04", "Figure-8"), ("seq_02", "seq_05", "Depth Line")]

    for idx, (exp_seq, nov_seq, title) in enumerate(pairs, 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        e_tr = generate_sequence(next(s for s in SEQUENCE_SPECS if s["seq"] == exp_seq))
        n_tr = generate_sequence(next(s for s in SEQUENCE_SPECS if s["seq"] == nov_seq))
        et = e_tr["tips"] * 100.0
        nt = n_tr["tips"] * 100.0
        ax.plot(et[:, 0], et[:, 1], et[:, 2], color="#1f77b4", lw=2.4,
                label=f"{exp_seq} expert ({summary[exp_seq]['path_length_cm']:.1f} cm)")
        ax.plot(nt[:, 0], nt[:, 1], nt[:, 2], color="#d62728", lw=1.2, alpha=0.85,
                label=f"{nov_seq} novice ({summary[nov_seq]['path_length_cm']:.1f} cm)")
        ax.set_title(f"{title}: Expert vs Novice", fontsize=11)
        ax.set_xlabel("X (cm)"); ax.set_ylabel("Y (cm)"); ax.set_zlabel("Z (cm)")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)

    fig.suptitle("v6 Parameterized Trajectories (6 x 100 frames, 30 fps)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(preview_dir / "v6_trajectories_3d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2D stereo projection sanity figure
    fig2, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for side, cam_pos, ax2 in (("Left", CAM_L_POS, axs[0]), ("Right", CAM_R_POS, axs[1])):
        for spec in SEQUENCE_SPECS:
            tr = generate_sequence(spec)
            uv_tip = np.array([project_world_point(p, cam_pos)[:2] for p in tr["tips"]])
            ls = "-" if spec["skill"] == "expert" else "--"
            lw = 2.0 if spec["skill"] == "expert" else 1.0
            ax2.plot(uv_tip[:, 0], uv_tip[:, 1], ls, lw=lw, label=f"{spec['seq']} ({spec['skill']})")
        ax2.set_xlim(0, RES_W); ax2.set_ylim(RES_H, 0)
        ax2.axvline(18, color="gray", ls=":", lw=0.8); ax2.axvline(RES_W - 18, color="gray", ls=":", lw=0.8)
        ax2.axhline(18, color="gray", ls=":", lw=0.8); ax2.axhline(RES_H - 18, color="gray", ls=":", lw=0.8)
        ax2.set_title(f"{side} Camera Tip Projection (320x240)")
        ax2.set_xlabel("u (px)"); ax2.set_ylabel("v (px)")
        ax2.grid(alpha=0.25)
    axs[1].legend(fontsize=7.5, loc="lower right")
    fig2.tight_layout()
    fig2.savefig(preview_dir / "v6_stereo_projection_check.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)


def build_meta(splits: Dict[str, str]) -> Dict:
    return {
        "res": [RES_W, RES_H],
        "fov": FOV,
        "f": F_PX,
        "B": B_M,
        "thresh": THRESH,
        "camL_pos": CAM_L_POS.tolist(),
        "camR_pos": CAM_R_POS.tolist(),
        "forward": FORWARD.tolist(),
        "right": RIGHT.tolist(),
        "up": UP.tolist(),
        "instrument": {
            "obj": "assets/instrument_needle_driver.obj",
            "length_m": round(ROD_LENGTH_M, 4),
            "type": "dVRK_Large_Needle_Driver_420006",
        },
        "n_frames": N_FRAMES,
        "fps": FPS,
        "split": splits,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="运行 600 帧数学/可视性校验")
    ap.add_argument("--preview-dir", default="", help="保存 3D 轨迹和双目投影检查图")
    args = ap.parse_args()

    summary = verify_trajectories()
    print("== v6 轨迹校验通过（6 序列 × 100 帧）==")
    for seq, r in summary.items():
        sp = r["spec"]
        print(
            f"  {seq} [{sp['task']:10s} | {sp['skill']:6s}]: "
            f"路径 {r['path_length_cm']:5.2f} cm | 跨度 {r['span_3d_cm']:5.2f} cm | "
            f"jerk {r['jerk_rms_cm_s3']:6.1f} | 转角 {r['turn_mean_deg']:5.1f}° | "
            f"u={r['u_range']} v={r['v_range']} Z={r['z_cam_range_m']}"
        )

    if args.preview_dir:
        pdir = Path(args.preview_dir)
        render_preview_plots(pdir, summary)
        with open(pdir / "v6_trajectories_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"预览图已输出到 {pdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
