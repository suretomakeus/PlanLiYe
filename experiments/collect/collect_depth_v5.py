"""
collect_depth_v5.py — 给 data/v5 补真值深度 + 分割

为什么需要：WAPR / FoundationPose 都要一张深度图。v5 采集时只存了 RGB，
所以这里用**完全相同**的运动序列重渲一遍，只多存 depth 和 seg。

关键点：
  - 运动生成代码逐行复制自 collect_data_v5.py，不改任何数值；
  - 每一帧都会和 data/v5 里已有的真值 json 对比位置/四元数，
    对不上就立刻报错（防止悄悄生成了另一套数据）；
  - 深度单位是米（已实测：物体 ~0.24 m，背景 = far = 20 m）；
  - seg 里器械的索引是 instr.idx（实测 = 1），存成 uint8 的 0/1 掩码。

产出：data/v5_depth/seq_XX/{depth_left,depth_right,seg_left,seg_right}/frame_XXXX.npz
      data/v5_depth/meta.json

用法：
  python collect_depth_v5.py --seq seq_00     # 先跑一条核对
  python collect_depth_v5.py --all            # 全 600 帧
"""
import argparse
import json
import os

import genesis as gs
import numpy as np

# ---------------- 相机参数（与 collect_data_v5.py 完全一致） ----------------
RES_W, RES_H, FOV = 320, 240, 60
f = (RES_H / 2) / np.tan(np.radians(FOV / 2))
B = 0.06
THRESH = 30
LOOK_DIST = 0.8

CAM_CENTER = np.array([0.0, -0.6, 0.35])
FORWARD = np.array([0.0, 0.7, -0.5]); FORWARD /= np.linalg.norm(FORWARD)
RIGHT = np.cross(FORWARD, np.array([0.0, 0.0, 1.0])); RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FORWARD)
camL_pos = CAM_CENTER - RIGHT * B / 2
camR_pos = CAM_CENTER + RIGHT * B / 2

# ---------------- 序列参数（与 collect_data_v5.py 完全一致） ----------------
N_SEQ = 6
N_FRAMES = 100
MESH = os.path.expanduser("~/projects/PlanLiYe/assets/instrument_needle_driver.obj")
DATA_ROOT = os.path.expanduser("~/projects/PlanLiYe/data/v5")
OUT_ROOT = os.path.expanduser("~/projects/PlanLiYe/data/v5_depth")


def instrument_mask(seg, instr_idx, n_px):
    """从分割图里取器械掩码。

    实测（Genesis 1.4.4）：seg 里 0 = 没打中任何面，实体值是 (实体 idx + 1)。
    所以器械是 instr_idx + 1；为了不写死这个规律，先按它取，再自检：
    器械占画面应该远小于 10%，否则退回"取最小的一团非零区域"。
    """
    seg = np.asarray(seg)
    cand = (seg == int(instr_idx) + 1)
    if 50 < int(cand.sum()) < 0.1 * n_px:
        return cand.astype(np.uint8), f"idx+1({int(instr_idx)+1})"

    vals, cnts = np.unique(seg[seg > 0], return_counts=True)
    order = np.argsort(cnts)
    for v in vals[order]:
        m = seg == v
        if 50 < int(m.sum()) < 0.1 * n_px:
            return m.astype(np.uint8), f"最小团(seg={int(v)})"
    raise RuntimeError(f"分割图里找不到器械掩码，seg 取值 {dict(zip(vals.tolist(), cnts.tolist()))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=None, help="只跑一条序列，如 seq_00")
    ap.add_argument("--all", action="store_true", help="跑全部 6 条")
    args = ap.parse_args()
    if not args.all and not args.seq:
        ap.error("要么 --seq seq_00，要么 --all")

    gs.init(backend=gs.cpu, seed=42)
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    instr = scene.add_entity(
        gs.morphs.Mesh(file=MESH, pos=(10.0, 10.0, 10.0), euler=(0, 0, 0), fixed=True),
        surface=gs.surfaces.Default(color=(0.95, 0.95, 0.95)),
    )
    cam_left = scene.add_camera(pos=tuple(camL_pos), lookat=tuple(camL_pos + FORWARD * LOOK_DIST),
                                res=(RES_W, RES_H), fov=FOV)
    cam_right = scene.add_camera(pos=tuple(camR_pos), lookat=tuple(camR_pos + FORWARD * LOOK_DIST),
                                 res=(RES_W, RES_H), fov=FOV)
    scene.build()
    scene.step()

    os.makedirs(OUT_ROOT, exist_ok=True)
    meta = {
        "res": [RES_W, RES_H], "f": float(f), "fov": FOV,
        "near": float(cam_left.near), "far": float(cam_left.far),
        "depth_unit": "m", "depth_invalid_value": float(cam_left.far),
        "seg_index_instrument": int(instr.idx),
        "source_rgb": DATA_ROOT,
        "note": "深度/分割由 Genesis 重渲，运动序列与 collect_data_v5.py 完全一致，逐帧核对真值",
    }

    seqs = [args.seq] if args.seq else [f"seq_{s:02d}" for s in range(N_SEQ)]
    for seq in seqs:
        s = int(seq.split("_")[1])
        out_dir = f"{OUT_ROOT}/{seq}"
        for sub in ("depth_left", "depth_right", "seg_left", "seg_right"):
            os.makedirs(f"{out_dir}/{sub}", exist_ok=True)

        # ======== 以下运动生成与 collect_data_v5.py 逐行一致 ========
        rng = np.random.default_rng(1000 + s)
        pos = np.array([0.0, -0.20, 0.15]) + rng.uniform(-0.02, 0.02, 3)
        axis = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.15, 0.15), 1.0])
        axis /= np.linalg.norm(axis)
        z = np.array([0.0, 0.0, 1.0])
        v = np.cross(z, axis); c = float(z @ axis); s_ = np.linalg.norm(v)
        if s_ < 1e-9:
            quat = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            v /= s_
            ang = np.arctan2(s_, c)
            quat = np.concatenate([[np.cos(ang / 2)], v * np.sin(ang / 2)])
        d_ang = np.array([0.0, 0.0, 0.0])
        vel = rng.uniform(-2e-4, 2e-4, 3)
        # ======== 复制结束 ========

        max_dp = max_dq = 0.0
        mask_rule = None
        for i in range(N_FRAMES):
            d_ang = 0.85 * d_ang + rng.normal(0, 0.012, 3)
            w = np.concatenate([[0.0], d_ang])
            qd = quat + 0.5 * np.array([
                -w[1]*quat[1] - w[2]*quat[2] - w[3]*quat[3],
                 w[0]*quat[1] + w[2]*quat[3] - w[3]*quat[2],
                 w[0]*quat[2] - w[1]*quat[3] + w[3]*quat[1],
                 w[0]*quat[3] + w[1]*quat[2] - w[2]*quat[1],
            ]) * 1.0
            quat = qd / np.linalg.norm(qd)

            vel = 0.9 * vel + rng.normal(0, 1e-4, 3)
            pos = pos + vel
            pos = np.clip(pos, [-0.03, -0.23, 0.12], [0.03, -0.17, 0.18])

            instr.set_pos(pos)
            instr.set_quat(quat)
            scene.step()

            # 核对：和已存的 RGB 数据必须是同一帧
            gt = json.load(open(f"{DATA_ROOT}/{seq}/frame_{i:04d}.json"))["instr1"]
            dp = np.abs(np.array(gt["pos"]) - pos).max()
            dq = np.abs(np.array(gt["quat"]) - quat).max()
            max_dp, max_dq = max(max_dp, dp), max(max_dq, dq)
            if dp > 1e-5 or dq > 1e-5:
                raise RuntimeError(f"{seq} 帧 {i} 与 v5 真值不一致：dp={dp:.2e} dq={dq:.2e}")

            for side, cam in (("left", cam_left), ("right", cam_right)):
                _, depth, seg, _ = cam.render(rgb=False, depth=True, segmentation=True)
                np.savez_compressed(
                    f"{out_dir}/depth_{side}/frame_{i:04d}.npz",
                    depth=np.asarray(depth, dtype=np.float32),
                )
                mask, rule = instrument_mask(seg, instr.idx, RES_W * RES_H)
                mask_rule = rule
                np.savez_compressed(
                    f"{out_dir}/seg_{side}/frame_{i:04d}.npz",
                    mask=mask,
                )

        meta[f"{seq}_max_pos_diff"] = float(max_dp)
        meta[f"{seq}_max_quat_diff"] = float(max_dq)
        print(f"[{seq}] {N_FRAMES} 帧完成；掩码取法 {mask_rule}；与 v5 真值最大偏差 "
              f"pos {max_dp:.2e} m / quat {max_dq:.2e}", flush=True)

    json.dump(meta, open(f"{OUT_ROOT}/meta.json", "w"), indent=2)
    print(f"\n完成：{OUT_ROOT}")


if __name__ == "__main__":
    main()
