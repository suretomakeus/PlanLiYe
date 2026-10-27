"""
朝向恢复（v4 修正版）
- 修复：元组赋值 bug
- 升级：反投影平面用 2D 直线的 方向+位置(质心)，精确约束
"""
import numpy as np, json, os, glob
from PIL import Image
from scipy import ndimage

base = os.path.expanduser("~/projects/PlanLiYe/experiments/dataset_v4")
meta = json.load(open(f"{base}/meta.json"))

f, B = meta["f"], meta["B"]
res_w, res_h = meta["res"]
cx, cy = res_w / 2, res_h / 2
R = np.array(meta["right"])        # 相机右方向（平行配置，两相机相同）
U = np.array(meta["up"])           # 相机上方向
F = np.array(meta["forward"])      # 光轴（两相机相同）
THRESH = meta["thresh"]

bgL = np.array(Image.open(f"{base}/bg_left.png").convert("RGB")).astype(np.int16)
bgR = np.array(Image.open(f"{base}/bg_right.png").convert("RGB")).astype(np.int16)

def silhouette(img, bg, thresh):
    diff = np.abs(img - bg).sum(axis=2)
    mask = diff > thresh
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return labels == (np.argmax(sizes) + 1)

def line2d(mask):
    """轮廓的 2D 直线：方向 (a,b)（像素系，v 向下）+ 位置 (u0,v0)（质心）"""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], axis=1).astype(float)
    pts_c = pts - pts.mean(axis=0)
    cov = pts_c.T @ pts_c
    w, V = np.linalg.eigh(cov)
    d = V[:, -1]                  # PCA 主轴方向
    c = pts.mean(axis=0)          # 位置 = 掩码质心
    return d, c

def backproj_plane(d2, c2):
    """2D 直线 → 过相机光心的 3D 平面法向量（世界系）"""
    a, b = d2
    u0, v0 = c2
    a_x, a_y = a, -b                          # 转成 y 向上
    p, q = (u0 - cx) / f, (cy - v0) / f       # 归一化
    n_cam = np.array([a_y, -a_x, a_x * q - a_y * p])
    n_world = R * n_cam[0] + U * n_cam[1] + F * n_cam[2]
    nn = np.linalg.norm(n_world)
    if nn < 1e-9:
        return None
    return n_world / nn

def quat_rotate(q, v):
    """Genesis 四元数顺序为 (w, x, y, z)，w 在首位（genesis/utils/geom.py:210）"""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    w, qv = q[0], q[1:]
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))

def quat_long_axis(q):
    return quat_rotate(q, np.array([0.0, 0.0, 1.0]))   # 盒子长轴 = 局部 z

frames = sorted(glob.glob(f"{base}/left/frame_*.png"))
errs, skipped = [], 0
for fp in frames:
    i = int(os.path.basename(fp)[6:10])
    imgL = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
    imgR = np.array(Image.open(f"{base}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)

    maskL = silhouette(imgL, bgL, THRESH)
    maskR = silhouette(imgR, bgR, THRESH)
    if maskL is None or maskR is None:
        skipped += 1
        print(f"frame {i:02d}: 未检测到，跳过")
        continue

    dL, cL = line2d(maskL)
    dR, cR = line2d(maskR)
    nL = backproj_plane(dL, cL)
    nR = backproj_plane(dR, cR)
    if nL is None or nR is None:
        skipped += 1
        continue

    d_est = np.cross(nL, nR)
    if np.linalg.norm(d_est) < 1e-8:
        skipped += 1
        print(f"frame {i:02d}: 两平面近平行（长轴几乎指向相机），跳过")
        continue
    d_est = d_est / np.linalg.norm(d_est)

    q_true = np.array(json.load(open(f"{base}/frame_{i:04d}.json"))["instr1"]["quat"])
    d_true = quat_long_axis(q_true)
    err = np.degrees(np.arccos(np.clip(abs(np.dot(d_est, d_true)), -1, 1)))
    errs.append(err)
    if i % 10 == 0:
        print(f"frame {i:02d}: 朝向误差 = {err:5.1f} deg")

errs = np.array(errs)
print(f"\n== 总结：{len(errs)} 帧 | 平均朝向误差 {errs.mean():.1f} deg | "
      f"最大 {errs.max():.1f} deg | 跳过 {skipped} 帧 ==")