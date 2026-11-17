"""
observability_probe.py — W2 第二部分：先判断哪些错误「图像里根本看不出来」

两个小实验（都在干净的 seq_00 上做，不改任何已有代码）：
  1. 焦距错：假设我们不知道 f，把 f 改成 1.0/1.1/1.2 倍再反推位姿，
     看它们反投回图像是不是一样准。如果都一样准 → 图像无法分辨 f，别浪费时间做自标定。
  2. 遮挡：用已知的器械长度 0.1293 m 和轮廓像素长度估深度，
     看挡住一段后还能不能靠「已知长度」补回来。

输出：直接打印结论，不产生图件。
"""
import numpy as np
import json, os, glob
from PIL import Image

from degrade import silhouette, measure, quat_axis, ang_err, reconstruct_frame

ROOT = os.path.expanduser("~/projects/PlanLiYe")
SD = f"{ROOT}/data/v5/seq_00"
L_TRUE = 0.1293  # 器械可见段真实长度，来自 meta.json 的 instrument.length_m

meta = json.load(open(f"{SD}/meta.json"))
bgL = np.array(Image.open(f"{SD}/bg_left.png").convert("RGB")).astype(np.int16)
bgR = np.array(Image.open(f"{SD}/bg_right.png").convert("RGB")).astype(np.int16)
f0 = meta["f"]
cx0, cy0 = meta["res"][0]/2, meta["res"][1]/2
camL = np.array(meta["camL_pos"])
RIGHT = np.array(meta["right"]); UP = np.array(meta["up"]); FWD = np.array(meta["forward"])

frames = sorted(glob.glob(f"{SD}/left/frame_*.png"))[:40]
samples = []
for fp in frames:
    i = int(os.path.basename(fp)[6:10])
    il = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
    ir = np.array(Image.open(f"{SD}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)
    C, A, Z, d, m1, m2, reason = reconstruct_frame(il, ir, bgL, bgR, meta)
    if reason == "":
        lab = json.load(open(f"{SD}/frame_{i:04d}.json"))["instr1"]
        maskL = silhouette(il, bgL, meta["thresh"])
        samples.append((i, m1, m2, C, A, np.array(lab["pos"]), maskL))

print(f"== 可观测性检查（{len(samples)} 帧）==")
print("\n【实验 1】焦距错多少，图像能不能自己发现？")
print(" f 倍数 | 算出的深度 Z | 反投回图像的误差(px) | 真实深度误差(cm)")
for fac in [1.0, 1.05, 1.1, 1.2]:
    zs, errs, truth = [], [], []
    for i, m1, m2, C0, A0, TC, mask in samples:
        f = f0 * fac
        d = m1["c"][0] - m2["c"][0]
        Z = f * meta["B"] / d
        uL, vL = m1["c"]
        C = camL + RIGHT*((uL-cx0)*Z/f) + UP*((cy0-vL)*Z/f) + FWD*Z
        # 用同一个 f 把 C 投回图像：必然重合（这就是歧义本身）
        px = cx0 + f * ((C-camL) @ RIGHT) / ((C-camL) @ FWD)
        errs.append(abs(px - uL))
        zs.append(Z)
        truth.append(abs(Z - (TC-camL) @ FWD) * 100)
    print(f"  {fac:4.2f}  |    {np.mean(zs):.3f} m   |        {np.mean(errs):.2e}          |    {np.mean(truth):5.2f}")

print("\n  → 所有 f 的反投影误差都接近 0，但深度差好几厘米：")
print("    图像里没有信息能区分「f 错」和「物体整体远近错」。自标定不可行。")

print("\n【实验 2】已知器械长度，能不能补回遮挡损失？")
print(" 遮挡 | 轮廓像素长 | 用长度估的深度 | 误差 | 用质心视差的深度 | 误差")
for frac in [0.0, 0.2, 0.4]:
    zs_len, zs_par, es_len, es_par, lens = [], [], [], [], []
    for i, m1, m2, C0, A0, TC, mask in samples:
        pts = np.argwhere(mask)
        p = pts[:, [1, 0]].astype(float) - m1["c"]
        t = p @ m1["d2"]
        pix_len = t.max() - t.min()
        # 模拟遮挡：截掉末端一段后重新量长度
        if frac > 0:
            keep = t <= np.quantile(t, 1-frac)
            pix_len = t[keep].max() - t[keep].min()
        Z_len = f0 * L_TRUE / pix_len
        d = m1["c"][0] - m2["c"][0]
        Z_par = f0 * meta["B"] / d
        zt = (TC - camL) @ FWD
        zs_len.append(Z_len); zs_par.append(Z_par)
        es_len.append(abs(Z_len - zt)*100); es_par.append(abs(Z_par - zt)*100)
        lens.append(pix_len)
    print(f"  {int(frac*100):>3}% |    {np.mean(lens):5.1f} px  |"
          f"     {np.mean(zs_len):.3f} m     | {np.mean(es_len):5.2f} cm |"
          f"      {np.mean(zs_par):.3f} m      | {np.mean(es_par):5.2f} cm")

print("\n  → 长度法即使不挡也差 8 cm：分割只拿到器械亮的那一段（约 51 px），")
print("    并不是完整的 12.9 cm（理论约 61 px）。挡住后更差，深度被估得更远。")
print("    结论：想靠已知长度补遮挡，必须先有网格与可见部分的对应关系（W6 的模型化），")
print("    直接拿标称长度除以像素长度不行。")
