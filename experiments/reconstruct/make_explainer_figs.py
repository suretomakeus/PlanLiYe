"""make_explainer_figs.py — 生成讲解文档用的示意图（mask 放大 / 单帧叠加）"""
import numpy as np, json, os
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.expanduser("~/projects/PlanLiYe")
base = f"{ROOT}/data/v5/seq_00"
meta = json.load(open(f"{base}/meta.json")); TH = meta["thresh"]
img = np.array(Image.open(f"{base}/left/frame_0000.png").convert("RGB")).astype(np.int16)
bg = np.array(Image.open(f"{base}/bg_left.png").convert("RGB")).astype(np.int16)
diff = np.abs(img - bg).sum(axis=2)
lab, n = ndimage.label(diff > TH)
sizes = ndimage.sum(diff > TH, lab, range(1, n + 1))
mask = lab == (np.argmax(sizes) + 1)
ys, xs = np.nonzero(mask)
pad = 8
y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])

crop = img[y0:y1, x0:x1].astype(np.uint8)
mcrop = mask[y0:y1, x0:x1]

fig, axs = plt.subplots(1, 2, figsize=(7, 4.2))
axs[0].imshow(crop, interpolation="nearest")
axs[0].set_title(f"RGB crop ({x1-x0}x{y1-y0} px)", fontsize=10)
axs[1].imshow(mcrop, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
axs[1].set_title(f"mask: {int(mask.sum())} px", fontsize=10)
for a in axs:
    a.set_xticks([]); a.set_yticks([])
    a.add_patch(Rectangle((-0.5, -0.5), x1-x0, y1-y0, fill=False, ec="tab:red", lw=1))
fig.suptitle("v5 seq_00 frame_0000  left camera", fontsize=11)
fig.tight_layout()
fig.savefig(f"{ROOT}/experiments/outputs/explainer_mask_demo.png", dpi=160)
print("saved", f"{ROOT}/experiments/outputs/explainer_mask_demo.png")

# 叠加图：原图上把 mask 描红
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.imshow(img.astype(np.uint8), interpolation="nearest")
ax.contour(mask, colors="tab:red", linewidths=0.8)
ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("instrument silhouette in the full frame", fontsize=9)
fig.tight_layout()
fig.savefig(f"{ROOT}/experiments/outputs/explainer_mask_overlay.png", dpi=160)
print("saved overlay")
