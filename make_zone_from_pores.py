import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path(r"D:\cvat\datasets_external\acne_wrinkles\Acne Wrinkles Segmentation")
OUT = Path(r"D:\cvat\datasets_external\inspect_pores_zones")
OUT.mkdir(parents=True, exist_ok=True)

split = "train"
data = json.loads((BASE / split / "_annotations.coco.json").read_text(encoding="utf-8"))
cats = {c["id"]: c["name"] for c in data["categories"]}
imgs = {im["id"]: im for im in data["images"]}
by_img = {}
for a in data["annotations"]:
    if cats[a["category_id"]] == "pore":
        by_img.setdefault(a["image_id"], []).append(a)

results = []
for img_id, anns in by_img.items():
    im_info = imgs[img_id]
    w, h = im_info["width"], im_info["height"]
    binary = np.zeros((h, w), np.uint8)
    for a in anns:
        for poly in a.get("segmentation", []):
            if isinstance(poly, list) and len(poly) >= 6:
                pts = np.array(poly, np.float32).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(binary, [pts], 255)
    density = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (0, 0), sigmaX=18, sigmaY=18)
    zone = (density > 0.045).astype(np.uint8) * 255
    zone = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(zone, 8)
    clean = np.zeros_like(zone)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 600:
            clean[lab == i] = 255
    frac = float((clean > 0).mean())
    results.append((img_id, frac, len(anns)))

results.sort(key=lambda x: x[1], reverse=True)
print("pore images:", len(results))
fr = np.array([r[1] for r in results])
print("zone frac: min %.4f p25 %.4f median %.4f p75 %.4f max %.4f" % (fr.min(), np.percentile(fr, 25), np.median(fr), np.percentile(fr, 75), fr.max()))

for k, (img_id, frac, n_anns) in enumerate(results[:8]):
    im_info = imgs[img_id]
    img = cv2.imread(str(BASE / split / im_info["file_name"]))
    anns = by_img[img_id]
    binary = np.zeros((im_info["height"], im_info["width"]), np.uint8)
    for a in anns:
        for poly in a.get("segmentation", []):
            if isinstance(poly, list) and len(poly) >= 6:
                pts = np.array(poly, np.float32).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(binary, [pts], 255)
    density = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (0, 0), sigmaX=18, sigmaY=18)
    zone = (density > 0.045).astype(np.uint8) * 255
    zone = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    vis = img.copy()
    red = np.zeros_like(img); red[:, :, 2] = 255
    m = zone > 0
    vis[m] = (0.55 * vis[m] + 0.45 * red[m]).astype(np.uint8)
    cv2.imwrite(str(OUT / f"zone_{k}_frac{frac:.3f}_n{n_anns}.jpg"), vis)
    cv2.imwrite(str(OUT / f"zone_mask_{k}.png"), zone)

print("saved to", OUT)
