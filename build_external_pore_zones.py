import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

BASE = Path(r"D:\cvat\datasets_external\acne_wrinkles\Acne Wrinkles Segmentation")
OUT = Path(r"D:\cvat\external_pore_zones")

items = []
for split in ["train", "valid", "test"]:
    data = json.loads((BASE / split / "_annotations.coco.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {im["id"]: im for im in data["images"]}
    by_img = defaultdict(list)
    for a in data["annotations"]:
        if cats[a["category_id"]] == "pore":
            by_img[a["image_id"]].append(a)
    for img_id, anns in by_img.items():
        items.append((split, imgs[img_id], anns))

items.sort(key=lambda x: x[1]["file_name"])
n_val = max(20, int(round(len(items) * 0.1)))
val_items = items[:n_val]
train_items = items[n_val:]
print("pore images total:", len(items), "train:", len(train_items), "val:", len(val_items))

if OUT.exists():
    shutil.rmtree(OUT)


def make_zone(anns, w, h):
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
    return clean


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def populate(subset, split):
    (OUT / "masks" / split).mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped = 0
    for src_split, im, anns in subset:
        zone = make_zone(anns, im["width"], im["height"])
        if not zone.any():
            skipped += 1
            continue
        name = f"{src_split}_{im['file_name']}"
        stem = Path(name).stem
        src = BASE / src_split / im["file_name"]
        link(src, OUT / "images" / split / name)
        cv2.imwrite(str(OUT / "masks" / split / (stem + ".png")), zone)
        kept += 1
    print(split, "kept:", kept, "skipped(empty):", skipped)


populate(train_items, "train")
populate(val_items, "val")

for split in ["train", "val"]:
    n_img = len(list((OUT / "images" / split).glob("*.jpg")))
    n_mask = len(list((OUT / "masks" / split).glob("*.png")))
    print(split, "images", n_img, "masks", n_mask)
print("done:", OUT)
