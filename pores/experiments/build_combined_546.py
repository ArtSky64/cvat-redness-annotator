import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from cvat_sdk import Client
from cvat_sdk.core.client import PasswordCredentials

ROOT = Path(r"D:\cvat")
EXPORT = ROOT / "job546_export"
OUT = ROOT / "dataset_pores_combined"
CLEAN = ROOT / "dataset_pores_547_clean"
PREV = ROOT / "job546_export_preview"


def rle_to_mask(counts, h, w):
    m = np.zeros(h * w, dtype=np.uint8)
    idx = 0
    val = 0
    for c in counts:
        if val == 1:
            m[idx: idx + c] = 1
        idx += c
        val = 1 - val
    return m.reshape((h, w), order="F")


load_dotenv(ROOT / ".env")
with Client(os.getenv("CVAT_URL"), check_server_version=False) as client:
    client.login(PasswordCredentials(os.getenv("CVAT_USERNAME"), os.getenv("CVAT_PASSWORD")))
    job = client.jobs.retrieve(546)
    fi = job.get_frames_info()

# The 50 frames auto-annotated and then corrected in CVAT (frame 0 was pre-existing).
targets = [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14] + list(range(18, 56))
print("target frames:", len(targets))

coco = json.loads(next((EXPORT / "annotations").glob("*.json")).read_text(encoding="utf-8"))
cats = {c["id"]: c["name"] for c in coco["categories"]}
pores_cat = next(cid for cid, name in cats.items() if name == "pores_texture")
imgs_by_name = {im["file_name"]: im for im in coco["images"]}
anns_by_img = {}
for a in coco["annotations"]:
    if a["category_id"] == pores_cat:
        anns_by_img.setdefault(a["image_id"], []).append(a)

if OUT.exists():
    shutil.rmtree(OUT)
for split in ["train", "val"]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "masks" / split).mkdir(parents=True, exist_ok=True)
PREV.mkdir(exist_ok=True)

with_mask = 0
empty = 0
for fid in targets:
    name = fi[fid].name
    im = imgs_by_name.get(name)
    if im is None:
        print("MISSING in COCO:", fid, name)
        continue
    src = EXPORT / "images" / "default" / name
    dst_img = OUT / "images" / "train" / f"job546_f{fid:04d}.jpg"
    shutil.copy2(src, dst_img)

    h, w = im["height"], im["width"]
    mask = np.zeros((h, w), dtype=np.uint8)
    for a in anns_by_img.get(im["id"], []):
        seg = a["segmentation"]
        if isinstance(seg, dict) and "counts" in seg:
            hh, ww = seg.get("size", [h, w])
            mask |= rle_to_mask(seg["counts"], hh, ww)

    if mask.any():
        with_mask += 1
    else:
        empty += 1
    cv2.imwrite(str(OUT / "masks" / "train" / f"job546_f{fid:04d}.png"), mask * 255)

    img = cv2.imread(str(src))
    vis = img.copy()
    m = mask > 0
    if m.any():
        vis[m] = (0.5 * vis[m] + 0.5 * np.array([255, 120, 0])).astype(np.uint8)
    cv2.imwrite(str(PREV / f"job546_f{fid:04d}.jpg"), vis)

print(f"546 frames: {len(targets)} | with_mask={with_mask} | empty={empty}")


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


for split in ["train", "val"]:
    for p in sorted((CLEAN / "images" / split).glob("*.jpg")):
        link_or_copy(p, OUT / "images" / split / p.name)
        link_or_copy(CLEAN / "masks" / split / (p.stem + ".png"), OUT / "masks" / split / (p.stem + ".png"))

for split in ["train", "val"]:
    n_img = len(list((OUT / "images" / split).glob("*.jpg")))
    n_mask = len(list((OUT / "masks" / split).glob("*.png")))
    print(split, "images", n_img, "masks", n_mask)
print("done:", OUT)
