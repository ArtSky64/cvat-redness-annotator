import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

BASE = Path(r"D:\cvat\datasets_external\acne_wrinkles\Acne Wrinkles Segmentation")
OUT = Path(r"D:\cvat\datasets_external\inspect_pores")
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "Skin-Conditions": (255, 255, 0),
    "acne": (255, 0, 0),
    "pore": (0, 255, 0),
    "wrinkles": (0, 128, 255),
}


def polys(seg):
    if isinstance(seg, list):
        return [p for p in seg if isinstance(p, list) and len(p) >= 6]
    return []


def draw_anns(img_path, anns, cats, out_path, crop_box=None):
    im = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(im, "RGBA")
    for a in anns:
        name = cats[a["category_id"]]
        color = COLORS.get(name, (255, 0, 255))
        for poly in polys(a.get("segmentation")):
            pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
            if len(pts) >= 3:
                dr.polygon(pts, outline=color + (255,), fill=color + (60,))
    if crop_box:
        im = im.crop(crop_box)
    im.save(out_path, quality=88)


for split in ["train", "valid", "test"]:
    jp = BASE / split / "_annotations.coco.json"
    data = json.loads(jp.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {im["id"]: im for im in data["images"]}
    print(f"=== {split} ===")
    print("images", len(imgs), "annotations", len(data["annotations"]), "categories", list(cats.values()))
    cnt = Counter(cats[a["category_id"]] for a in data["annotations"])
    print("ann per cat", dict(cnt))
    imgs_per_cat = defaultdict(set)
    for a in data["annotations"]:
        imgs_per_cat[cats[a["category_id"]]].add(a["image_id"])
    print("images per cat", {k: len(v) for k, v in imgs_per_cat.items()})

    by_img = defaultdict(list)
    for a in data["annotations"]:
        by_img[a["image_id"]].append(a)

    pore_anns = [a for a in data["annotations"] if cats[a["category_id"]] == "pore"]
    if pore_anns:
        fracs, bbox_fracs, n_polys = [], [], []
        for a in pore_anns:
            im = imgs[a["image_id"]]
            fracs.append(a["area"] / (im["width"] * im["height"]))
            x, y, w, h = a["bbox"]
            bbox_fracs.append((w * h) / (im["width"] * im["height"]))
            n_polys.append(len(polys(a.get("segmentation"))))
        fracs = np.array(fracs)
        bbox_fracs = np.array(bbox_fracs)
        print(
            "pore area frac: min %.2e p25 %.2e median %.2e p75 %.2e max %.2e"
            % (fracs.min(), np.percentile(fracs, 25), np.median(fracs), np.percentile(fracs, 75), fracs.max())
        )
        print(
            "pore bbox frac: min %.2e p25 %.2e median %.2e p75 %.2e max %.2e"
            % (
                bbox_fracs.min(),
                np.percentile(bbox_fracs, 25),
                np.median(bbox_fracs),
                np.percentile(bbox_fracs, 75),
                bbox_fracs.max(),
            )
        )
        print("pore polygons per ann: min", min(n_polys), "max", max(n_polys))

        # previews: images with the most pore annotations
        best = sorted(imgs_per_cat["pore"], key=lambda i: len([a for a in by_img[i] if cats[a["category_id"]] == "pore"]), reverse=True)[:4]
        for k, img_id in enumerate(best):
            im = imgs[img_id]
            ip = BASE / split / im["file_name"]
            out = OUT / f"{split}_pore_full_{k}.jpg"
            draw_anns(ip, by_img[img_id], cats, out)
            # crop around the largest pore bbox
            pa = max([a for a in by_img[img_id] if cats[a["category_id"]] == "pore"], key=lambda a: a["area"])
            x, y, w, h = pa["bbox"]
            cx, cy = x + w / 2, y + h / 2
            half = max(w, h) * 2.5
            box = (max(0, int(cx - half)), max(0, int(cy - half)), min(im["width"], int(cx + half)), min(im["height"], int(cy + half)))
            if box[2] > box[0] and box[3] > box[1]:
                draw_anns(ip, by_img[img_id], cats, OUT / f"{split}_pore_crop_{k}.jpg", crop_box=box)
        print("previews saved for", split)
    else:
        print("no pore annotations")
