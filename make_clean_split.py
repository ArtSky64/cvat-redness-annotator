import os
import re
import shutil
from pathlib import Path

SRC = Path(r"D:\cvat\dataset_pores_547")
DST = Path(r"D:\cvat\dataset_pores_547_clean")
TEST = Path(r"D:\cvat\dataset_pores_547_test")

idx_re = re.compile(r"job547_img_(\d+)_")


def collect(split):
    out = []
    for p in sorted((SRC / "images" / split).glob("*.jpg")):
        m = idx_re.search(p.name)
        if not m:
            continue
        out.append((int(m.group(1)), p))
    return out


all_items = collect("train") + collect("val")
all_items.sort(key=lambda x: x[0])
print("total labeled:", len(all_items))
print("index range:", all_items[0][0], "-", all_items[-1][0])

# Export names use job order (1..300). Job frames 300..599 -> export index 1..300.
# Clean (user-labeled) frames 501..599 -> export index 202..300; frame 568 -> index 269.
CLEAN_START_EXPORT_INDEX = 202
SKIP_EXPORT_INDEX = 269
clean = [(i, p) for i, p in all_items if i >= CLEAN_START_EXPORT_INDEX and i != SKIP_EXPORT_INDEX]
old = [(i, p) for i, p in all_items if i < CLEAN_START_EXPORT_INDEX]
print("old (300-500):", len(old), "clean (501-599, no 568):", len(clean))

# Test: every 2nd clean frame -> covers the whole 501-599 range
test = [x for n, x in enumerate(clean) if n % 2 == 0]
test_ids = {i for i, _ in test}
pool = [(i, p) for i, p in all_items if i not in test_ids]

# Val: every 6th frame of the remaining pool (spread across old+clean)
val = [x for n, x in enumerate(pool) if n % 6 == 0]
val_ids = {i for i, _ in val}
train = [(i, p) for i, p in pool if i not in val_ids]

print("split:", {"train": len(train), "val": len(val), "test": len(test)})
print("train range:", train[0][0], "-", train[-1][0])
print("val range:", val[0][0], "-", val[-1][0])
print("test range:", test[0][0], "-", test[-1][0])

# Sanity: every image must have a mask
missing = []
for _, p in all_items:
    mp = SRC / "masks" / p.parent.name / (p.stem + ".png")
    if not mp.exists():
        missing.append(str(mp))
if missing:
    raise SystemExit(f"Missing masks: {len(missing)}\n" + "\n".join(missing[:10]))
print("all masks present")


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def populate(items, root, split):
    for _, p in items:
        src_mask = SRC / "masks" / p.parent.name / (p.stem + ".png")
        link(p, root / "images" / split / p.name)
        link(src_mask, root / "masks" / split / (p.stem + ".png"))


for root in (DST, TEST):
    if root.exists():
        shutil.rmtree(root)

populate(train, DST, "train")
populate(val, DST, "val")
populate(test, TEST, "val")

print("created:", DST, "and", TEST)
for root in (DST, TEST):
    for split in ["train", "val"]:
        n_img = len(list((root / "images" / split).glob("*.jpg")))
        n_mask = len(list((root / "masks" / split).glob("*.png")))
        print(root.name, split, "images", n_img, "masks", n_mask)
