import os
import sys
import json
import time
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from tqdm import tqdm

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

LIP_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
NOSE_PROFILE_PTS = [1, 2, 4, 5, 6, 19, 94, 98, 168, 195, 197, 327]


def load_seg_model(ckpt_path: str, device: str = "cuda"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    encoder = ckpt["encoder"]
    model = getattr(smp, arch)(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=1).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def get_anatomy_mask(img_bgr: np.ndarray, face_detector):
    h, w = img_bgr.shape[:2]
    if face_detector is None:
        return np.ones((h, w), dtype=np.uint8)

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    det = face_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not det.face_landmarks:
        return np.ones((h, w), dtype=np.uint8)

    lms = det.face_landmarks[0]

    def pts(idx):
        return np.array([[int(lms[i].x * w), int(lms[i].y * h)] for i in idx], dtype=np.int32)

    # Check if full portrait vs close-up crop (on close-ups, landmarks go outside [0..1])
    xs = [lm.x for lm in lms]
    ys = [lm.y for lm in lms]
    is_closeup = (min(xs) < 0.02 or max(xs) > 0.98 or min(ys) < 0.02 or max(ys) > 0.98)

    if is_closeup:
        allow = np.ones((h, w), dtype=np.uint8)
    else:
        hull = cv2.convexHull(np.vstack([pts(FACE_OVAL), pts(NOSE_PROFILE_PTS)]))
        allow = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(allow, [hull], 1)

    forbid = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(forbid, [pts(LIP_OUTER), pts(LEFT_EYE), pts(RIGHT_EYE), pts(LEFT_BROW), pts(RIGHT_BROW)], 1)
    k_sz = max(9, int(round(min(h, w) * 0.018)) | 1)
    forbid = cv2.dilate(forbid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
    return (allow & (1 - forbid)).astype(np.uint8)


def _gaussian_window_2d(size: int, sigma_scale: float = 0.25) -> np.ndarray:
    """Create 2D Gaussian blending weights for seamless overlapping tile stitching."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    g1d = np.exp(-0.5 * (coords / sigma_scale) ** 2)
    w2d = np.outer(g1d, g1d)
    return np.maximum(w2d, 1e-3).astype(np.float32)


def _tile_starts(length: int, tile_size: int, overlap: float = 0.5) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def predict_tiled_prob_map(
    models_weights,
    img_bgr: np.ndarray,
    tile_size: int = 512,
    overlap: float = 0.5,
    tta: bool = True,
    use_amp: bool = True,
    device: str = "cuda",
):
    """Predict full-resolution probability map by 1:1 overlapping tiles with Gaussian stitching."""
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h > 0 or pad_w > 0:
        rgb = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    ph, pw = rgb.shape[:2]

    ys = _tile_starts(ph, tile_size, overlap)
    xs = _tile_starts(pw, tile_size, overlap)
    crops = []
    coords = []
    for y0 in ys:
        for x0 in xs:
            crop = rgb[y0 : y0 + tile_size, x0 : x0 + tile_size].astype(np.float32) / 255.0
            crops.append(((crop - MEAN) / STD).transpose(2, 0, 1))
            coords.append((y0, x0))

    batch = torch.from_numpy(np.stack(crops, axis=0)).to(device)
    win = _gaussian_window_2d(tile_size)
    prob_acc = np.zeros((ph, pw), dtype=np.float32)
    weight_acc = np.zeros((ph, pw), dtype=np.float32)

    # Process in mini-batches of 4 tiles to stay strictly under 6GB VRAM on Pascal
    bs = 4
    with torch.no_grad():
        for i in range(0, batch.shape[0], bs):
            sub = batch[i : i + bs]
            sub_coords = coords[i : i + bs]
            sub_prob = None
            tot_w = 0.0
            for model, weight in models_weights:
                with torch.amp.autocast("cuda", enabled=(device == "cuda" and use_amp)):
                    p1 = torch.sigmoid(model(sub))[:, 0]
                    if tta:
                        p2 = torch.flip(torch.sigmoid(model(torch.flip(sub, dims=[3])))[:, 0], dims=[2])
                        p = 0.5 * (p1 + p2)
                    else:
                        p = p1
                p_np = p.float().cpu().numpy()
                sub_prob = weight * p_np if sub_prob is None else (sub_prob + weight * p_np)
                tot_w += weight
            sub_prob /= max(tot_w, 1e-6)
            for k, (y0, x0) in enumerate(sub_coords):
                prob_acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += sub_prob[k] * win
                weight_acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += win

    out = prob_acc / np.maximum(weight_acc, 1e-6)
    return out[:h, :w]


def predict_prob_map(models_weights, img_bgr: np.ndarray, infer_size: int = 768, tta: bool = True, use_amp: bool = True, device: str = "cuda"):
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if (h, w) != (infer_size, infer_size):
        rgb_in = cv2.resize(rgb, (infer_size, infer_size), interpolation=cv2.INTER_LINEAR)
    else:
        rgb_in = rgb
    x = (rgb_in.astype(np.float32) / 255.0 - MEAN) / STD
    ten = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    total_prob = None
    total_w = 0.0
    with torch.no_grad():
        for model, weight in models_weights:
            with torch.amp.autocast("cuda", enabled=(device == "cuda" and use_amp)):
                p1 = torch.sigmoid(model(ten))[0, 0]
                if tta:
                    p2 = torch.flip(torch.sigmoid(model(torch.flip(ten, dims=[3])))[0, 0], dims=[1])
                    p = 0.5 * (p1 + p2)
                else:
                    p = p1
            p_np = p.float().cpu().numpy()
            if total_prob is None:
                total_prob = weight * p_np
            else:
                total_prob += weight * p_np
            total_w += weight

    prob = total_prob / max(total_w, 1e-6)
    if (h, w) != (infer_size, infer_size):
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob


def predict_prob_map_for_bundle(bundle_list, img_bgr: np.ndarray, infer_size: int = 768, tta: bool = True, device: str = "cuda"):
    """Predict probability map across a heterogeneous list of (model, ckpt_meta, weight)."""
    h, w = img_bgr.shape[:2]
    total_prob = None
    total_w = 0.0
    for model, meta, weight in bundle_list:
        use_amp = bool(meta.get("use_amp", True))
        if meta.get("native_tile", False):
            p = predict_tiled_prob_map(
                [(model, 1.0)],
                img_bgr,
                tile_size=int(meta.get("img_size", 512)),
                overlap=0.5,
                tta=tta,
                use_amp=use_amp,
                device=device,
            )
        else:
            p = predict_prob_map(
                [(model, 1.0)],
                img_bgr,
                infer_size=infer_size,
                tta=tta,
                use_amp=use_amp,
                device=device,
            )
        total_prob = weight * p if total_prob is None else (total_prob + weight * p)
        total_w += weight
    return total_prob / max(total_w, 1e-6)


def clean_binary_mask(raw_mask: np.ndarray, min_area: int = 180):
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 1
    return out


def mask_to_cvat_rle(binary_mask: np.ndarray):
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return None
    ymin, ymax = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
    xmin, xmax = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])
    crop = (binary_mask[ymin : ymax + 1, xmin : xmax + 1] > 0).astype(np.uint8)
    flat = crop.ravel()
    if flat.size == 0:
        return None
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    lengths = ends - starts
    rle = []
    if flat[0] == 1:
        rle.append(0.0)
    rle.extend(float(x) for x in lengths)
    return rle + [float(xmin), float(ymin), float(xmax), float(ymax)]


def parse_args():
    p = argparse.ArgumentParser(description="High-performance pores_texture inference & CVAT RLE exporter")
    p.add_argument("--checkpoints", nargs="+", required=True, help="List of model checkpoint paths")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="Ensemble weights per checkpoint")
    p.add_argument("--source", type=str, required=True, help="Image file or folder")
    p.add_argument("--output-json", type=str, default=None, help="Save CVAT RLE predictions JSON")
    p.add_argument("--save-vis", type=str, default=None, help="Save visualization overlays")
    p.add_argument("--infer-size", type=int, default=768)
    p.add_argument("--thr", type=float, default=0.45)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--no-anatomy", action="store_true")
    p.add_argument("--min-area", type=int, default=180)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--benchmark", action="store_true", help="Print latency/FPS/VRAM stats")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    weights = args.weights if args.weights else [1.0] * len(args.checkpoints)
    assert len(weights) == len(args.checkpoints)

    models_bundle = []
    for cp, w in zip(args.checkpoints, weights):
        m, ckpt = load_seg_model(cp, device=device)
        models_bundle.append((m, ckpt, w))

    face_detector = None
    task_model = r"D:\cvat\face_landmarker.task"
    if not args.no_anatomy and MP_AVAILABLE and os.path.exists(task_model):
        base_options = mp_python.BaseOptions(model_asset_path=task_model)
        face_detector = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
        )

    if os.path.isdir(args.source):
        files = sorted([f for f in os.listdir(args.source) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))])
        paths = [(f, os.path.join(args.source, f)) for f in files]
    else:
        paths = [(os.path.basename(args.source), args.source)]

    if args.save_vis:
        os.makedirs(args.save_vis, exist_ok=True)

    # Warmup GPU
    if device == "cuda" and paths:
        for m, ckpt, _ in models_bundle:
            wsz = int(ckpt.get("img_size", args.infer_size)) if ckpt.get("native_tile", False) else args.infer_size
            dummy = torch.zeros(1, 3, wsz, wsz, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=bool(ckpt.get("use_amp", True))):
                _ = m(dummy)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    results = []
    times = []
    for fname, fpath in tqdm(paths, desc="Infer pores"):
        img = cv2.imread(fpath)
        if img is None:
            continue
        t0 = time.perf_counter()
        prob = predict_prob_map_for_bundle(models_bundle, img, infer_size=args.infer_size, tta=(not args.no_tta), device=device)
        anat = get_anatomy_mask(img, face_detector)
        raw = ((prob >= args.thr) & (anat > 0)).astype(np.uint8)
        mask = clean_binary_mask(raw, min_area=args.min_area)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

        if args.save_vis:
            vis = img.copy()
            if mask.sum() > 0:
                ov = np.full_like(vis, (255, 160, 40))
                vis[mask > 0] = cv2.addWeighted(vis[mask > 0], 0.50, ov[mask > 0], 0.50, 0)
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, (0, 255, 255), 2)
            cv2.imwrite(os.path.join(args.save_vis, fname), vis)

        if args.output_json and mask.sum() > 0:
            pts = mask_to_cvat_rle(mask)
            if pts:
                digits = "".join(c for c in os.path.splitext(fname)[0] if c.isdigit())
                fid = int(digits) if digits else fname
                results.append({"frame": fid, "points": pts})

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f)
        print(f"Saved {len(results)} masks to {args.output_json}")

    if args.benchmark and times:
        avg_ms = float(np.mean(times))
        vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
        print(f"Benchmark ({len(times)} frames, infer_size={args.infer_size}, tta={not args.no_tta}): {avg_ms:.2f} ms/frame ({1000.0/avg_ms:.1f} FPS), Peak VRAM={vram:.1f} MB")


if __name__ == "__main__":
    main()
