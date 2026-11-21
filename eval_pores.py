import os
import glob
import time
import json
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from infer_pores import load_seg_model, get_anatomy_mask, predict_prob_map_for_bundle, clean_binary_mask, MP_AVAILABLE

if MP_AVAILABLE:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision


def compute_metrics(pred: np.ndarray, gt: np.ndarray):
    inter = np.logical_and(pred > 0, gt > 0).sum()
    p_sum = (pred > 0).sum()
    g_sum = (gt > 0).sum()
    dice = (2.0 * inter + 1e-6) / (p_sum + g_sum + 1e-6)
    iou = (inter + 1e-6) / (p_sum + g_sum - inter + 1e-6)
    prec = (inter + 1e-6) / (p_sum + 1e-6)
    rec = (inter + 1e-6) / (g_sum + 1e-6)
    return float(dice), float(iou), float(prec), float(rec)


def load_val(data_dir: str):
    img_paths = sorted(glob.glob(os.path.join(data_dir, "images", "val", "*.jpg")))
    items = []
    for ip in img_paths:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(data_dir, "masks", "val", stem + ".png")
        img = cv2.imread(ip)
        gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
        items.append((stem, img, gt))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=r"D:\cvat\dataset_pores_547")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--infer-size", type=int, default=768)
    p.add_argument("--out-json", type=str, default=r"D:\cvat\weights\eval_report.json")
    args = p.parse_args()

    val_items = load_val(args.data_dir)
    print(f"Loaded {len(val_items)} val images.")

    face_detector = None
    if MP_AVAILABLE and os.path.exists(r"D:\cvat\face_landmarker.task"):
        base_options = mp_python.BaseOptions(model_asset_path=r"D:\cvat\face_landmarker.task")
        face_detector = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
        )

    anat_masks = [get_anatomy_mask(img, face_detector) for _, img, _ in val_items]

    # Cache probability maps per model (with TTA) and benchmark latency without TTA vs with TTA
    all_probs = {}
    bench = {}
    for cp in args.checkpoints:
        name = os.path.splitext(os.path.basename(cp))[0]
        model, ckpt = load_seg_model(cp, device="cuda")

        # Warmup & single-model speed test (no TTA)
        wsz = int(ckpt.get("img_size", args.infer_size)) if ckpt.get("native_tile", False) else args.infer_size
        dummy = torch.zeros(1, 3, wsz, wsz, device="cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=bool(ckpt.get("use_amp", True))):
            _ = model(dummy)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        probs_tta = []
        t_no_tta = []
        t_tta = []
        for idx, (_, img, gt) in enumerate(val_items):
            t0 = time.perf_counter()
            _ = predict_prob_map_for_bundle([(model, ckpt, 1.0)], img, infer_size=args.infer_size, tta=False, device="cuda")
            torch.cuda.synchronize()
            t_no_tta.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            pr = predict_prob_map_for_bundle([(model, ckpt, 1.0)], img, infer_size=args.infer_size, tta=True, device="cuda")
            torch.cuda.synchronize()
            t_tta.append((time.perf_counter() - t1) * 1000.0)
            probs_tta.append(pr)

        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        all_probs[name] = probs_tta

        # Best threshold for single model
        best_res = (0.0, 0.0, 0.0, 0.0, 0.45, False)
        for use_anat in [False, True]:
            for thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
                scores = []
                for p_np, (_, _, gt), am in zip(probs_tta, val_items, anat_masks):
                    pm = (p_np >= thr) & (am > 0 if use_anat else True)
                    scores.append(compute_metrics(pm, gt))
                md, mi, mp_val, mr = np.mean(scores, axis=0)
                if md > best_res[0]:
                    best_res = (float(md), float(mi), float(mp_val), float(mr), thr, use_anat)

        ms_fast = float(np.mean(t_no_tta[3:]))
        ms_tta = float(np.mean(t_tta[3:]))
        bench[name] = {
            "val_dice": best_res[0],
            "val_iou": best_res[1],
            "val_prec": best_res[2],
            "val_rec": best_res[3],
            "best_thr": best_res[4],
            "use_anat": best_res[5],
            "ms_no_tta": ms_fast,
            "fps_no_tta": 1000.0 / ms_fast,
            "ms_tta": ms_tta,
            "fps_tta": 1000.0 / ms_tta,
            "peak_vram_mb": float(vram_mb),
        }
        print(
            f"[{name}] Dice={best_res[0]:.4f} IoU={best_res[1]:.4f} P={best_res[2]:.4f} R={best_res[3]:.4f} "
            f"(thr={best_res[4]:.2f}, anat={best_res[5]}) | {ms_fast:.1f}ms ({1000/ms_fast:.1f} FPS), TTA {ms_tta:.1f}ms, VRAM={vram_mb:.0f}MB"
        )
        del model
        torch.cuda.empty_cache()

    # Ensemble search across loaded models
    names = list(all_probs.keys())
    best_ens = None
    if len(names) >= 2:
        # Equal & weighted grid search
        weight_cands = []
        if len(names) == 2:
            for w0 in [0.3, 0.4, 0.5, 0.6, 0.7]:
                weight_cands.append([w0, 1.0 - w0])
        elif len(names) == 3:
            for w0 in [0.2, 0.34, 0.4, 0.5]:
                for w1 in [0.2, 0.33, 0.4, 0.5]:
                    w2 = round(1.0 - w0 - w1, 3)
                    if w2 >= 0.0:
                        weight_cands.append([w0, w1, w2])
        else:
            weight_cands.append([1.0 / len(names)] * len(names))

        for ws in weight_cands:
            blended = [
                sum(ws[k] * all_probs[names[k]][i] for k in range(len(names)))
                for i in range(len(val_items))
            ]
            for use_anat in [False, True]:
                for thr in [0.28, 0.32, 0.36, 0.40, 0.44, 0.48, 0.52]:
                    scores = []
                    for b_np, (_, _, gt), am in zip(blended, val_items, anat_masks):
                        pm = (b_np >= thr) & (am > 0 if use_anat else True)
                        scores.append(compute_metrics(pm, gt))
                    md, mi, mp_val, mr = np.mean(scores, axis=0)
                    if best_ens is None or md > best_ens["val_dice"]:
                        best_ens = {
                            "models": names,
                            "weights": ws,
                            "val_dice": float(md),
                            "val_iou": float(mi),
                            "val_prec": float(mp_val),
                            "val_rec": float(mr),
                            "thr": thr,
                            "use_anat": use_anat,
                            "use_clean": False,
                        }
        # Test clean_binary_mask once on top ensemble candidate
        if best_ens is not None:
            ws = best_ens["weights"]
            blended = [
                sum(ws[k] * all_probs[names[k]][i] for k in range(len(names)))
                for i in range(len(val_items))
            ]
            scores_clean = []
            for b_np, (_, _, gt), am in zip(blended, val_items, anat_masks):
                pm = (b_np >= best_ens["thr"]) & (am > 0 if best_ens["use_anat"] else True)
                pm = clean_binary_mask(pm, min_area=180)
                scores_clean.append(compute_metrics(pm, gt))
            md, mi, mp_val, mr = np.mean(scores_clean, axis=0)
            if md > best_ens["val_dice"]:
                best_ens.update({"val_dice": float(md), "val_iou": float(mi), "val_prec": float(mp_val), "val_rec": float(mr), "use_clean": True})
        print("\n=== BEST ENSEMBLE ===", flush=True)
        print(json.dumps(best_ens, indent=2), flush=True)

    report = {"infer_size": args.infer_size, "val_count": len(val_items), "models": bench, "best_ensemble": best_ens}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved report to", args.out_json)


if __name__ == "__main__":
    main()
