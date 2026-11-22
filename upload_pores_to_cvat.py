import os
import sys
import argparse
import numpy as np
import cv2
import torch
from PIL import Image
from tqdm import tqdm
from dotenv import load_dotenv
from cvat_sdk import Client
from cvat_sdk.core.client import PasswordCredentials
from cvat_sdk.core.proxies.annotations import AnnotationUpdateAction
from cvat_sdk.models import LabeledDataRequest, PatchedLabeledDataRequest, LabeledShapeRequest, ShapeType

from infer_pores import (
    load_seg_model,
    get_anatomy_mask,
    predict_prob_map_for_bundle,
    clean_binary_mask,
    mask_to_cvat_rle,
    MP_AVAILABLE,
)

if MP_AVAILABLE:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

load_dotenv(r"D:\cvat\.env")


def parse_args():
    p = argparse.ArgumentParser(description="Auto-annotate pores_texture directly in CVAT Job")
    p.add_argument("--job-id", type=int, required=True, help="Target CVAT Job ID (e.g., 546, 241, 242, 243)")
    p.add_argument("--url", type=str, default=os.getenv("CVAT_URL", "https://cvat.xlai.ru"))
    p.add_argument("--username", type=str, default=os.getenv("CVAT_USERNAME", "Student"))
    p.add_argument("--password", type=str, default=os.getenv("CVAT_PASSWORD"))
    p.add_argument("--checkpoints", nargs="+", required=True, help="Trained checkpoint paths")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="Optional ensemble weights")
    p.add_argument("--infer-size", type=int, default=640)
    p.add_argument("--thr", type=float, default=0.40)
    p.add_argument("--min-area", type=int, default=180)
    p.add_argument("--no-tta", action="store_true", help="Disable horizontal flip TTA for maximum speed")
    p.add_argument("--no-anatomy", action="store_true", help="Disable MediaPipe facial anatomy mask filtering")
    p.add_argument("--overwrite", action="store_true", help="Also overwrite already annotated frames (unless in --preserve-frames)")
    p.add_argument("--preserve-frames", type=str, default="", help="Comma-separated frame IDs to always leave untouched")
    p.add_argument("--max-frames", type=int, default=0, help="Optional limit on number of frames to process (0 = all)")
    p.add_argument("--dry-run", action="store_true", help="Run inference and save previews without uploading to CVAT")
    p.add_argument("--preview-dir", type=str, default=None, help="Optional directory to save visualization overlays")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.password:
        print("ERROR: Missing CVAT_PASSWORD in .env or --password")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    preserve = set(int(x.strip()) for x in args.preserve_frames.split(",") if x.strip().isdigit())
    if args.preview_dir:
        os.makedirs(args.preview_dir, exist_ok=True)

    with Client(args.url, check_server_version=False) as client:
        client.login(PasswordCredentials(args.username, args.password))
        job = client.jobs.retrieve(args.job_id)
        meta = job.get_meta()
        fi = job.get_frames_info()
        deleted = set(meta.deleted_frames or [])
        valid_frames = [job.start_frame + i for i in range(len(fi)) if (job.start_frame + i) not in deleted]

        labels = job.get_labels()
        pores_lbl = next((l for l in labels if l.name == "pores_texture"), None)
        if pores_lbl is None:
            raise ValueError(f"Label 'pores_texture' not found in Job {args.job_id}: {[l.name for l in labels]}")

        existing = job.get_annotations()
        already_annotated = set(s.frame for s in existing.shapes if s.label_id == pores_lbl.id)

        target_frames = [
            f for f in valid_frames
            if f not in preserve and (args.overwrite or f not in already_annotated)
        ]
        if args.max_frames > 0:
            target_frames = target_frames[: args.max_frames]
        print(
            f"Job {args.job_id}: valid={len(valid_frames)}, already_annotated={len(already_annotated)}, "
            f"target_to_process={len(target_frames)}"
        )

        new_reqs = []
        for fid in tqdm(target_frames, desc=f"Job {args.job_id}"):
            img_rgb = np.array(Image.open(job.get_frame(fid, quality="original")).convert("RGB"))
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            prob = predict_prob_map_for_bundle(
                models_bundle, img_bgr, infer_size=args.infer_size, tta=(not args.no_tta), device=device
            )
            anat = get_anatomy_mask(img_bgr, face_detector)
            raw = ((prob >= args.thr) & (anat > 0)).astype(np.uint8)
            mask = clean_binary_mask(raw, min_area=args.min_area)

            if args.preview_dir:
                vis = img_bgr.copy()
                if mask.sum() > 0:
                    ov = np.full_like(vis, (255, 160, 40))
                    vis[mask > 0] = cv2.addWeighted(vis[mask > 0], 0.50, ov[mask > 0], 0.50, 0)
                cv2.imwrite(os.path.join(args.preview_dir, f"job{args.job_id}_frame_{fid:04d}.jpg"), vis)

            if mask.sum() >= args.min_area:
                pts = mask_to_cvat_rle(mask)
                if pts:
                    new_reqs.append(
                        LabeledShapeRequest(
                            type=ShapeType("mask"),
                            frame=fid,
                            label_id=pores_lbl.id,
                            points=pts,
                            rotation=0.0,
                            z_order=0,
                            occluded=False,
                            source="manual",
                            attributes=[],
                        )
                    )

        print(f"Generated {len(new_reqs)} masks out of {len(target_frames)} target frames.")
        if args.dry_run:
            print("Dry-run mode enabled; CVAT annotations were NOT modified.")
            return

        if not args.overwrite:
            if new_reqs:
                job.update_annotations(PatchedLabeledDataRequest(shapes=new_reqs), action=AnnotationUpdateAction.CREATE)
                print(f"Uploaded {len(new_reqs)} new masks via AnnotationUpdateAction.CREATE!")
        else:
            # Delete only overwritten pores_texture shapes on target_frames, keep everything else + tracks
            del_ids = [
                s.id for s in existing.shapes
                if s.label_id == pores_lbl.id and s.frame in set(target_frames)
            ]
            if del_ids:
                job.update_annotations(PatchedLabeledDataRequest(shapes=[s for s in existing.shapes if s.id in set(del_ids)]), action=AnnotationUpdateAction.DELETE)
            if new_reqs:
                job.update_annotations(PatchedLabeledDataRequest(shapes=new_reqs), action=AnnotationUpdateAction.CREATE)
            print(f"Updated Job {args.job_id} with {len(new_reqs)} masks.")


if __name__ == "__main__":
    main()
