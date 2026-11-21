import os
import glob
import time
import json
import random
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from infer_pores import predict_tiled_prob_map

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split_ram(data_dir: str, split: str):
    """Load RGB images and binary masks (0/1 uint8) into RAM for fast training."""
    img_paths = sorted(glob.glob(os.path.join(data_dir, "images", split, "*.jpg")))
    if not img_paths:
        raise FileNotFoundError(f"No images found in {data_dir}/images/{split}")

    items = []
    for ip in img_paths:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(data_dir, "masks", split, stem + ".png")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"Missing mask for {ip}: {mp}")
        img_bgr = cv2.imread(ip)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        items.append((stem, img_rgb, mask))
    return items


class PoresTrainDataset(Dataset):
    """RAM-cached multi-scale pore segmentation dataset with selfie-domain augmentations."""

    def __init__(self, items, img_size: int = 640, val_size: int = 768, is_train: bool = True, native_tile: bool = False):
        self.items = items
        self.img_size = img_size
        self.val_size = val_size
        self.is_train = is_train
        self.native_tile = native_tile

    def __len__(self):
        return len(self.items)

    def _random_crop_or_resize(self, img: np.ndarray, mask: np.ndarray):
        h, w = img.shape[:2]
        sz = self.img_size
        if self.native_tile:
            # Strict 1:1 native pixel crops (512x512 from 1024x1024), biased toward regions with pores
            ch, cw = min(h, sz), min(w, sz)
            if random.random() < 0.75 and mask.sum() > 0:
                ys, xs = np.where(mask > 0)
                idx = random.randint(0, len(ys) - 1)
                cy, cx = int(ys[idx]) + random.randint(-sz // 4, sz // 4), int(xs[idx]) + random.randint(-sz // 4, sz // 4)
                y0 = max(0, min(h - ch, cy - ch // 2))
                x0 = max(0, min(w - cw, cx - cw // 2))
            else:
                y0 = random.randint(0, max(0, h - ch))
                x0 = random.randint(0, max(0, w - cw))
            img_c = img[y0 : y0 + ch, x0 : x0 + cw]
            msk_c = mask[y0 : y0 + ch, x0 : x0 + cw]
            if (ch, cw) != (sz, sz):
                img_c = cv2.resize(img_c, (sz, sz), interpolation=cv2.INTER_LINEAR)
                msk_c = cv2.resize(msk_c, (sz, sz), interpolation=cv2.INTER_NEAREST)
            return img_c, msk_c

        if random.random() < 0.30 and min(h, w) >= int(sz * 0.75):
            # Native-detail random crop (preserves 1:1 pore sharpness + zoom invariance)
            scale = random.uniform(0.72, 1.0)
            ch = min(h, max(sz // 2, int(round(h * scale))))
            cw = min(w, max(sz // 2, int(round(w * scale))))
            y0 = random.randint(0, max(0, h - ch))
            x0 = random.randint(0, max(0, w - cw))
            img_c = img[y0 : y0 + ch, x0 : x0 + cw]
            msk_c = mask[y0 : y0 + ch, x0 : x0 + cw]
            img_out = cv2.resize(img_c, (sz, sz), interpolation=cv2.INTER_LINEAR)
            msk_out = cv2.resize(msk_c, (sz, sz), interpolation=cv2.INTER_NEAREST)
            return img_out, msk_out
        img_out = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_LINEAR)
        msk_out = cv2.resize(mask, (sz, sz), interpolation=cv2.INTER_NEAREST)
        return img_out, msk_out

    def _augment(self, img: np.ndarray, mask: np.ndarray):
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        if random.random() < 0.7:
            sz = img.shape[0]
            ang = random.uniform(-10.0, 10.0)
            sc = random.uniform(0.92, 1.08)
            tx = random.uniform(-0.04, 0.04) * sz
            ty = random.uniform(-0.04, 0.04) * sz
            M = cv2.getRotationMatrix2D((sz / 2.0, sz / 2.0), ang, sc)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, M, (sz, sz), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if random.random() < 0.65:
            # Brightness, contrast, and mild gamma shift
            alpha = random.uniform(0.86, 1.14)
            beta = random.uniform(-16.0, 16.0)
            img_f = np.clip(img.astype(np.float32) * alpha + beta, 0, 255)
            if random.random() < 0.5:
                gamma = random.uniform(0.88, 1.14)
                img_f = np.power(img_f / 255.0, gamma) * 255.0
            img = np.clip(img_f, 0, 255).astype(np.uint8)

        if random.random() < 0.35:
            # Mild channel color temperature jitter (helps phone selfie lighting shifts)
            gains = np.array([random.uniform(0.93, 1.07) for _ in range(3)], dtype=np.float32)
            img = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)

        if random.random() < 0.25:
            # Mild JPEG compression or soft blur simulation
            if random.random() < 0.5:
                q = random.randint(65, 92)
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    img = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            else:
                img = cv2.GaussianBlur(img, (3, 3), sigmaX=random.uniform(0.3, 0.8))

        if random.random() < 0.35:
            # Random occluder cutout (simulates hands/glasses/bangs/mics and prevents memorization)
            sz = img.shape[0]
            for _ in range(random.randint(1, 2)):
                cw = random.randint(int(sz * 0.06), int(sz * 0.14))
                ch = random.randint(int(sz * 0.06), int(sz * 0.14))
                x0 = random.randint(0, max(0, sz - cw))
                y0 = random.randint(0, max(0, sz - ch))
                fill = random.randint(20, 180)
                img[y0 : y0 + ch, x0 : x0 + cw] = fill
                mask[y0 : y0 + ch, x0 : x0 + cw] = 0

        return img, mask

    def __getitem__(self, idx: int):
        _, img, mask = self.items[idx]
        if self.is_train:
            img, mask = self._random_crop_or_resize(img, mask)
            img, mask = self._augment(img, mask)
        else:
            sz = self.val_size
            if img.shape[0] != sz or img.shape[1] != sz:
                img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_LINEAR)
            # Keep mask at original resolution for exact validation metrics

        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1))
        y = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0)
        return x, y


class CompositeSegLoss(nn.Module):
    """Balanced BCE + Per-Image Dice + Focal loss for sparse skin texture masks."""

    def __init__(self, bce_w=0.40, dice_w=0.40, focal_w=0.20, gamma=2.0):
        super().__init__()
        self.bce_w = bce_w
        self.dice_w = dice_w
        self.focal_w = focal_w
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        bce = bce_map.mean()

        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = (((1.0 - pt) ** self.gamma) * bce_map).mean()

        inter = (probs * targets).sum(dim=(2, 3))
        denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)).mean()

        return self.bce_w * bce + self.dice_w * dice + self.focal_w * focal


def build_model(arch: str, encoder: str, pretrained: bool = True):
    cls = getattr(smp, arch)
    if pretrained:
        enc_weights = True if encoder.startswith("tu-") else "imagenet"
    else:
        enc_weights = None
    return cls(encoder_name=encoder, encoder_weights=enc_weights, in_channels=3, classes=1)


def parse_args():
    p = argparse.ArgumentParser(description="Train high-precision facial pore segmentation models")
    p.add_argument("--data-dir", type=str, default=r"D:\cvat\dataset_pores_547")
    p.add_argument("--arch", type=str, default="Unet", choices=["Unet", "UnetPlusPlus", "Segformer", "FPN", "MAnet"])
    p.add_argument("--encoder", type=str, default="tu-convnext_tiny")
    p.add_argument("--run-name", type=str, default="convnext_tiny_640")
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--val-size", type=int, default=768)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--init-weights", type=str, default=None, help="Optional checkpoint to warm-start from")
    p.add_argument("--out-dir", type=str, default=r"D:\cvat\weights")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true", help="Disable AMP (faster for ResNet on Pascal GPUs)")
    p.add_argument("--native-tile", action="store_true", help="Train on 1:1 native patches and validate with 9-tile Gaussian stitching")
    return p.parse_args()


def main():
    args = parse_args()
    seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    train_items = load_split_ram(args.data_dir, "train")
    val_items = load_split_ram(args.data_dir, "val")
    print(f"Loaded RAM cache -> Train: {len(train_items)}, Val: {len(val_items)}", flush=True)

    train_ds = PoresTrainDataset(train_items, img_size=args.img_size, val_size=args.val_size, is_train=True, native_tile=args.native_tile)
    val_ds = PoresTrainDataset(val_items, img_size=args.img_size, val_size=args.val_size, is_train=False, native_tile=args.native_tile)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = build_model(args.arch, args.encoder, pretrained=(args.init_weights is None)).cuda()
    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location="cuda", weights_only=False)
        sd = ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
        model.load_state_dict(sd)
        print(f"Warm-started from {args.init_weights}", flush=True)

    # Differential LR: protect pretrained encoder while letting decoder adapt rapidly
    enc_params = list(model.encoder.parameters())
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr * 0.4},
            {"params": dec_params, "lr": args.lr},
        ],
        weight_decay=5e-4,
    )

    warmup = 2
    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        progress = float(ep - warmup) / float(max(1, args.epochs - warmup))
        return max(0.03, 0.5 * (1.0 + np.cos(np.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    criterion = CompositeSegLoss()
    use_amp = not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice = 0.0
    best_iou = 0.0
    best_thr = 0.45
    save_path = os.path.join(args.out_dir, f"pores_{args.run_name}.pt")
    history = []

    print(f"Training {args.arch} + {args.encoder} (train={args.img_size}, val={args.val_size}, amp={use_amp}, epochs={args.epochs})...", flush=True)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_loss = 0.0
        for step, (x, y) in enumerate(train_dl):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y) / args.accum
            scaler.scale(loss).backward()
            tr_loss += loss.item() * args.accum
            if (step + 1) % args.accum == 0 or (step + 1) == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        sched.step()

        # Validation with Horizontal Flip TTA at native GT resolution (1024x1024)
        model.eval()
        probs_list, gts_list = [], []
        if args.native_tile:
            for _, img_rgb, gt_mask in val_items:
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                p_np = predict_tiled_prob_map([(model, 1.0)], img_bgr, tile_size=args.img_size, overlap=0.5, tta=True, use_amp=use_amp, device="cuda")
                probs_list.append(p_np)
                gts_list.append(gt_mask > 0)
        else:
            with torch.no_grad():
                for x, y in val_dl:
                    x = x.cuda(non_blocking=True)
                    x_flip = torch.flip(x, dims=[3])
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        p1 = torch.sigmoid(model(x))
                        p2 = torch.flip(torch.sigmoid(model(x_flip)), dims=[3])
                        p = 0.5 * (p1 + p2)
                    if p.shape[-2:] != y.shape[-2:]:
                        p = F.interpolate(p, size=y.shape[-2:], mode="bilinear", align_corners=False)
                    probs_list.append(p[0, 0].float().cpu().numpy())
                    gts_list.append(y[0, 0].numpy() > 0.5)

        # Evaluate at 0.45 and sweep best threshold
        ep_best_dice, ep_best_iou, ep_best_thr = 0.0, 0.0, 0.45
        for thr in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
            d_vals, i_vals = [], []
            for p_np, g_np in zip(probs_list, gts_list):
                pred = p_np >= thr
                inter = np.logical_and(pred, g_np).sum()
                p_s, g_s = pred.sum(), g_np.sum()
                d_vals.append((2.0 * inter + 1e-6) / (p_s + g_s + 1e-6))
                i_vals.append((inter + 1e-6) / (p_s + g_s - inter + 1e-6))
            md, mi = float(np.mean(d_vals)), float(np.mean(i_vals))
            if md > ep_best_dice:
                ep_best_dice, ep_best_iou, ep_best_thr = md, mi, thr

        dt = time.time() - t0
        history.append({"epoch": ep, "loss": tr_loss / len(train_dl), "val_dice": ep_best_dice, "val_iou": ep_best_iou, "thr": ep_best_thr})
        mark = ""
        if ep_best_dice > best_dice:
            best_dice = ep_best_dice
            best_iou = ep_best_iou
            best_thr = ep_best_thr
            torch.save(
                {
                    "arch": args.arch,
                    "encoder": args.encoder,
                    "img_size": args.img_size,
                    "val_size": args.val_size,
                    "native_tile": args.native_tile,
                    "use_amp": use_amp,
                    "best_val_dice": best_dice,
                    "best_val_iou": best_iou,
                    "best_thr": best_thr,
                    "epoch": ep,
                    "model_state_dict": model.state_dict(),
                },
                save_path,
            )
            mark = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} | loss={tr_loss/len(train_dl):.4f} | val_dice={ep_best_dice:.4f} | val_iou={ep_best_iou:.4f} (thr={ep_best_thr:.2f}) | {dt:.1f}s{mark}",
            flush=True,
        )

    with open(os.path.join(args.out_dir, f"pores_{args.run_name}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nDONE! Best Val Dice={best_dice:.4f}, IoU={best_iou:.4f} @ thr={best_thr:.2f} -> {save_path}", flush=True)


if __name__ == "__main__":
    main()
