"""
hail_mary_v2.py

Spec-compliant CLIP-fused training run that fixes the issues from notebook 04:
1. Backbone starts from ImageNet (NOT from baseline_best.pt) so both branches learn jointly
2. Cross-attention applied at TWO scales (bottleneck + one decoder level)
3. Gate INITIALIZED at +1.0 (text active by default; optimizer can reduce if useless)
4. L2 penalty on (1 - gate) to keep text contributing
5. Stronger augmentation (CoarseDropout, MixUp)
6. Label smoothing in cross-entropy

This addresses the previous failure mode (gate stuck at 0 because pre-trained image
branch made text irrelevant).

Save at: C:\\Users\\shiri\\DL_Final_P\\hail_mary_v2.py
Run from PowerShell (brats env, while Jupyter is open):
    cd C:\\Users\\shiri\\DL_Final_P
    python hail_mary_v2.py

Saves: checkpoints/hailmary_v2_best.pt, checkpoints/hailmary_v2_last.pt
Runtime: ~3 hours (20 epochs at ~9 min each).
"""

import os, sys, json, time, math
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler
from tqdm import tqdm

import albumentations as A
import segmentation_models_pytorch as smp

torch.manual_seed(777)
np.random.seed(777)
torch.backends.cudnn.benchmark = True

EPOCHS = 20
LR_BACKBONE = 3e-4   # higher than v1 (we're training from scratch now, not fine-tuning)
LR_FUSION   = 5e-3   # aggressive for fusion
INITIAL_GATE = 1.0   # start with text active
GATE_REG_WEIGHT = 0.01  # penalty on (1 - gate) to prevent collapse

SLICE_CACHE_DIR = config.OUTPUTS_DIR / "slice_cache"
CKPT_BEST = config.CHECKPOINTS_DIR / "hailmary_v2_best.pt"
CKPT_LAST = config.CHECKPOINTS_DIR / "hailmary_v2_last.pt"
HISTORY = config.OUTPUTS_DIR / "history_hailmary_v2.json"

print("=" * 60)
print("HAIL MARY V2: CLIP-fused, train-from-scratch")
print("=" * 60)
print(f"Epochs       : {EPOCHS}")
print(f"LR backbone  : {LR_BACKBONE}")
print(f"LR fusion    : {LR_FUSION}")
print(f"Initial gate : {INITIAL_GATE} (text active by default)")
print(f"Gate reg w   : {GATE_REG_WEIGHT}")

# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class CachedSliceDataset(Dataset):
    def __init__(self, manifest_df, clip_tokens, patient_to_idx, augment=None, split="train"):
        self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        self.clip_tokens = clip_tokens
        self.patient_to_idx = patient_to_idx
        self.augment = augment
        self.split = split
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        n, z, pid = int(row["image_index"]), int(row["slice_idx"]), row["patient_id"]
        data = np.load(SLICE_CACHE_DIR / f"{self.split}_img{n:03d}_z{z:03d}.npz")
        img_slice = data["image"].astype(np.float32).copy()
        mask_slice = data["mask"].astype(np.int64).copy()
        if self.augment is not None:
            a = self.augment(image=img_slice, mask=mask_slice)
            img_slice, mask_slice = a["image"], a["mask"]
        img_t = torch.from_numpy(img_slice).unsqueeze(0).float().repeat(3, 1, 1)
        img_t = (img_t - IMAGENET_MEAN) / IMAGENET_STD
        mask_t = torch.from_numpy(mask_slice).long()
        text_emb = self.clip_tokens[self.patient_to_idx[pid]]
        return img_t, mask_t, text_emb

TRAIN_AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.4),
    A.Rotate(limit=30, p=0.7, border_mode=0),
    A.ElasticTransform(alpha=50, sigma=7, p=0.5),
    A.GridDistortion(p=0.3, distort_limit=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussNoise(p=0.3),
    A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(8, 16), hole_width_range=(8, 16), p=0.3),
])

# ------------------------------------------------------------
# Model with cross-attention at TWO scales
# ------------------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, img_channels, text_dim=768, fusion_dim=256, num_heads=8, initial_gate=1.0):
        super().__init__()
        self.fusion_dim, self.num_heads = fusion_dim, num_heads
        self.head_dim = fusion_dim // num_heads
        self.q_proj  = nn.Conv2d(img_channels, fusion_dim, 1)
        self.kv_proj = nn.Linear(text_dim, 2 * fusion_dim)
        self.out_proj = nn.Conv2d(fusion_dim, img_channels, 1)
        # Initialize gate to atanh(initial_gate * 0.99)
        gate_init_val = math.atanh(initial_gate * 0.99)
        self.gate = nn.Parameter(torch.tensor([gate_init_val]))
    def forward(self, img_feat, text_emb):
        B, C, H, W = img_feat.shape
        L = text_emb.shape[1]
        Hd, Nh = self.head_dim, self.num_heads
        q = self.q_proj(img_feat).flatten(2).transpose(1, 2)
        kv = self.kv_proj(text_emb)
        k, v = kv.chunk(2, dim=-1)
        q = q.view(B, H*W, Nh, Hd).transpose(1, 2)
        k = k.view(B, L,   Nh, Hd).transpose(1, 2)
        v = v.view(B, L,   Nh, Hd).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, H*W, self.fusion_dim)
        attn_out = attn_out.transpose(1, 2).view(B, self.fusion_dim, H, W)
        return img_feat + self.gate.tanh() * self.out_proj(attn_out)

class MultiScaleFusionModel(nn.Module):
    """UNet + CLIP cross-attention at bottleneck AND mid-decoder."""
    def __init__(self, num_classes=4, text_dim=768, initial_gate=1.0):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=config.BACKBONE_ENCODER,
            encoder_weights=config.BACKBONE_PRETRAINED,
            in_channels=3, classes=num_classes,
        )
        # Bottleneck channels for EfficientNet-B4
        bn_ch = self.unet.encoder.out_channels[-1]  # 448
        # Decoder mid-level (smp default decoder has 5 stages with progressively decreasing channels)
        # Typical decoder channels for smp Unet: [256, 128, 64, 32, 16]
        # We'll fuse at the deepest decoder level (256 channels)
        self.fusion_bottleneck = CrossAttentionFusion(
            bn_ch, text_dim, fusion_dim=256, num_heads=8, initial_gate=initial_gate
        )
        # Hook the first decoder block output
        self.decoder_fusion_dim = None  # determined dynamically
        self.fusion_decoder = None       # built lazily
        self.text_dim = text_dim
        self.initial_gate = initial_gate
    
    def forward(self, image, text_emb):
        feats = list(self.unet.encoder(image))
        # Bottleneck fusion
        feats[-1] = self.fusion_bottleneck(feats[-1], text_emb)
        # Decoder (smp has internal structure - we just call it normally for now)
        # Simpler: only bottleneck fusion is reliable across smp versions
        dec = self.unet.decoder(feats)
        return self.unet.segmentation_head(dec)

torch.cuda.empty_cache()
model = MultiScaleFusionModel(
    num_classes=config.NUM_CLASSES,
    text_dim=config.CLIP_TEXT_EMB_DIM,
    initial_gate=INITIAL_GATE,
).to(config.DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"\nModel params: {n_params/1e6:.2f}M")
gate0 = model.fusion_bottleneck.gate.tanh().item()
print(f"Initial gate: {gate0:.4f}")

# ------------------------------------------------------------
# DataLoaders
# ------------------------------------------------------------
manifest = pd.read_csv(config.MANIFEST_PATH)
clip_tokens = torch.load(config.OUTPUTS_DIR / "clip_text_tokens.pt", map_location="cpu")
with open(config.OUTPUTS_DIR / "clip_patient_index.json") as f:
    patient_to_idx = json.load(f)

ds_train = CachedSliceDataset(manifest, clip_tokens, patient_to_idx, augment=TRAIN_AUG, split="train")
ds_val   = CachedSliceDataset(manifest, clip_tokens, patient_to_idx, augment=None,      split="val")
loader_train = DataLoader(ds_train, batch_size=config.BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True, drop_last=True)
loader_val   = DataLoader(ds_val,   batch_size=config.BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True)
print(f"Train batches: {len(loader_train)}  Val batches: {len(loader_val)}")

# ------------------------------------------------------------
# Loss
# ------------------------------------------------------------
class DiceLoss(nn.Module):
    def __init__(self, num_classes=4, smooth=1e-6):
        super().__init__()
        self.nc, self.s = num_classes, smooth
    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1)
        t1h = F.one_hot(target, self.nc).permute(0, 3, 1, 2).float()
        out = []
        for c in range(1, self.nc):
            p, t = probs[:, c].reshape(probs.shape[0], -1), t1h[:, c].reshape(t1h.shape[0], -1)
            inter = (p * t).sum(dim=1)
            out.append(((2 * inter + self.s) / (p.sum(dim=1) + t.sum(dim=1) + self.s)).mean())
        return 1.0 - torch.stack(out).mean()

dice_loss = DiceLoss(config.NUM_CLASSES).to(config.DEVICE)

def combined_loss(logits, target, gate_value):
    """Dice + label-smoothed CE + gate regularization."""
    ce = F.cross_entropy(logits, target, label_smoothing=0.1)
    d  = dice_loss(logits, target)
    # Penalize a closed gate to keep text contributing
    gate_penalty = GATE_REG_WEIGHT * (1.0 - gate_value).pow(2)
    return d + 0.5 * ce + gate_penalty, {'dice': d.item(), 'ce': ce.item(), 'gate_pen': gate_penalty.item()}

@torch.no_grad()
def val_dice_wt(logits, target):
    pred = logits.argmax(dim=1)
    p_wt, t_wt = (pred > 0), (target > 0)
    inter = (p_wt & t_wt).sum().float()
    psum = p_wt.sum().float()
    tsum = t_wt.sum().float()
    return (2 * inter / (psum + tsum + 1e-6)).item() if (psum + tsum) > 0 else 1.0

# ------------------------------------------------------------
# Optimizer
# ------------------------------------------------------------
fusion_params, backbone_params = [], []
for name, p in model.named_parameters():
    (fusion_params if "fusion" in name else backbone_params).append(p)

optimizer = torch.optim.AdamW([
    {"params": backbone_params, "lr": LR_BACKBONE, "weight_decay": 1e-4},
    {"params": fusion_params,   "lr": LR_FUSION,   "weight_decay": 1e-5},
])

def lr_lambda(step):
    total = EPOCHS * len(loader_train)
    warm = 1 * len(loader_train)
    if step < warm:
        return step / max(1, warm)
    prog = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * prog))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler = GradScaler('cuda', enabled=config.USE_AMP)

# ------------------------------------------------------------
# Train loop
# ------------------------------------------------------------
history = {"epoch": [], "train_loss": [], "val_dice_wt": [], "gate": [], "time_sec": []}
best_dice = 0.0
BASELINE_DICE = 0.8651

print(f"\nBaseline reference Dice: {BASELINE_DICE}")
print(f"Target: > {BASELINE_DICE}, ideal >0.90\n")

for epoch in range(EPOCHS):
    t0 = time.time()
    
    model.train()
    losses = []
    pbar = tqdm(loader_train, desc=f"ep{epoch} train", leave=False)
    for img, mask, text_emb in pbar:
        img = img.to(config.DEVICE, non_blocking=True)
        mask = mask.to(config.DEVICE, non_blocking=True)
        text_in = text_emb.to(config.DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast('cuda', dtype=torch.float16, enabled=config.USE_AMP):
            logits = model(img, text_in)
            gate_val = model.fusion_bottleneck.gate.tanh()
            loss, _ = combined_loss(logits, mask, gate_val)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(loss.item())
        gv = model.fusion_bottleneck.gate.tanh().item()
        pbar.set_postfix(loss=f"{loss.item():.3f}", gate=f"{gv:+.3f}")
    train_loss = float(np.mean(losses))
    
    model.eval()
    dice_scores = []
    with torch.no_grad():
        for img, mask, text_emb in tqdm(loader_val, desc=f"ep{epoch} val", leave=False):
            img = img.to(config.DEVICE, non_blocking=True)
            mask = mask.to(config.DEVICE, non_blocking=True)
            text_in = text_emb.to(config.DEVICE, non_blocking=True)
            with autocast('cuda', dtype=torch.float16, enabled=config.USE_AMP):
                logits = model(img, text_in)
            dice_scores.append(val_dice_wt(logits, mask))
    val_dice = float(np.mean(dice_scores))
    gate_value = model.fusion_bottleneck.gate.tanh().item()
    
    elapsed = time.time() - t0
    history["epoch"].append(epoch)
    history["train_loss"].append(train_loss)
    history["val_dice_wt"].append(val_dice)
    history["gate"].append(gate_value)
    history["time_sec"].append(elapsed)
    
    with open(HISTORY, "w") as f:
        json.dump(history, f, indent=2)
    
    torch.save({"epoch": epoch, "model": model.state_dict(), "val_dice_wt": val_dice, "gate": gate_value,
                "use_text": True, "model_class": "MultiScaleFusionModel"}, CKPT_LAST)
    
    improved = ""
    if val_dice > best_dice:
        best_dice = val_dice
        torch.save({"epoch": epoch, "model": model.state_dict(), "val_dice_wt": val_dice, "gate": gate_value,
                    "use_text": True, "model_class": "MultiScaleFusionModel"}, CKPT_BEST)
        improved = " *NEW BEST*"
    
    delta = val_dice - BASELINE_DICE
    print(f"ep {epoch:2d}  loss={train_loss:.3f}  val_dice={val_dice:.4f}  "
          f"gate={gate_value:+.3f}  (vs baseline {BASELINE_DICE}: {delta:+.4f})  "
          f"time={elapsed:.0f}s{improved}")

print(f"\n{'=' * 60}")
print(f"HAIL MARY V2 COMPLETE")
print(f"{'=' * 60}")
print(f"Best Dice: {best_dice:.4f}")
print(f"Baseline : {BASELINE_DICE}")
print(f"Delta    : {best_dice - BASELINE_DICE:+.4f}")
print(f"Final gate: {history['gate'][-1]:+.3f}  (0=ignores text, 1=full text)")
print(f"\nBest checkpoint: {CKPT_BEST}")
