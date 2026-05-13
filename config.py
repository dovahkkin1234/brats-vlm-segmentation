"""
config.py

Central configuration for the entire project. All paths, hyperparameters,
and constants live here. Every other script imports from this file.

If you need to change a setting (batch size, learning rate, paths), change
it HERE and re-run. Do not hardcode values in other scripts.

Save this file at:
    C:\\Users\\shiri\\DL_Final_P\\src\\config.py
"""

from pathlib import Path

# ----------------------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------------------
# Project root (everything else is relative to this)
PROJECT_ROOT = Path(r"C:\Users\shiri\DL_Final_P")

# Data
DATA_ROOT      = PROJECT_ROOT / "data"
IMAGE_ROOT     = DATA_ROOT / "flair_brats2020"
TEXT_ROOT      = DATA_ROOT / "text_brats2020"

TRAIN_IMG_DIR  = IMAGE_ROOT / "train" / "images"
TRAIN_MASK_DIR = IMAGE_ROOT / "train" / "masks"
VAL_IMG_DIR    = IMAGE_ROOT / "val"   / "images"
VAL_MASK_DIR   = IMAGE_ROOT / "val"   / "masks"

# Output locations
OUTPUTS_DIR     = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
FIGURES_DIR     = OUTPUTS_DIR / "figures"
MANIFEST_PATH   = OUTPUTS_DIR / "manifest.csv"
CLIP_TEXT_EMB_PATH = OUTPUTS_DIR / "clip_text_embeddings.pt"

# Create output directories if they don't exist
for d in [OUTPUTS_DIR, CHECKPOINTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# DATA PROPERTIES (verified from inspection, do not change unless data changes)
# ----------------------------------------------------------------------------
VOLUME_SHAPE  = (128, 128, 128)   # (D, H, W) — depth, height, width
NUM_CLASSES   = 4                  # mask channels: bg, necrotic, edema, enhancing
IMAGE_SIZE    = 128                # 2D slice size after extraction
TOTAL_PATIENTS_IN_TEXT = 369       # text dataset patient count
PATIENT_PREFIX = "BraTS20_Training_"  # prefix in text folder names

# Patients with text but no image (dropped during preprocessing — for reference)
MISSING_PATIENTS = [5, 28, 36, 44, 61, 63, 79, 82, 86, 99, 108, 110, 122, 139,
                    142, 177, 204, 217, 233, 268, 277, 314, 317, 325, 341]


# ----------------------------------------------------------------------------
# SLICE FILTERING
# ----------------------------------------------------------------------------
# We extract 2D slices along the axial axis (axis 2 of the 128x128x128 volume).
# Only keep slices with at least this many tumor pixels (filters near-empty slices)
MIN_TUMOR_PIXELS = 50              # keep slice if tumor area >= 50 pixels


# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
# Segmentation backbone (segmentation_models_pytorch encoder name)
BACKBONE_ENCODER = "efficientnet-b4"
BACKBONE_PRETRAINED = "imagenet"

# CLIP model (HuggingFace transformers identifier)
# ViT-L/14 chosen for strongest text embeddings within the spec.
CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"
CLIP_TEXT_EMB_DIM = 768            # ViT-L/14 hidden dim
CLIP_MAX_TOKENS = 77               # CLIP's max sequence length

# Fusion mechanism
FUSION_TYPE = "cross_attention"    # "cross_attention" | "none" (for ablation)
FUSION_DIM = 512                   # internal dim of cross-attention
FUSION_HEADS = 8                   # number of attention heads


# ----------------------------------------------------------------------------
# TRAINING
# ----------------------------------------------------------------------------
BATCH_SIZE      = 16                # fits comfortably in 8GB VRAM with mixed precision (~2-3 GB peak)
NUM_WORKERS     = 2                # DataLoader workers (Windows: keep low)
EPOCHS          = 60               # total epochs (cosine schedule)
WARMUP_EPOCHS   = 3
LEARNING_RATE   = 3e-4             # peak LR (AdamW)
WEIGHT_DECAY    = 1e-4
GRAD_CLIP_NORM  = 1.0
USE_AMP         = True             # mixed precision (fp16) — required for 8GB VRAM
SEED            = 42

# Loss weights (Dice + Focal + Boundary combined)
LOSS_DICE_WEIGHT     = 1.0
LOSS_FOCAL_WEIGHT    = 0.5
LOSS_BOUNDARY_WEIGHT = 0.3


# ----------------------------------------------------------------------------
# DEVICE
# ----------------------------------------------------------------------------
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------
# CONVENIENCE FUNCTIONS
# ----------------------------------------------------------------------------
def patient_id_from_index(n: int) -> str:
    """Convert image index N to the matching text patient ID.
    
    image_0.npy -> BraTS20_Training_001
    image_367.npy -> BraTS20_Training_368
    """
    return f"{PATIENT_PREFIX}{n + 1:03d}"


def text_file_for_index(n: int) -> Path:
    """Return the .txt file path for image index N."""
    pid = patient_id_from_index(n)
    return TEXT_ROOT / pid / f"{pid}_flair_text.txt"


if __name__ == "__main__":
    # Quick sanity check when this file is run directly
    print("=" * 60)
    print("CONFIG SANITY CHECK")
    print("=" * 60)
    print(f"Project root  : {PROJECT_ROOT}")
    print(f"  exists?     : {PROJECT_ROOT.exists()}")
    print(f"Image train   : {TRAIN_IMG_DIR}")
    print(f"  exists?     : {TRAIN_IMG_DIR.exists()}")
    print(f"Text root     : {TEXT_ROOT}")
    print(f"  exists?     : {TEXT_ROOT.exists()}")
    print(f"Device        : {DEVICE}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
    print(f"Sample mapping: image_0 -> {patient_id_from_index(0)}")
    print(f"                image_367 -> {patient_id_from_index(367)}")
    print(f"                text file for image_0: {text_file_for_index(0)}")
    print(f"                  exists? : {text_file_for_index(0).exists()}")
    print("=" * 60)