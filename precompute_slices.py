"""
precompute_slices.py

Pre-extracts every (patient, slice_idx) tumor slice from the 3D volumes
to its own tiny .npz file. This eliminates the data loading bottleneck:
instead of loading a 32 MB volume per __getitem__, we load a 64 KB file.

Expected speedup: 14x+ (from ~5 sec/iter to ~0.3 sec/iter).

Save at: C:\\Users\\shiri\\DL_Final_P\\precompute_slices.py
Run from PowerShell (with brats env active):
    cd C:\\Users\\shiri\\DL_Final_P
    python precompute_slices.py

Total runtime: ~5-10 minutes for ~21,000 slices.
Disk usage: ~1.5 GB.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import config

from tqdm import tqdm


SLICE_CACHE_DIR = config.OUTPUTS_DIR / "slice_cache"
SLICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

print(f"Cache directory: {SLICE_CACHE_DIR}")
print(f"Reading manifest from {config.MANIFEST_PATH}")

manifest = pd.read_csv(config.MANIFEST_PATH)
print(f"Total slices to precompute: {len(manifest):,}")

# Group by (image_index, split) so we load each volume ONLY ONCE total
groups = manifest.groupby(["image_index", "split"])
print(f"Total volumes to read: {len(groups)}")

# For each volume: load it once, extract all needed slices, save them as .npz
written = 0
skipped = 0

for (image_index, split), group_df in tqdm(groups, desc="Precomputing slices"):
    img_dir  = config.TRAIN_IMG_DIR  if split == "train" else config.VAL_IMG_DIR
    mask_dir = config.TRAIN_MASK_DIR if split == "train" else config.VAL_MASK_DIR
    
    # Load the full volume once
    image = np.load(img_dir / f"image_{image_index}.npy").astype(np.float32)
    mask_onehot = np.load(mask_dir / f"mask_{image_index}.npy").astype(np.uint8)
    mask = mask_onehot.argmax(axis=-1).astype(np.uint8)   # uint8 saves space (values 0-3)
    
    # Extract every requested slice
    for _, row in group_df.iterrows():
        z = int(row["slice_idx"])
        out_path = SLICE_CACHE_DIR / f"{split}_img{image_index:03d}_z{z:03d}.npz"
        
        if out_path.exists():
            skipped += 1
            continue
        
        img_slice  = image[:, :, z]                         # (128, 128) float32, in [0, 1]
        mask_slice = mask [:, :, z]                          # (128, 128) uint8 in {0,1,2,3}
        
        # Save as compressed npz (small files)
        np.savez_compressed(out_path, image=img_slice, mask=mask_slice)
        written += 1

print(f"\nDone.")
print(f"  written: {written:,}")
print(f"  skipped (already existed): {skipped:,}")

# Quick check
sample_files = list(SLICE_CACHE_DIR.glob("*.npz"))[:3]
print(f"\nSample files (first 3):")
for f in sample_files:
    d = np.load(f)
    print(f"  {f.name}  image{tuple(d['image'].shape)} mask{tuple(d['mask'].shape)}  size={f.stat().st_size/1024:.1f}KB")

total_size = sum(f.stat().st_size for f in SLICE_CACHE_DIR.glob("*.npz")) / 1e9
print(f"\nTotal cache size: {total_size:.2f} GB")
print(f"Cache location  : {SLICE_CACHE_DIR}")