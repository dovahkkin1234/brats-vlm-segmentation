"""
verify_mapping.py

Goal:
  Confirm that the image dataset's `image_N.npy` files map sequentially to the
  text dataset's `BraTS20_Training_{N+1:03d}` patient folders.

How:
  For 5 sample patients, compute the tumor centroid from the mask and print
  the first 300 characters of the matching text description. We compare the
  tumor location (left/right, front/back, top/bottom of the brain) against
  what the text says.

Save this file at:
  C:\\Users\\shiri\\DL_Final_P\\verify_mapping.py

Then run from PowerShell (in C:\\Users\\shiri\\DL_Final_P with conda env brats active):
  python verify_mapping.py
"""

import os
import numpy as np


# --- Paths (edit only if your data lives somewhere else) ---
PROJECT_ROOT   = r"C:\Users\shiri\DL_Final_P"
TRAIN_MASK_DIR = os.path.join(PROJECT_ROOT, "data", "flair_brats2020", "train", "masks")
TEXT_DIR       = os.path.join(PROJECT_ROOT, "data", "text_brats2020")

# Sample image indices to inspect (these must exist in train; check the missing list)
SAMPLE_INDICES = [0, 1, 10, 100, 200]


def axis_label(value, low_label, high_label, mid=64):
    """Return one of low_label / 'mid' / high_label based on a centroid coord."""
    if value < mid - 5:
        return low_label
    if value > mid + 5:
        return high_label
    return "mid"


def main():
    print("=" * 70)
    print("Mapping verification: image_N.npy  <->  BraTS20_Training_(N+1)")
    print("=" * 70)

    for n in SAMPLE_INDICES:
        mask_path = os.path.join(TRAIN_MASK_DIR, f"mask_{n}.npy")
        if not os.path.exists(mask_path):
            print(f"\n[skip] mask_{n}.npy not in train (probably in val)")
            continue

        # Load mask: shape (128, 128, 128, 4), one-hot encoded
        mask = np.load(mask_path)

        # Channel 0 = background. Channels 1, 2, 3 = tumor sub-regions.
        # Combine into a single binary "tumor present" map.
        tumor = mask[..., 1:].sum(axis=-1) > 0  # shape (128, 128, 128)

        if not tumor.any():
            print(f"\n[skip] mask_{n}.npy has no tumor pixels")
            continue

        # Centroid of all tumor voxels
        coords = np.argwhere(tumor)            # (N, 3) array of (x, y, z) indices
        cx, cy, cz = coords.mean(axis=0)

        # Interpret the 3 axes. The exact convention depends on how the dataset
        # author re-oriented the volumes, so we print BOTH possible left/right
        # interpretations and let the human reader pick the right one.
        side_v1       = axis_label(cx, "LEFT side",  "RIGHT side")
        side_v2       = axis_label(cx, "RIGHT side", "LEFT side")
        frontback_v1  = axis_label(cy, "POSTERIOR (occipital/parietal)", "ANTERIOR (frontal)")
        frontback_v2  = axis_label(cy, "ANTERIOR (frontal)", "POSTERIOR (occipital/parietal)")
        topbottom     = axis_label(cz, "INFERIOR (lower)", "SUPERIOR (upper)")

        # Find the matching text description
        patient_id = f"BraTS20_Training_{n + 1:03d}"
        text_path  = os.path.join(TEXT_DIR, patient_id, f"{patient_id}_flair_text.txt")

        if not os.path.exists(text_path):
            print(f"\n[skip] No text file for {patient_id}")
            continue

        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        # Report
        print(f"\n--- image_{n}.npy  <-->  {patient_id} ---")
        print(f"Tumor centroid (x, y, z) = ({cx:.0f}, {cy:.0f}, {cz:.0f})")
        print(f"  Axis-0 (sagittal,  L/R): possibility v1 = {side_v1}    | v2 = {side_v2}")
        print(f"  Axis-1 (coronal,   A/P): possibility v1 = {frontback_v1}    | v2 = {frontback_v2}")
        print(f"  Axis-2 (axial,     I/S): {topbottom}")
        print(f"Text (first 300 chars):")
        print(f"  {text[:300]}")

    print()
    print("=" * 70)
    print("INSTRUCTIONS")
    print("=" * 70)
    print("Read each block above. The text description names the side")
    print("('right frontal lobe', 'left parietal', etc.). Compare it to:")
    print("  - Axis-0 v1 vs v2     -> tells us which way left/right goes")
    print("  - Axis-1 v1 vs v2     -> tells us which way anterior/posterior goes")
    print()
    print("If the same convention (v1 or v2) is consistent across all 5 samples,")
    print("the sequential mapping is CONFIRMED.")


if __name__ == "__main__":
    main()