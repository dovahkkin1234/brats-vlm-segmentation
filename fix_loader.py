"""
fix_loader.py

Patches notebooks/04_train_full.ipynb to use num_workers=0 and a larger volume cache.
This avoids the Windows worker-spawn hang.

Save at: C:\\Users\\shiri\\DL_Final_P\\fix_loader.py
Run from PowerShell:
    python fix_loader.py
"""

import json
from pathlib import Path

NB_PATH = Path("notebooks/04_train_full.ipynb")
assert NB_PATH.exists(), f"Notebook not found at {NB_PATH}"

with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

new_source = [
    "manifest = pd.read_csv(config.MANIFEST_PATH)\n",
    "clip_tokens = torch.load(config.OUTPUTS_DIR / 'clip_text_tokens.pt', map_location='cpu')\n",
    "with open(config.OUTPUTS_DIR / 'clip_patient_index.json') as f:\n",
    "    patient_to_idx = json.load(f)\n",
    "\n",
    "ds_train = BraTSSliceDataset(manifest, clip_tokens, patient_to_idx, augment=TRAIN_AUG, split='train')\n",
    "ds_val   = BraTSSliceDataset(manifest, clip_tokens, patient_to_idx, augment=None,      split='val')\n",
    "\n",
    "# Increase cache so each volume is loaded from disk only once per epoch\n",
    "ds_train._cache_max = 32\n",
    "ds_val._cache_max = 32\n",
    "\n",
    "# num_workers=0 to avoid Windows multiprocessing hangs.\n",
    "# Speed comes from the in-RAM volume cache (32 volumes * ~16 MB = ~512 MB).\n",
    "loader_train = DataLoader(\n",
    "    ds_train, batch_size=config.BATCH_SIZE, shuffle=True,\n",
    "    num_workers=0, pin_memory=True, drop_last=True,\n",
    ")\n",
    "loader_val = DataLoader(\n",
    "    ds_val, batch_size=config.BATCH_SIZE, shuffle=False,\n",
    "    num_workers=0, pin_memory=True,\n",
    ")\n",
    "\n",
    "print(f'Train batches: {len(loader_train)} (x {config.BATCH_SIZE})')\n",
    "print(f'Val   batches: {len(loader_val)}  (x {config.BATCH_SIZE})')\n",
    "print(f'Volume cache : {ds_train._cache_max} volumes per dataset')\n",
]

target_cell_idx = None
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") != "code":
        continue
    joined = "".join(cell.get("source", []))
    if "loader_train = DataLoader" in joined and "loader_val = DataLoader" in joined:
        target_cell_idx = i
        break

if target_cell_idx is None:
    raise SystemExit("Could not find DataLoader cell in notebook 04.")

nb["cells"][target_cell_idx]["source"] = new_source
nb["cells"][target_cell_idx]["outputs"] = []
nb["cells"][target_cell_idx]["execution_count"] = None

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Patched cell #{target_cell_idx} in {NB_PATH}")
print("DataLoaders now use num_workers=0 with 32-volume RAM cache.")
print("You can now open the notebook in Jupyter and Run All Cells.")