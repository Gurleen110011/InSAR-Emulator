# InSAR Multi‑AOI ML Pipeline (4 Regions) — Dataset + Training README

This repo contains a **multi‑region (multi‑AOI) InSAR processing pipeline** (PyGMTSAR-based) and code to generate **patch‑based ML datasets** and train two supervised models:

- **Model‑1 (SLC → Wrapped Phase):** predict wrapped phase as **(sin, cos)** from complex SLC master/slave.
- **Model‑2 (Wrapped → Unwrapped):** predict continuous unwrapped phase from wrapped **(sin, cos)** + coherence.

---

## Repo layout (high level)

```
insar_multi_aoi_project/
├── configs/
│   ├── multi_regions.yaml
│   ├── bursts/region_0X.txt
│   └── runs/region_0X/
│       ├── data/                 # SAFE/orbits/DEM
│       ├── work/                 # GMTSAR intermediates
│       ├── outputs/              # SBAS outputs + baseline_pairs.csv
│       ├── exports_by_pair/      # per-pair NetCDFs (wrapped/unwrapped/coh)
│       ├── npz_slc_to_wrapped/   # Model‑1 patches
│       └── npz_wrapped_to_unwrapped/ (if present) # Model‑2 patches
├── insar/
│   ├── ml_model1_slc_to_wrapped_dataset.py
│   ├── ml_model2_wrapped_to_unwrapped_dataset.py
│   └── gmtsar_slc_io.py
├── scripts/run_multi_regions.py
├── train_slc_to_wrapped.py
├── train_wrapped_to_unwrapped.py
└── inference/
    ├── infer_slc_to_wrapped.py
    └── infer_wrapped_to_unwrapped.py
```

---

## 0) Environment & stability settings

Activate environment (example used in runs):
```bash
conda activate sem2
cd /scratch/10908/gurleen21/insar_gurleen/insar_multi_aoi_project
```

Recommended to avoid CPU oversubscription / Dask memory issues during **processing** runs:
```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export DASK_DISTRIBUTED__WORKER__THREADS=1
export DASK_DISTRIBUTED__WORKER__MEMORY__TARGET=0.60
export DASK_DISTRIBUTED__WORKER__MEMORY__SPILL=0.70
export DASK_DISTRIBUTED__WORKER__MEMORY__PAUSE=0.80
export DASK_DISTRIBUTED__WORKER__MEMORY__TERMINATE=0.95
```

---

## 1) Pipeline → exports → NPZ patch datasets (summary)

### 1.1 Run processing per region (PyGMTSAR)
Entry point:
```bash
python scripts/run_multi_regions.py --config configs/multi_regions.yaml --regions region_01 region_02 region_03 region_04
```

Each region produces SBAS outputs and a `baseline_pairs.csv` under:
```
configs/runs/region_0X/outputs/
```

### 1.2 Export per-pair rasters (wrapped, unwrapped, coherence)
Exports are stored per pair:
```
configs/runs/region_0X/exports_by_pair/<PAIR_ID>/*
```

### 1.3 Build NPZ patch datasets
Patch datasets are written under:
- **Model‑1:** `configs/runs/region_0X/npz_slc_to_wrapped/<PAIR_ID>/yXXXXX_xXXXXX.npz`
- **Model‑2:** `configs/runs/region_0X/npz_wrapped_to_unwrapped/<PAIR_ID>/yXXXXX_xXXXXX.npz` (or similar)

Each patch corresponds to a (y, x) tile for one interferometric **pair**.

---

## 2) Critical training rule: PAIR‑wise split (avoid leakage)

**Do not split by patch file.**  
If patches from the same **pair** land in both train and val/test, validation looks unrealistically good and generalization suffers.

✅ We split **by pair_id**, then include **all patches** from that pair in exactly one split:
- train pairs → all their patches in train
- val pairs → all their patches in val
- test pairs → all their patches in test

This is implemented in the updated training scripts.

---

## 3) Data quality filters (important)

### 3.1 Drop “empty / all‑zero” pixels (Model‑1)
For Model‑1 (SLC→wrapped), we only want to train on pixels that contain data:

- sanitize NaNs/Infs to 0
- compute magnitude of master/slave
- mark pixels invalid when:
  - master magnitude < `--min_mag` **or** slave magnitude < `--min_mag`
  - OR all 4 raw channels are exactly 0 at that pixel
- optionally drop whole patches if valid fraction < `--min_valid_frac`

### 3.2 Outliers + normalization
- Model‑1 input uses `--input_repr ifg_norm_logamp`:
  - normalized interferogram real/imag + log-amplitude channels (clipped)
- Model‑2 uses coherence-based weighting (`--coh_floor`, `--coh_weight_pow`) and clamps target (`--max_abs_y`).

### 3.3 Region balancing
With multi‑AOI data, regions can have very different patch counts.
`--balance_regions` samples/weights to prevent one region dominating.

---

## 4) Model‑1 training (SLC → wrapped phase)

### Architecture
Small U‑Net predicting 2 channels: (sin, cos) of wrapped phase.

### Loss
Default: `--loss cos` (cosine distance on unit-normalized (sin,cos)).
Optional: `l1` or `hybrid`.

### Recommended “FAST” run (target: finish within ~6–8 hours on a decent CPU/GPU allocation)
This is the most recent **reduced dataset** setup used to reduce training time:

```bash
python3 train_slc_to_wrapped.py   --runs_dir configs/runs   --regions region_01 region_02 region_03 region_04   --max_pairs_per_region 40   --max_patches_per_region 1200   --split 0.7 0.15 0.15   --epochs 30   --batch_size 8   --lr 3e-4   --weight_decay 1e-4   --input_repr ifg_norm_logamp   --loss cos   --amp   --min_mag 1e-6   --min_valid_frac 0.02   --amp_weight_pow 1.0   --amp_weight_floor 0.0   --balance_regions   --early_stop --patience 4 --min_epochs 6 --min_delta 1e-4   --reduce_on_plateau --lr_patience 2 --lr_factor 0.5 --min_lr 1e-6   --log_every 50   --out_dir checkpoints_slc2wrapped_fast_40pairs_1200patch
```

Expected dataset counts from this config (example run):
- per region: **pairs=40, patches=1200**
- combined: **train=3386, val=728, test=686**

### Longer / “fuller” run (pair-cap only)
Useful when time allows:
```bash
python3 train_slc_to_wrapped.py   --runs_dir configs/runs   --regions region_01 region_02 region_03 region_04   --max_pairs_per_region 300   --split 0.7 0.15 0.15   --epochs 120   --batch_size 8   --lr 3e-4   --weight_decay 1e-4   --input_repr ifg_norm_logamp   --loss cos   --amp   --min_mag 1e-6   --min_valid_frac 0.02   --amp_weight_pow 1.0   --balance_regions   --early_stop --patience 12 --min_delta 1e-4 --min_epochs 8   --reduce_on_plateau --lr_patience 3 --lr_factor 0.5 --min_lr 1e-6   --out_dir checkpoints_slc2wrapped_pairSplit_300cap
```

---

## 5) Model‑2 training (Wrapped → unwrapped phase)

### Architecture
U‑Net-like regression model predicting unwrapped phase (radians).

### Loss
SmoothL1/Huber + optional gradient loss (repo script option dependent).
Coherence-based pixel weighting is typically enabled.

### Recommended “FAST” run (target: finish within ~6–8 hours)
Most recent reduced setup:

```bash
python3 train_wrapped_to_unwrapped.py   --runs_dir configs/runs   --regions region_01 region_02 region_03 region_04   --max_pairs_per_region 80   --max_patches_per_region 1500   --split 0.7 0.15 0.15   --epochs 40   --batch_size 8   --lr 1e-3   --weight_decay 1e-4   --amp   --balance_regions   --coh_floor 0.05   --coh_weight_pow 2.0   --max_abs_y 70.0   --early_stop --patience 8 --min_epochs 8 --min_delta 1e-3   --reduce_on_plateau --lr_patience 2 --lr_factor 0.5 --min_lr 1e-6   --log_every 50   --out_dir checkpoints_w2u_fast_80pairs_1500patch
```

Expected dataset counts from this config (example run):
- region_01: pairs=80, patches=1500  
- region_02: pairs=80, patches=1500  
- region_03: pairs=80, patches=320  
- region_04: pairs=57, patches=57  
- combined: **train=2336, val=526, test=515** (PAIR‑wise split)

---

## 6) Practical tips to reduce training time

1) **Cap pairs**: `--max_pairs_per_region` (primary lever).
2) **Cap patches**: `--max_patches_per_region` (strongest lever on steps/epoch).
3) **Early stopping** + **ReduceLROnPlateau**: ends runs early when plateaued.
4) **Batch size**: increase if memory allows; if CPU-only, larger batches may or may not help.
5) **Workers**: tune `--num_workers` (often 4–8 is reasonable; too high can slow on shared FS).
6) **Sanity runs**: use `--max_train_steps 2 --log_every 1` to validate the loss and data path.

---

## 7) Inference / qualitative checks

After training, run inference scripts on a small set of test patches and save plots:
- `inference/infer_slc_to_wrapped.py`
- `inference/infer_wrapped_to_unwrapped.py`

This is important to verify:
- phase wrapping behavior (Model‑1)
- unwrapped continuity and error modes (Model‑2)

---

## Notes / provenance

This README consolidates and updates earlier notes:
- dataset generation summary
- per‑region runbook fixes (e.g., DEM repair and processing stability)
- training decisions: **pair-wise split**, filtering empty pixels, normalization, region balancing, early stop/scheduler
