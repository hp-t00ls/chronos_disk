# chronos_disk — architecture, data augmentation and experiment recap

State at 2026-11-30, branch `chronos_disk`. Complements `CHRONOS_DISK_HISTORY.md` (the commit-by-commit story up to
2026-09-29): this file is the **map** — what each file does, how the files call each other, how a training sample is
built, every augmentation that exists, and where the experiments stand.

---

## 1. The project in one paragraph

**DISK** imputes missing keypoints in animal pose-tracking data (2D/3D keypoints × time). **chronos_disk** is a
Chronos-2-style encoder added to DISK: tokens are (keypoint, time) values, attention alternates between **time**
(each keypoint along its own trajectory, RoPE positions) and **group** (all keypoints of the same frame), and the
model outputs quantiles for every position of the window in one pass (masked modelling, not autoregression). The goal
is a **foundation model for pose imputation**: pretrain on a pool of rodent datasets (**rat_FM** = PAIRS, rat7M,
rodent3D, s_DANNCE_RAT), then use it zero-shot or fine-tuned on new data (**bogna** mice, 60 Hz; also FL2, CLB,
dannce_mouse). Rule followed throughout: training methods are taken from Chronos-2 (masked NaNs, random cut points,
quantile loss, LoRA / full fine-tuning, linear LR decay), plus pose-specific augmentation.

---

## 2. Codemap — files and how they connect

### 2.1 Call graph (training)

```mermaid
flowchart TD
    CLI["python DISK/main_fillmissing.py (Hydra)<br/>DISK/conf/conf_missing.yaml + conf/network/chronos_disk.yaml"]
    CLI --> MAIN["main_fillmissing.py :: my_app"]
    MAIN --> GRP["load_group_datasets()<br/>one entry per dataset of dataset.group"]
    GRP --> LDS["dataset_utils.load_datasets()<br/>picks the h5 file + dataset class"]
    LDS --> SUP["SupervisedDataset<br/>fixed 60-frame windows (h5 'train'/'val'/'test')"]
    LDS --> TAD["TimeAugDataset<br/>random crops from h5 'fulllength_train'"]
    SUP --> PAR["ParentDataset.__getitem__ / _get_sample"]
    TAD --> PAR
    PAR --> TX["transforms.transform_x()<br/>pipeline built by init_transforms()"]
    GRP --> TF["transforms.init_transforms()"]
    TF --> TX
    MAIN --> BL["build_loaders()<br/>HoleCopiesDataset, samplers, chronos_collate_fn"]
    BL --> LOOP["training loop (main_fillmissing.py)<br/>or HF Trainer (main_fillmissing_trainer.py + trainer_integration.py)"]
    LOOP --> AM["train_fillmissing.apply_model()"]
    AM --> NET["models/transformer.py :: AlternSTTransformer<br/>blocks from models/transformer_utils.py"]
    AM --> LOSS["train_fillmissing._loss / _pinball_loss / _rmse"]
    LOOP --> CK["utils.save_checkpoint / load_checkpoint<br/>results/models/chronos_disk/train/&lt;run&gt;/"]
```

### 2.2 Call graph (evaluation)

```mermaid
flowchart LR
    T["python DISK/test_fillmissing.py<br/>DISK/conf/conf_test.yaml"] --> E["evaluate()"]
    E --> C["train_fillmissing.construct_NN_model()<br/>reads the run's .hydra config + checkpoint"]
    E --> D["load_datasets() on 'test' windows<br/>(w-0-nans, or w-all-nans if evaluate.real_gaps)"]
    E --> F["feed_forward_list()"]
    E --> B["baselines: linear / cubic / PCHIP interpolation"]
    E --> M["metrics: RMSE, MPJPE, PCK@0.01 -> mean_metrics_&lt;n&gt;_repeats.tsv<br/>results/models/chronos_disk/test/&lt;test&gt;/"]
```

### 2.3 File table

| File | Role | Called by / calls |
|---|---|---|
| `DISK/main_fillmissing.py` | Training entry point (custom loop). Resolves the dataset group, builds datasets/loaders/model/optimizer/scheduler, trains, early-stops, saves checkpoints, logs grad norms and spikes (`training.log_grad_spikes`). | Hydra CLI → `load_group_datasets`, `build_loaders`, `apply_freeze_or_lora`, `build_scheduler`, `train_fillmissing.*`, `utils.save_checkpoint` |
| `DISK/main_fillmissing_trainer.py` | Same training through the Hugging Face `Trainer` (Chronos-2's own path). | `utils/trainer_integration.py` (`DISKTrainer`, `DatasetEpochCallback`, `EpochStepScheduler`) |
| `DISK/test_fillmissing.py` | Evaluation: model vs interpolation baselines on test windows; window-length test (`evaluate.window_length`, `gap_scale`), realistic test (`evaluate.real_gaps`), frame-position reading for rate-aware models (`evaluate.model_frame_rate`), saving windows for figures (`evaluate.save_windows`). | → `construct_NN_model`, `load_datasets`, `feed_forward_list`, `window_rmse` |
| `DISK/utils/dataset_utils.py` | Data side: `load_datasets`, `ParentDataset` (sample assembly, target mask, normalisation outputs), `SupervisedDataset` (fixed windows, `min_observed` filter), `TimeAugDataset` (random crops), `HoleCopiesDataset`, samplers (`FixedSubsetSampler`, `PerDatasetDrawSampler`, `CopyNumberingSampler`), sampling maths (`dataset_shares`, `balanced_pass`, `allocate_budget`), `chronos_collate_fn` (flattens windows into keypoint rows, `group_ids`, `target_mask`). | ← `main_fillmissing`, `test_fillmissing`; → `transforms.transform_x` |
| `DISK/utils/transforms.py` | Every per-window transform (augmentation, holes, normalisation) and `init_transforms()` which builds the ordered pipeline from the config; `untransform` methods map predictions back to original coordinates. | ← `load_datasets` / `ParentDataset` |
| `DISK/utils/train_fillmissing.py` | `construct_NN_model`, `apply_model` (one forward pass, masks, target mask), losses (`_loss`, `_pinball_loss` = quantile loss, `_rmse`, per-keypoint), `feed_forward(_list)`, `compute_loss` (validation). | ← training loops, `test_fillmissing` |
| `DISK/models/transformer.py` | Models. chronos_disk = `AlternSTTransformer` made of `AlternSTBlock` (`TimeSelfAttention` with RoPE → `GroupSelfAttention` → FFN); input = coordinates + mask channel; optional rate-aware time (`network.rate_aware_time`), patching, LoRA targets. Also older DISK models (`TransformerModel`, `HierarchicalDISK`). | ← `construct_NN_model`; → `transformer_utils.py` (`ChronosRMSNorm`, `ChronosRoPE`, `ChronosMHA`, `ChronosFeedForward`) |
| `DISK/utils/utils.py` | Checkpoints (`save_checkpoint`, `load_checkpoint`), constants (`read_constant_file`, `read_constants_from_h5`), training plots. | ← everywhere |
| `DISK/conf/conf_missing.yaml` | Training config: `dataset`, `training` (loss, sampling, early stopping, scheduler, seeds), `feed_data.transforms` (all augmentations, holes, normalisation), `feed_data.time_aug`, `feed_data.real_gaps_windows`. | read by `main_fillmissing*.py` |
| `DISK/conf/network/chronos_disk.yaml` | Model config: sizes, RoPE, `rate_aware_time`, `group_attn_mode`, LoRA, `patch_size`, `freeze_time_attn`. | idem |
| `DISK/conf/conf_test.yaml` | Test config (`evaluate.*`). | `test_fillmissing.py` |
| `DISK/create_dataset.py`, `create_proba_missing_files.py` | Build the h5 datasets (`dataset_w-0-nans.h5` / `w-1-nans` / `w-all-nans`) and the hole statistics (proba missing per keypoint, gap-length distribution). | offline, `conf_create_dataset.yaml`, `conf_proba_missing_files.yaml` |
| `datasets/<name>/dataset_w-*.h5` | Per dataset: groups `train`/`val`/`test` (fixed windows, 60 frames stride 30), `fulllength_train/val/test` (whole recordings + time arrays), `metadata`. `w-0-nans`: frames with any missing keypoint removed (recordings cut there); `w-all-nans`: real missing values kept as NaN. | ← `load_datasets`, `TimeAugDataset` |
| `chronos2_exp/` | Stock Chronos-2 on DISK data (baseline, adapter). | standalone |
| `results/launch_*.sh` | One script per experiment step: training + its tests, in a `screen`. | → `main_fillmissing.py`, `test_fillmissing.py` |
| `results/plot_*.py`, `results/check_*.py`, `results/*.tsv/png/svg` | Analysis and slide figures (normalisation, gaps, draw profiles, edge quality, examples). | read h5 files and test outputs |

### 2.4 How one training sample is built (the order matters)

1. **Pick a window.** Sampler (`PerDatasetDrawSampler` with `training.sampling.train_alpha`, or plain) → dataset index.
   `SupervisedDataset` returns a fixed window; `TimeAugDataset.draw_crop` draws length, rate and start (§4.2).
2. **Read coordinates** `(T, K, 3)` from h5 (NaN where really missing if the w-all-nans file is used).
3. **`transform_x`** runs the pipeline of `init_transforms`, in this order:
   `TimeStretch` → `ViewInvariant` (if not on observed) → **`AddMissing_LengthProba`** (holes) → `ViewInvariant`
   (if on observed) → `Location` → `RandomRotation` → `Normalize` → **`NormalizeCube`** / `GlobalScale` →
   `Arcsinh` → `Swap2Kp` → `Mirror` → `ScaleJitter` → `Jitter` → `DropKeypoints`.
   Each transform gets `(x, x_supp, **kwargs)`: `x` = model input (with holes), `x_supp` = ground truth.
4. **`ParentDataset`** fills holes with the placeholder, builds `mask_holes` (1 = hidden from the model),
   `target_mask` (1 = ground truth exists; real gaps → 0, no loss), `nc_offset`/`nc_amplitude` for untransform.
5. **`chronos_collate_fn`** flattens each window into one row per keypoint, pads, builds `group_ids`
   (which rows form one skeleton/frame group), `attention_mask`, `target_mask` rows.
6. **`apply_model`** → model output (9 quantiles) at every position → **loss only on artificial holes over observed
   values** (`mask_holes × target_mask`).

---

## 3. Normalisation (not augmentation, but it shapes everything)

| Option | Config | What it does | Status |
|---|---|---|---|
| min-max window cube | `normalizecube=window`, `normalizecube_stat=minmax` | centre on the window's bounding box, divide by its largest extent | original; breaks on long windows (animal shrinks with window length: −43 % at 240 frames) |
| body / z / dataset scale | `normalizecube_stat=body`/`z`, `normalizecube=dataset` | alternatives | tried, did not help |
| **local cube** | `normalizecube_stat=local`, `normalizecube_local_seconds=1` | `local_window_box`: centre follows the 1 s box around each frame (edge blocks shifted inward), **one scale per window** = median of the 1 s box extents | **current**. Equals min-max on ≤ 1 s windows (bogna/FL2/CLB 60 frames at 60 Hz); keeps the animal's normalised size flat (±3–4 %) from 60 to 240 frames and across rates |
| ViewInvariant | `viewinvariant=plain/fixed/oriented/none`, `viewinvariant_on_observed` | rotate the body axis onto +x (SVD), sign variants | replaced by random rotation (same results, simpler) |

`NormalizeCube.scale(x)` returns the divisor it will use; `AddMissing_LengthProba` uses it (§4.3) so holes never
leave a window without a scale.

---

## 4. Data augmentation — everything that exists

### 4.1 Space augmentation (per window, training only unless stated)

| Augmentation | Config keys | Class (`transforms.py`) | What it does | Result |
|---|---|---|---|---|
| Random rotation | `rotation` (proba) | `RandomRotation` | rotate the window by a uniform angle about the vertical axis (needs `viewinvariant=none`) | kept; same as oriented ViewInvariant, simpler |
| Mirror | `mirror` (proba) | `Mirror` | reflect left↔right (y → −y); keypoints keep their rows, so the result is the mirror-image animal | part of the space-aug combo |
| Drop keypoints | `drop_keypoints`, `drop_keypoints_proba` | `DropKeypoints` | leave out keypoints without holes, so skeletons vary in composition (chronos_disk only) | part of the combo |
| Jitter | `jitter`, `jitter_proba` | `Jitter` | Gaussian noise on the **input** only (target clean), in cube units | part of the combo |
| Scale jitter | `scale_jitter` | `ScaleJitter` | multiply the window by a factor log-uniform in [1/(1+s), 1+s] after NormalizeCube (a smaller or larger animal) | available |
| Swap | `swap` | `Swap2Kp` | swap two random keypoints for a random time, for robustness to identity swaps | legacy DISK option |
| Location | `location` | `Location` | not an augmentation: stores where the animal is in its arena (body centre, heading) for a location embedding; not with rotation/mirror | option, off |

Combined result (random rotation + mirror + drop-keypoints + jitter): about **−8 % zero-shot, −4 % fine-tuned** on
bogna. Step 28 (to re-run on the final base) is that combo on top of the best time set-up.

### 4.2 Time augmentation

| Augmentation | Config keys | Where | What it does | Result |
|---|---|---|---|---|
| **Random crops (Chronos-2 random start) + length + rate** | `time_aug.enabled`, `min_length` (60), `max_length` (240), `min_rate` (15 Hz) | `TimeAugDataset.draw_crop` | per sample, independently: rate divisor `d` uniform in 1…native/15, length log-uniform 60–240 frames, start **uniform over all valid positions pooled across stretches** (Chronos-2's cut point); a crop spans `(L−1)·d+1` frames (up to 16 s at 60 Hz). Seeded by (seed, epoch, index) | kept; with local cube, error stays flat from 90 to 240 frames (1.22–1.27) where min-max breaks (6.67 at 240) |
| Time stretch | `time_stretch` | `TimeStretch` | a segment covering a fraction ≥ `time_stretch` of the window is stretched to the window's length by interpolation (slower motion, as a higher frame rate); runs first, skips windows with real missing values | superseded by time_aug |
| Rate-aware time | `network.rate_aware_time`, `time_ref_rate` | `models/transformer.py` | RoPE positions in seconds instead of frames (Moirai-style) | **dropped**: hurt 60 Hz zero-shot (spacing 0.5 outside training range); step 25 ≈ step 27 without it |
| Whole-frame gaps | `add_missing.whole_frame_proba`, `whole_frame_length` | `AddMissing_LengthProba` | one gap with every keypoint missing (MICE-style span masking) | step 24, superseded (rare in real data, ~1.5 % of windows) |

Uniform random start under-draws the ends of each stretch (a frame near an edge is covered by fewer start positions):
figures `results/draw_profile_<dataset>.png`, `draw_coverage_bogna.png`, tables `draw_profile_*.tsv`.

### 4.3 Holes and real gaps

| Mechanism | Config keys | Where | What it does |
|---|---|---|---|
| **Artificial holes** | `add_missing.*` (`pad`, `indep_keypoints`, `files`, `seed`) | `AddMissing_LengthProba` | holes drawn from the dataset's real missingness statistics (per-keypoint probability, gap-length distribution); the loss is computed on them |
| Hole copies | `training.sampling.train_hole_copies`, `val_hole_copies` | `HoleCopiesDataset` | the same window read several times with different holes |
| **Real gaps, time-aug crops** | `time_aug.real_gaps`, `time_aug.min_real` | `load_datasets` (reads `dataset_w-all-nans.h5`), `TimeAugDataset` | crops come from recordings **with** their real NaNs: masked in the input, **no loss** (as Chronos-2); recordings are no longer cut at every gap; a crop may overhang a recording end as long as `min_real` of its frames are inside (Chronos-2's padding of short contexts); a crop is redrawn if < `min_real` (default 0.75) of its frames have an observed keypoint |
| Real gaps, fixed windows | `feed_data.real_gaps_windows` | `SupervisedDataset(min_observed=…)` | fixed windows of w-all-nans with at least that share of observed frames (val/test stay gap-free) |
| Holes on real gaps | `add_missing.holes_on_real_gaps` | `AddMissing_LengthProba.__call__` | holes are added even where real gaps exist; a draw is accepted only if (1) a hole lands on an observed value, (2) something stays visible, (3) **what stays visible gives `NormalizeCube` a positive scale** (`_has_scale`, fix of 2026-11-30: before it ~0.035 % of fine-tuning samples had an empty input and targets of 3.4e38); after 20 failed draws one observed value is hidden |

Why real gaps matter (bogna training recordings): gap-free training keeps 62 % of the frames, in 9 831 stretches of
median 0.48 s; with real gaps all frames, in 316 recordings of 35–148 s (`results/stretches_gapfree_vs_gaps_bogna.tsv`,
`_rat7M.tsv`). With gap-free data, 60 % of a recording's draws are lost even for 1 s crops
(`draw_profile_gapfree_bogna.tsv`).

### 4.4 Ideas discussed, not implemented

- **TSMixup** (Chronos-1): convex mixes of 1–3 series. For skeletons: same skeleton only, mixed poses are not
  anatomical; would be tested as a short A/B (same dataset, after NormalizeCube, uneven weights).
- Uniform per-frame sampling, random-phase tiling (do not remove the edge ramp), 100 % overhang (crops down to 1 frame).

---

## 5. Training protocol ("paper protocol")

- Pretraining on rat_FM: quantile loss (9 levels), `training.sampling` with `train_alpha=0`, `epoch_steps=2658`,
  `val_windows=85048`, hole copies, early stopping (patience 30 epochs, min_delta 3e-5), seed 42.
- Fine-tuning on bogna: full fine-tuning, 1000 epochs, lr 1e-3 (`lambdalr`), no early stopping.
  For models without rate-aware time this fine-tuning breaks (steps 27, 29b) → **lr 1e-4 with linear decay**
  (Chronos-2 `fit()` schedule, step 29c).
- Tests: paper bogna test (pad [1,1], independent keypoints, hole seeds 42–44, 5 draws), realistic bogna test
  (windows with real gaps, scored only on holes over observed values), zero-shot FL2 / CLB / dannce_mouse,
  window-length test (60–240 frames, 120 frames with 4× gaps).

---

## 6. Experiment log (recent steps)

Zero-shot bogna = paper test, mean of hole seeds 42–44 unless noted.

| Step | Recipe | bogna zero-shot | FL2 | CLB | dannce_mouse | bogna fine-tuned |
|---|---|---|---|---|---|---|
| paper | original DISK model | 1.557 | | | | 0.856 |
| 16 | space augmentation | 1.429 | 0.668 | 1.805 | 1.604 | 0.832 |
| 22 | + random rotation, mild time aug, min-max | 1.452 | 0.712 | 1.680 | 1.543 | 0.825 |
| 25 | + local cube, time aug 60–240, rate-aware (tested in frame positions) | 1.370 | 0.686 | 1.693 | 1.557 | 0.823 |
| 27 | 25 without rate-aware | 1.339 | 0.684 | 1.666 | 1.623 | fine-tuning breaks (×3) |
| **29** | 27 **+ real gaps, 50 % overhang** | **1.332** | 0.687 | **1.576** | **1.555** | 29b (lr 1e-3, broke at 86 ep): 0.943; **29c (lr 1e-4 linear) running** |

Realistic bogna test (windows with real gaps): step 27 zero-shot 2.617 (seed 42), step 29 zero-shot 2.547;
step 25 fine-tuned 2.467 (seed 42), step 29b fine-tuned (84 epochs) **1.737**.
Step 29 pretraining validation: 0.03061 vs step 27's 0.03307 (−7.4 %).

Earlier real-gap A/Bs (50k steps): bogna-only training — clean +5 %, realistic **−27 %**; rat7M — clean +6 %,
realistic −6 %, transfer to bogna −36 %; bogna models zero-shot on rat7M — realistic −8 %.

---

## 7. Open items

1. Step 29c fine-tuning (lr 1e-4, linear decay) → final bogna clean + realistic numbers.
2. Step 28: space augmentation on top of the final base.
3. Second seed of the final configuration.
4. Known limitation: a keypoint missing for the whole window gets the same prediction as any other fully missing
   keypoint (no keypoint identity in chronos_disk, as in Chronos-2).
5. Optional: TSMixup A/B.

---

## 8. Where things are

- Runs: `results/models/chronos_disk/train/fixed_val_chronos_disk_<alias>_<epochs>_epochs/`
  (`main_fillmissing.log`, `model_epoch<N>`, `.hydra/`, `model_params.json`, per-dataset losses).
- Tests: `results/models/chronos_disk/test/test_<alias>_<test>/mean_metrics_<n>_repeats.tsv`.
- Launch scripts and their logs: `results/launch_step<N>_*.sh` / `.log`.
- Figures/tables for slides: `results/*.png|svg|tsv` with the script that makes them (`results/plot_*.py`).
