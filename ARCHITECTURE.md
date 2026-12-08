# chronos_disk — architecture, data augmentation and current state

State at 2026-12-08, branch `chronos_disk`. This file describes **the current code only**: what each file does, how
the files call each other, how a training sample is built, every option that exists, the current recipe and the
current results. How things got here (what replaced what, every past experiment) is in `CHRONOS_DISK_HISTORY.md`.

---

## 1. The project in one paragraph

**DISK** imputes missing keypoints in animal pose-tracking data (2D/3D keypoints × time). **chronos_disk** is a
Chronos-2-style encoder added to DISK: tokens are (keypoint, time) values, attention alternates between **time**
(each keypoint along its own trajectory, RoPE positions) and **group** (all keypoints of the same frame), and the
model outputs quantiles for every position of the window in one pass (masked modelling, not autoregression). The goal
is a **foundation model for pose imputation**: pretrain on a pool of rodent datasets (**rat_FM** = PAIRS, rat7M,
rodent3D, s_DANNCE_RAT), then use it zero-shot or fine-tuned on new data (**bogna** mice, 60 Hz; also FL2, CLB,
dannce_mouse). Training methods are taken from Chronos-2 (masked NaNs, random cut points, quantile loss, LoRA / full
fine-tuning, linear LR decay), plus pose-specific augmentation.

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
| `DISK/main_fillmissing.py` | Training entry point (custom loop). Resolves the dataset group, builds datasets/loaders/model/optimizer/scheduler, trains, early-stops, saves checkpoints, logs gradient norms per epoch. | Hydra CLI → `load_group_datasets`, `build_loaders`, `apply_lora`, `build_scheduler`, `train_fillmissing.*`, `utils.save_checkpoint` |
| `DISK/main_fillmissing_trainer.py` | Same training through the Hugging Face `Trainer` (Chronos-2's own path). | `utils/trainer_integration.py` (`DISKTrainer`, `DatasetEpochCallback`, `EpochStepScheduler`) |
| `DISK/test_fillmissing.py` | Evaluation: model vs interpolation baselines on test windows; window-length test (`evaluate.window_length`, `gap_scale`), realistic test (`evaluate.real_gaps`), frame-position reading for rate-aware models (`evaluate.model_frame_rate`), saving windows for figures (`evaluate.save_windows`), smaller skeletons (`evaluate.keep_keypoints`: each window keeps n keypoints, those with a hole + random others, removed before normalisation by `SubsetKeypoints`), at most n windows per test (`evaluate.max_windows`). Uncertainty (mu_sigma and quantile models): a Gaussian σ per point (`predictive_interval`: μ ± σ, or (q0.9 − q0.1)/2.563, interval ends untransformed to the predictions' coordinates) → `correlation_metrics_<n>_repeats.tsv` (Pearson r window RMSE vs uncertainty, share within 2σ, Gaussian NLL mean / median), plus scores read from each model's own quantiles (`predictive_quantiles`: the quantile model's levels, or μ + σΦ⁻¹(q) on Chronos-2's 21 levels): `quantile_loss` (Chronos' WQL on levels 0.1–0.9 without the division by Σ\|y\|, ≈ CRPS, in the data's units), `coverage_<c>` / `width_<c>` of the central 20/40/60/80/90/98 % intervals (NaN when the model has no such quantiles). | → `construct_NN_model`, `load_datasets`, `feed_forward_list`, `window_rmse` |
| `DISK/utils/dataset_utils.py` | Data side: `load_datasets`, `ParentDataset` (sample assembly, target mask, normalisation outputs), `SupervisedDataset` (fixed windows, `min_observed` filter), `TimeAugDataset` (random crops), `HoleCopiesDataset`, samplers (`FixedSubsetSampler`, `PerDatasetDrawSampler`, `CopyNumberingSampler`), sampling maths (`dataset_shares`, `balanced_pass`, `allocate_budget`), `chronos_collate_fn` (flattens windows into keypoint rows, `group_ids`, `target_mask`). | ← `main_fillmissing`, `test_fillmissing`; → `transforms.transform_x` |
| `DISK/utils/transforms.py` | Every per-window transform (augmentation, holes, normalisation) and `init_transforms()` which builds the ordered pipeline from the config; `untransform` methods map predictions back to original coordinates. | ← `load_datasets` / `ParentDataset` |
| `DISK/utils/train_fillmissing.py` | `construct_NN_model`, `apply_model` (one forward pass, masks, target mask), losses (`_loss`, `_pinball_loss` = quantile loss, `_gaussian_nll` = mu_sigma loss, `_rmse`, per-keypoint), `feed_forward(_list)` (the input is fed as is, no time shift), `compute_loss` (validation). | ← training loops, `test_fillmissing` |
| `DISK/models/transformer.py` | Models. chronos_disk = `AlternSTTransformer` made of `AlternSTBlock` (`TimeSelfAttention` with RoPE → `GroupSelfAttention` → FFN); input = coordinates + mask channel; optional rate-aware time (`network.rate_aware_time`), patching, LoRA targets. Also the original DISK model (`TransformerModel`). | ← `construct_NN_model`; → `transformer_utils.py` (`ChronosRMSNorm`, `ChronosRoPE`, `ChronosMHA`, `ChronosFeedForward`) |
| `DISK/utils/utils.py` | Checkpoints (`save_checkpoint`, `load_checkpoint`), constants (`read_constant_file`, `read_constants_from_h5`), training plots. | ← everywhere |
| `DISK/conf/conf_missing.yaml` | Training config: `dataset`, `training` (loss, sampling, early stopping, scheduler, seeds), `feed_data.transforms` (holes, location, swap), `feed_data.normalize`, `feed_data.real_gaps`, `feed_data.space_aug`, `feed_data.time_aug`, `feed_data.real_gaps_windows`. Its defaults are **not** the current recipe: the launch scripts set it (§5). | read by `main_fillmissing*.py` |
| `DISK/conf/network/chronos_disk.yaml` | Model config: sizes, RoPE, `rate_aware_time`, `group_attn_mode`, LoRA (`lora.rank`, default null = full fine-tuning), `patch_size`. | idem |
| `DISK/conf/conf_test.yaml` | Test config (`evaluate.*`). | `test_fillmissing.py` |
| `DISK/conf/conf_create_dataset_calms21.yaml`, `conf_missing_calms21.yaml`, `conf_test_calms21.yaml` | Templates: build, train and test chronos_disk on one npz dataset (CalMS21) the original DISK way (fixed windows, view-invariant + min-max cube, L1, early stopping, no augmentation) with real gaps in training (`--config-name`). | `main_fillmissing.py`, `test_fillmissing.py` |
| `DISK/create_dataset.py`, `create_proba_missing_files.py` | Build the h5 datasets (`dataset_w-0-nans.h5` / `w-1-nans` / `w-all-nans`) and the hole statistics (proba missing per keypoint, gap-length distribution). | offline, `conf_create_dataset.yaml`, `conf_proba_missing_files.yaml` |
| `datasets/<name>/dataset_w-*.h5` | Per dataset: groups `train`/`val`/`test` (fixed windows, 60 frames stride 30), `fulllength_train/val/test` (whole recordings + time arrays), `metadata`. `w-0-nans`: frames with any missing keypoint removed (recordings cut there); `w-all-nans`: real missing values kept as NaN. | ← `load_datasets`, `TimeAugDataset` |
| `chronos2_exp/` | Stock Chronos-2 on DISK data (baseline, adapter). | standalone |
| `results/plot_*.py`, `results/*.png/svg/tsv` | Slide figures, each with the script that makes it and the table it plots. | read h5 files and test outputs |
| `results/measure_no_context_holes_training.py` | Share of scored hole values with no other keypoint visible, training vs test (whole-frame gaps question). | reads h5 files |
| `results/archive/` | Summary tables of every test run so far (`<test>/mean_metrics_*`, `correlation_metrics_*`, `length_hole_metrics_*`; index `all_tests.tsv`, one row per test × method; summary tables `table4_bogna.tsv`, `disk_vs_chronos_single_dataset.tsv`) and the config + losses of deleted training runs (`train/<run>/`). | read only |

### 2.4 How one training sample is built (the order matters)

1. **Pick a window.** Sampler (`PerDatasetDrawSampler` with `training.sampling.train_alpha`, or plain) → dataset index.
   `SupervisedDataset` returns a fixed window; `TimeAugDataset.draw_crop` draws length, rate and start (§4.2).
2. **Read coordinates** `(T, K, 3)` from h5 (NaN where really missing if the w-all-nans file is used).
3. **`transform_x`** runs the pipeline of `init_transforms`, in this order:
   **`AddMissing_LengthProba`** (holes) → `ViewInvariant` (on the observed values only) →
   `Location` → `RandomRotation` → `Normalize` → **`NormalizeCube`** / `GlobalScale` →
   `Arcsinh` → `Swap2Kp` → `Mirror` → `ScaleJitter` → `Jitter` → `DropKeypoints`.
   Each transform gets `(x, x_supp, **kwargs)`: `x` = model input (with holes), `x_supp` = ground truth.
4. **`ParentDataset`** fills holes with the placeholder, builds `mask_holes` (1 = hidden from the model),
   `target_mask` (1 = ground truth exists; real gaps → 0, no loss), `nc_offset`/`nc_amplitude` for untransform.
5. **`chronos_collate_fn`** flattens each window into one row per keypoint, pads, builds `group_ids`
   (which rows form one skeleton/frame group), `attention_mask`, `target_mask` rows.
6. **`apply_model`** → model output (9 quantiles) at every position → **loss only on artificial holes over observed
   values** (`mask_holes × target_mask`).

---

## 3. Normalisation: `feed_data.normalize`

| Option | Config | What it does | In the recipe |
|---|---|---|---|
| **local cube** | `cube.scope=window`, `cube.mode=local`, `cube.local_seconds=1` | `local_window_box`: centre follows the 1 s box around each frame (edge blocks shifted inward), **one scale per window** = median of the 1 s box extents. Equals min-max on ≤ 1 s windows; keeps the animal's normalised size flat (±3–4 %) from 60 to 240 frames and across rates | **yes** |
| min-max window cube | `cube.mode=minmax` (config default) | centre on the window's bounding box, divide by its largest extent; the animal shrinks with window length (−43 % at 240 frames) | no |
| body / z scale, dataset cube | `cube.mode=body` / `z`, `cube.scope=dataset` | scale from the body length / z-score; one cube per dataset | no |
| arcsinh | `cube.arcsinh` | compress large values after the cube | no |
| per-axis min-max | `per_axis` | each axis to [−1, 1] on its own (the original DISK `normalize`); distorts proportions | no |
| ViewInvariant | `viewinvariant=plain/smart/none` (default `plain`); runs after the holes, on the observed values only | centre on the middle frame and rotate its body axis (SVD) onto +x; `plain`: front/back sign arbitrary (original DISK); `smart`: sign from the pose, using which keypoints each dataset's straight walks show to be in front | no (`none`; random rotation instead) |

`NormalizeCube.scale(x)` returns the divisor it will use; `AddMissing_LengthProba` uses it (§4.3) so holes never
leave a window without a scale.

---

## 4. Data augmentation — every option in the code

### 4.1 Space augmentation (per window, training only): `feed_data.space_aug`, on only with `enabled: true`

| Augmentation | Config keys | Class (`transforms.py`) | What it does | In the recipe |
|---|---|---|---|---|
| Random rotation | `rotation` (proba) | `RandomRotation` | rotate the window by a uniform angle about the vertical axis (needs `viewinvariant=none`) | **yes** (1) |
| Mirror | `mirror` (proba) | `Mirror` | reflect left↔right (y → −y); keypoints keep their rows, so the result is the mirror-image animal | no (time + space arm: 0.5) |
| Drop keypoints | `drop_keypoints.proba_keypoint`, `.proba_window` | `DropKeypoints` | leave out keypoints without holes, so skeletons vary in composition (chronos_disk only) | no (time + space arm: 0.2 / 0.3) |
| Jitter | `jitter.sigma`, `jitter.proba` | `Jitter` | Gaussian noise of std sigma on the **input** only (target clean), in cube units, on a share proba of the windows | no |
| Scale jitter | `jitter.scale` | `ScaleJitter` | multiply the window by a factor log-uniform in [1/(1+s), 1+s] after NormalizeCube | no |
| Swap | `transforms.swap` | `Swap2Kp` | swap two random keypoints for a random time (robustness to identity swaps); also applies to test windows, so it sits in `transforms` | no |
| Location | `transforms.location` | `Location` | stores where the animal is in its arena (body centre, heading) for a location embedding; not with rotation/mirror | no |

Measured effect (augmentation arms, §6): space augmentation (rotation + mirror + drop keypoints) on top of time
augmentation changes zero-shot bogna by −0.5 % paper / −3 % realistic, fine-tuned by < 1 %.

### 4.2 Time augmentation: `feed_data.time_aug`

| Augmentation | Config keys | Where | What it does | In the recipe |
|---|---|---|---|---|
| **Random crops (Chronos-2 random start) + length + rate** | `time_aug.enabled`, `min_length`, `max_length`, `min_rate`, `rate_draw`, `max_upsample` | `TimeAugDataset.draw_crop` | per sample, independently: rate divisor `d` uniform in 1…native/`min_rate` (`rate_draw=divisor`; `interpolate`: any rate log-uniform in [`min_rate`, native × `max_upsample`], frames linearly interpolated, NaN next to a real gap; not a Chronos-2 method, not in the recipe), length log-uniform `min_length`–`max_length` frames, start **uniform over all valid positions pooled across stretches** (Chronos-2's cut point); a crop spans `(L−1)·d+1` frames. Seeded by (seed, epoch, index) | **yes** (60–240 frames, 15 Hz) |
| Rate-aware time | `network.rate_aware_time`, `time_ref_rate`; test: `evaluate.model_frame_rate` | `models/transformer.py` | RoPE positions in seconds instead of frames (Moirai-style) | no |
| Rate token / relative timestamps | `network.rate_embedding`, `rate_embedding_ref`, `network.relative_timestamp` | `models/transformer.py` | a frame-rate token; timestamps relative to the window | no |

Uniform random start under-draws the ends of each stretch (a frame near an edge is covered by fewer start positions):
`results/draw_profile_<dataset>.png`, `draw_coverage_bogna.png`, `draw_profile_*.tsv`.

### 4.3 Holes and real gaps

| Mechanism | Config keys | Where | What it does | In the recipe |
|---|---|---|---|---|
| **Artificial holes** | `add_missing.*` (`pad`, `indep_keypoints`, `files`, `seed`) | `AddMissing_LengthProba` | holes drawn from the dataset's real missingness statistics (per-keypoint probability, gap-length distribution); the loss is computed on them | **yes** |
| Hole padding | `add_missing.pad` ([before, after]) | `AddMissing_LengthProba` | frames kept free of artificial holes: training [1, 0], paper test [1, 1]. With real gaps the pad is counted from each keypoint's own observed frames (its first pad[0] / last pad[1] observed frames are never holes), so a keypoint coming back after a real gap keeps a visible frame and no hole is ever blind | **yes** |
| Hole copies | `training.sampling.train_hole_copies`, `val_hole_copies` | `HoleCopiesDataset` | the same window read several times with different holes | **yes** |
| Whole-frame gaps | `add_missing.whole_frame_proba`, `whole_frame_length` | `AddMissing_LengthProba` | one gap with every keypoint missing (MICE-style span masking), length uniform in `whole_frame_length` frames | **yes** (0.02, 4–40 frames) |
| **Real gaps, time-aug crops** | `feed_data.real_gaps.enabled`, `.min_observed_frames` (with `time_aug.enabled`) | `load_datasets` (reads `dataset_w-all-nans.h5`; h5 only, like `time_aug`), `TimeAugDataset` | crops come from recordings **with** their real NaNs: masked in the input, **no loss** (as Chronos-2); a crop may overhang a recording end as long as `min_observed_frames` of its frames are inside (Chronos-2's padding of short contexts); a crop is redrawn if < `min_observed_frames` of its frames have an observed keypoint | **yes** (pretraining, 0.5) |
| Real gaps, fixed windows | `feed_data.real_gaps.enabled`, `.min_observed_frames` (without `time_aug`) | `SupervisedDataset(min_observed=…)` | fixed windows of w-all-nans (`dataset_w-all-nans.h5` group `train`, or `train_dataset_w-all-nans.npz`) with at least that share of observed frames (val/test stay gap-free) | **yes** (fine-tuning, 0.5) |
| Holes on real gaps | on with `feed_data.real_gaps.enabled` (training) or `evaluate.real_gaps` (test) | `AddMissing_LengthProba.__call__` | holes are added even where real gaps exist; a draw is accepted only if (1) a hole lands on an observed value, (2) something stays visible, (3) what stays visible gives `NormalizeCube` a positive scale (`_has_scale`); after 20 failed draws one observed value is hidden | **yes** (with real gaps) |

Why real gaps matter (bogna training recordings): gap-free training keeps 62 % of the frames, in 9 831 stretches of
median 0.48 s; with real gaps all frames, in 316 recordings of 35–148 s (`results/stretches_gapfree_vs_gaps_bogna.tsv`,
`_rat7M.tsv`).

### 4.4 Ideas not implemented

- **TSMixup** (Chronos-1): convex mixes of 1–3 series. For skeletons: same skeleton only, mixed poses are not
  anatomical; would be tested as a short A/B (same dataset, after NormalizeCube, uneven weights).
- Uniform per-frame sampling, random-phase tiling (do not remove the edge ramp), 100 % overhang (crops down to 1 frame).

---

## 5. Current recipe

The defaults of `conf_missing.yaml` are not the recipe: set it with these overrides (the `.hydra/overrides.yaml` of
`results/models/chronos_disk/train/fixed_val_chronos_disk_step32_wholeframe002_len4-40_ep40_seed42_rat_FM_40_epochs/` has the full
command, with the older key names: `feed_data.transforms.viewinvariant`, `.normalizecube*` are now
`feed_data.normalize.viewinvariant`, `.cube.scope` / `.mode` / `.local_seconds` / `.arcsinh` (§3); `feed_data.transforms.rotation`, `.mirror`, `.scale_jitter` (now `jitter.scale`),
`.jitter` + `.jitter_proba`, `.drop_keypoints` + `.drop_keypoints_proba` are under `feed_data.space_aug` (which also
needs `enabled=true`) (§4); `feed_data.time_aug.real_gaps` + `.min_real` and
`feed_data.real_gaps_windows` are `feed_data.real_gaps.enabled` + `.min_observed_frames`, which also turns on
`holes_on_real_gaps` (§4.3)):

```
network=chronos_disk dataset.group=[PAIRS_60_stride30_30Hz,rat7M_60_stride30_30Hz_like_in_paper,rodent3D_60_stride30_30Hz,s_DANNCE_RAT_60_stride30_50Hz]
training.loss.type=quantile training.loss.quantile_levels=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
training.sampling.enabled=true training.sampling.train_alpha=0 training.sampling.val_alpha=0 training.sampling.epoch_steps=2658
training.sampling.val_windows=85048 training.sampling.train_hole_copies=true training.sampling.val_hole_copies=true training.fixed_val=true
feed_data.normalize.viewinvariant=none feed_data.normalize.cube.scope=window feed_data.normalize.cube.mode=local
feed_data.normalize.cube.local_seconds=1 feed_data.space_aug.enabled=true feed_data.space_aug.rotation=1
feed_data.time_aug.enabled=true feed_data.time_aug.min_length=60 feed_data.time_aug.max_length=240 feed_data.time_aug.min_rate=15
feed_data.real_gaps.enabled=true feed_data.real_gaps.min_observed_frames=0.5
feed_data.transforms.add_missing.whole_frame_proba=0.02 feed_data.transforms.add_missing.whole_frame_length=[4,40]
```

- **Pretraining on rat_FM:** quantile loss on 9 levels (0.1–0.9, pinball), `viewinvariant=none`, local cube (1 s),
  `rotation=1`, time-aug crops 60–240 frames down to 15 Hz, real gaps (`real_gaps.enabled=true`, `min_observed_frames=0.5`), whole-frame gaps (2 % of windows, 4–40 frames), `training.sampling` with `train_alpha=0`, `epoch_steps=2658`, `val_windows=85048`,
  hole copies, `fixed_val`, seed 42. Comparisons: 40–50 epochs without early stopping (short runs, only gaps > 5 %
  count); full run: early stopping (patience 30 epochs, min_delta 3e-5).
- **Fine-tuning on bogna:** full fine-tuning (`network.lora.rank=null`), lr 1e-4 with linear decay (Chronos-2 `fit()`
  schedule), on real-gap windows (`real_gaps.enabled=true`, `min_observed_frames=0.5`), no early stopping, 100 epochs.
- **Output head:** quantiles + pinball loss (Chronos-2). Also in the code: `training.mu_sigma=true` (with
  `loss.type=l1`), original DISK's Gaussian head: `out_proj` gives (μ, σ) per coordinate (σ through squareplus),
  Gaussian NLL weighted by σ^β (`beta_mu_sigma`); not a Chronos-2 method, not in the recipe.
- **Tests:** paper bogna test (pad [1,1], independent keypoints, hole seeds 42–44, 5 draws), realistic bogna test
  (windows with real gaps, scored only on holes over observed values), in-domain rat_FM test sets (seed 42,
  ≤ 20 000 windows), zero-shot FL2 / CLB / dannce_mouse, window-length test (60–240 frames, 120 frames with 4× gaps),
  smaller skeletons (`evaluate.keep_keypoints`).

---

## 6. Current results

RMSE, zero-shot bogna paper / realistic = mean of hole seeds 42–44 × 5 draws. Every past step:
`CHRONOS_DISK_HISTORY.md` (Phases 7–9).

**Current recipe, 40-epoch pretraining (step 32)**, `results/temp_tsv/step32_wholeframe_long.tsv`:

| Test | chronos_disk | linear interpolation |
|---|---|---|
| bogna paper | 1.134 | 5.195 |
| bogna realistic | 1.505 | 5.904 |
| rat7M | 5.610 | 15.381 |
| rodent3D | 1.815 | 8.991 |
| s_DANNCE_RAT | 2.337 | 9.161 |
| PAIRS | 1.359 | 4.533 |

Hole values with no other keypoint visible (realistic bogna, seed 42, n = 390): 21.5 mm vs 19.7 mm for linear
interpolation, and 11.4 vs 2.9 mm on runs ≤ 10 frames (`results/temp_tsv/step32_no_context_holes.tsv`): the model
barely uses the keypoint's own trajectory when the whole skeleton is hidden.

Calibration, measured on step 30's model (same recipe without whole-frame gaps): its own 80 % interval holds 79–86 % of in-domain hole values and 71–73 % on bogna (domain shift).

**Augmentation arms, 50-epoch pretraining + 100-epoch bogna fine-tuning** (`results/temp_tsv/combo_aug_v2.tsv`;
baseline = no augmentation, min-max cube; the paper's chronos_disk model: 1.557 zero-shot, 0.856 fine-tuned):

| Arm | zero-shot bogna paper | realistic (seeds 42, 43) | FL2 | CLB | dannce_mouse | fine-tuned paper | fine-tuned realistic (seed 42) |
|---|---|---|---|---|---|---|---|
| baseline | 1.296 | 1.594 | 0.600 | 1.630 | 1.480 | 0.894 | 1.061 |
| time + space | 1.116 | 1.253 | 0.526 | 1.415 | 1.340 | 0.832 | 0.946 |
| time | 1.122 | 1.292 | 0.548 | 1.450 | 1.344 | 0.837 | 0.946 |
| space | 1.152 | 1.406 | 0.560 | 1.512 | 1.467 | 0.883 | 1.023 |

**Running:** step 33 (`results/launch_step33_interpolate_rate.sh`), crops at any frame rate
(`time_aug.rate_draw=interpolate`, rates in [15 Hz, native] and in [15 Hz, 1.2 × native]) against step 32.

---

## 7. Open items

1. Space augmentation in the recipe or not (time + space vs time: < 1 % apart except realistic zero-shot −3 %).
2. Holes with no visible context: still worse than linear interpolation after whole-frame gaps (−16 %, step 32); try a
   higher `whole_frame_proba`, or another way to make time attention carry the keypoint's own trajectory.
3. Second seed of the final configuration.
4. Known limitation: a keypoint missing for the whole window gets the same prediction as any other fully missing
   keypoint (no keypoint identity in chronos_disk, as in Chronos-2).
5. Optional: TSMixup A/B.
6. Real gaps: does the small-skeleton gain survive fine-tuning (e.g. rat7M pair fine-tuned on FL2)?
7. Quantile head: 9 vs 21 levels, calibration after bogna fine-tuning, a second seed.
8. Fine-tuned bogna (0.832, time + space) is still close to the paper's chronos_disk model (0.856; from scratch on bogna 0.864).
9. Step 33: do interpolated rates (and moderate upsampling) help zero-shot transfer?

---

## 8. Where things are

- Runs: `results/models/chronos_disk/train/fixed_val_chronos_disk_<alias>_<epochs>_epochs/`
  (`main_fillmissing.log`, `model_epoch<N>`, `.hydra/`, `model_params.json`, per-dataset losses).
- Tests: `results/models/chronos_disk/test/test_<alias>_<test>/mean_metrics_<n>_repeats.tsv`.
- Kept runs: the final augmentation arms (`combo_*_v2`), the paper's (`rat_FM_alpha0_hc_quantile9_*`, bogna scratch
  `*_scratch_quantile9_full*`, `step16_paper_aug_*`, tests `test_table4_*`, `test_baselines_pad11_*`), the single-dataset
  trainings (`disk_vs_safari_*`, chronos_disk and `results/models/transformer/`), and steps 30–32. Numbers of every
  other run: `results/archive/`.
- Checkpoints trained before 2026-12-03 must be tested with the frozen code in
  `/home/hippolyte/projects/my_DISK_frozen_shift/` (why: `CHRONOS_DISK_HISTORY.md`, metrics-affecting change 6):
  `PYTHONPATH=/home/hippolyte/projects/my_DISK_frozen_shift python /home/hippolyte/projects/my_DISK_frozen_shift/DISK/test_fillmissing.py ...`
  from the repo root.
- Figures/tables for slides: `results/*.png|svg|tsv` with the script that makes them (`results/plot_*.py`).
