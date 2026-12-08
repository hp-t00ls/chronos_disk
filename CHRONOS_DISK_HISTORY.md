# chronos_disk — evolution report

Branch `chronos_disk`, 2026-06-02 → 2026-09-29 (66 first-parent commits since the first one, 88 ahead of `main`,
counted at `afa2081`). Built from `git log` and `git diff` between the key commits. Net change over the period in
`DISK/` + `chronos2_exp/` (`git diff ee85686^ afa2081`): **58 files, +16 977 / −1 779 lines**.

**One-line summary:** chronos_disk started as a Chronos-2-style alternating time/group-attention encoder bolted onto DISK,
then became a multi-skeleton, mixed 2D/3D, multi-dataset training system with its own losses, sampling, reproducibility
guarantees and run-comparison tooling -- and, with rat_FM, a pre-trained model that transfers to new data by LoRA
fine-tuning.

---

## Timeline at a glance

| Phase | Dates | Theme |
|---|---|---|
| 0. Genesis | 06-02 → 06-09 | Chronos-2 architecture ported into DISK; mask handling and RoPE experiments |
| 1. Simplification | 06-26 → 07-07 | No RoPE, FLOPs tooling, group-id masking on flattened keypoint rows |
| 2. Heterogeneous data | 07-20 → 08-14 | Many new datasets, mixed 2D+3D groups, reproducibility, speed |
| 3. Data integrity | 09-02 | Leakage fixes, config cleanup |
| 4. Chronos-2 fidelity | 09-18 → 09-21 | Quantile loss, patch embedding, HF Trainer, group-attention modes |
| 5. Measurement | 09-24 → 09-25 | Fixed eval holes, balanced sampling, one RMSE/loss, run comparison |
| 6. Transfer | 09-28 → 09-29 | rat_FM → bogna by LoRA, transfer-aware cost records, resumes that continue |
| 7. Real gaps | 12-03 → 12-04 | When does pretraining with real missing values transfer better? Below the pretraining context |
| 8. Output head | 12-04 → 12-06 | Gaussian NLL head (original DISK) vs quantile head: same accuracy, better uncertainty |
| 9. Augmentation, normalisation, time | 10 → 12-08 | Steps 16–32: space and time augmentation, local cube, rate-aware time dropped, fine-tuning lr, augmentation arms, whole-frame gaps |
| 10. Archive | 09 → 12 | Paper model and Table 4, LoRA, train_alpha, hole copies, ViewInvariant, location, steps 17–26, time-only blocks, chronos_disk vs DISK per dataset |

---

## Phase 0 — Genesis (2026-06-02 → 06-09)

**`ee85686` (06-02) "chronos2 inference test with or without auto-reg, first version of chronos_disk"**

- `chronos2_exp/` appears: `chronos2_disk_adapter.py`, `chronos2_disk_inference.py` (1 119 lines),
  `sweep_pad_before.py`, `forecasting_chronos_2.py`. This is the baseline experiment: run stock Amazon Chronos-2 on DISK
  data (imputation with/without autoregression, padding sweep) so chronos_disk has something to be compared against.
- `DISK/models/transformer.py` gains (diff, +267 lines) the Chronos-2 building blocks, imported from `transformer_utils`
  (`ChronosRMSNorm`, `ChronosMHA`, `ChronosFeedForward`):
  - `TimeSelfAttention` (RMSNorm + MHA **with RoPE**), `GroupSelfAttention` (same, no RoPE),
  - `AlternSTBlock` = time attention → group attention → FFN,
  - `AlternSTTransformer`: tokens are flattened `(B, T*K, D)`; time mask restricts each token to the same keypoint,
    group mask restricts to the same timestep **and only observed tokens** (the missing mask is injected *into attention*).
- Same commit also holds the first `HierarchicalDISK` (per-keypoint encoder W0 + skeleton transformer W1) with a debug
  identity pass-through — an abandoned side branch of ideas, not part of chronos_disk proper.
- Several `transforms_fixed_VI*.py` / `rotated_dataset_*.py` variants land here (dataset-rotation experiments).

**06-03 → 06-09 — the mask and RoPE question**

- `28cadf3`: queries only from the same id group.
- `bfe1341` "without rope ??": time attention switches to **absolute time embeddings** (−82/+49 lines).
- `675f3b4` (06-04): the big design decision. Diff:
  ```
  - self.given_emb = nn.Embedding(2, d_model)        # mask embedding, added to tokens
  - hardcoded group_time_mask built from missing_mask inside each block
  + in_proj = nn.Linear(input_size + 1, d_model)     # mask concatenated as a 4th channel (early fusion)
  + group_attn(x_space, attention_mask=None)         # "the model must learn to distribute attention"
  ```
  The missing mask moves from **attention masking / embedding** to **an input channel**.
- `bb19cd8` (06-09): `network.use_rope` flag and `freeze_time_attn` (freeze pretrained Chronos time attention,
  train only group attention), plus checkpoint plumbing in `main_fillmissing.py` / `utils.py`.

## Phase 1 — Simplification and group IDs (2026-06-26 → 07-07)

**`84f8f5f` (06-26) "chronos disk first step (no ROPE, no Effective Batch)"**

- New `DISK/compute_flops.py` (305 lines) and `CLI_compute_flops`: FLOPs become a first-class metric (used later for comparison).
- `transformer.py` diff: the 4th mask channel and `freeze_time_attn` are **removed again** (`in_proj` back to `input_size`),
  absolute embeddings only built `if not use_rope`. `HierarchicalDISK` takes `cfg`.
  *(Correction: the mask channel didn't stay gone. It came back as a config-controlled feature —
  `feed_data.mask` decides whether the hole mask is concatenated to the coordinates before `in_proj`,
  with `input_size = divider + int(feed_data.mask)` set accordingly in `train_fillmissing.py`. It's a
  live input channel today, gated by a flag rather than hardcoded, not something the architecture lost.)*

**`fd091d8` (07-07) "chronos_disk no RoPe yes Group ID !"** — the structural rewrite.

Before: `x` is `(B, T*K, D)`, reshaped to `(B*K, T, D)` and `(B*T, K, D)` inside the block, so every sample must have the same K.
After: `x` is `(N_tokens, T, D)`, **one row per (window, keypoint)**, and a `group_ids` vector says which rows belong to the
same skeleton:
```
group_mask = group_ids[:, None] == group_ids[None, :]      # (BK, BK) block-diagonal
attn_mask.masked_fill(~group_mask, -inf)
```
This is what makes everything later possible: windows of different keypoint counts (different skeletons) can share a batch.
Also here: `impute_dataset.py` updates, `dataset_utils.py` (+72), and Ruoyu-format split/reconstruct helpers.

## Phase 2 — Heterogeneous datasets, mixed 2D/3D (2026-07-20 → 08-14)

**Data ingestion** (`create_dataset.py`, +1 600 lines net over the period): new loaders — `calms21_json` (CalMS21, 2D),
`pairs_csv` (PAIR-R24M), `mars_json` (MARS), `rodent3d_csv`, `sdannce_mat`, `mabe_npy` (MABe22), `crim13_csv`;
heterogeneous h5 creation and sanity checks (`sanity_check_h5.py`, `sanity_check_impute.py`); "never map keypoint sets onto one another".

**Mixed 2D + 3D groups** (`ff7cfb2`, 08-10):
- `DIVIDER`/`NUM_FEATURES` derived from the data instead of hardcoded 3.
- `chronos_collate_fn` zero-pads coordinates to the group's max dimension and emits a `channel_mask`; padded channels are excluded from loss/RMSE.
- Model width sized from the group's max divider.

**Bug found by auditing it** (`f8bd57d`): loss was normalised by channel-0 missing count but summed over all channels ⇒
3D skeletons carried **1.5× the gradient weight** of 2D ones. Loss now ~3× smaller, dimensionality-independent.

**Checkpoint transfer** (`3514a6a`, `06ffef1`): model width is read back from the checkpoint's `out_proj`; opt-in
`training.allow_channel_widen` copies a 2D-pretrained `in_proj/out_proj` into a 3D model (x/y pretrained, z from scratch), shifting the mask column.

**Speed and reproducibility**
- `76388c0`: epoch time **47 s → 18–20 s** (no per-step `empty_cache`, NaN scan every 100 steps, `pin_memory`, vectorised `scatter_add_` reductions); gradients verified bit-identical.
- `81c33d8`: hole generation and batch order made reproducible across runs — local `default_rng([seed, epoch, index])`, epoch made *phase-relative* so a fine-tune resumed at epoch 827 draws the same holes as a from-scratch run at epoch 1.
- `94b2a6f`: every Nth best checkpoint kept permanently (`keep_every_n_best`).
- `156bbec`: per-keypoint reporting keyed by `(dataset_origin, keypoint)`; one `training_losses_<dataset>.txt` per dataset (previously only the anchor dataset was written and same-named keypoints such as "nose" were silently merged).

## Phase 3 — Data integrity (2026-09-02)

- `bd3779c`: **paired-animal leakage** — two animals from one recording could land in different train/val/test partitions.
  Splitting now goes by partition group with shared cutoffs. Also fixes an off-by-one that dropped the first valid frame of each sequence.
- New dataset options: `flatten_axis` (drop x/y/z at creation), `data_salad` as a filename; `68b96d5` skips zero-missing samples instead of crashing.
- A sequence of hydra `dataset.name` / `dataset.group` fixes (join_names resolver added then removed; group+name conflict is now a hard error).

## Phase 4 — Chronos-2 fidelity (2026-09-18 → 09-21)

Diff of `transformer.py` from `fd091d8` to `HEAD` (+310 lines) shows the model moving closer to Chronos-2 itself:

- **Quantile (pinball) loss** (`91b54d0`): `out_proj` emits `output_size × n_quantiles`; `quantile_levels` must contain 0.5 (used as point estimate). Early stopping now min-delta on **RMSE** (comparable across loss types), replacing seed sweeps.
- **Patch embedding** (`ResidualBlock`, `network.patch_size`, `time_encoding_scale`): optional Chronos-2 patching; state-dict names match Chronos-2's so weights are interchangeable. Off by default.
- **Group attention modes** (`63dd86c`): boolean `use_group_attn` replaced by `network.group_attn_mode` = `multivariate | fixed_k | univariate`; legacy configs map `False → fixed_k`, else `multivariate` so old runs keep behaviour. `univariate` = Chronos-2 default (identity group mask). `fixed_k` = vanilla DISK spatial attention. `is_multi_skeleton` now read from h5 headers.
- **HF Trainer entry point** (`add5157`): `main_fillmissing_trainer.py` + `trainer_integration.py` reuse the same numerics with `transformers.Trainer`. Also fixed a real crash: quantile mode passed `criterion_seq=None` and training died on batch 1.
- More leakage fixes (s_DANNCE duplicates / reciprocal exports) and `dataset_difficulty.py`.

## Phase 5 — Measurement you can trust (2026-09-24 → 09-25)

- `11bfe2d`:
  - `set_dataset_epoch` didn't reach nested `ConcatDataset`s ⇒ **train holes never redrawn per epoch in group runs**.
  - chronos RMSE divided by missing *coordinates* not keypoints ⇒ logged RMSE was **√D too small**.
  - `training.fixed_val`: validation always scored on the same windows and holes.
  - Dataset balancing via temperature sampling; run comparison (`compare_runs.py`, `utils/run_comparison.py`): binned median eval-RMSE and cumulative-FLOPs table, paired test-RMSE difference with bootstrap CI.
- `82356ae`: `training.sampling` switch with relative `epoch_fraction`/`val_fraction`; guard against overwriting a finished run dir.
- `0f09cb5`: **one `_rmse` and one `_loss` for every architecture** (was two implementations each), normalised per missing keypoint. chronos losses/gradients become D× larger; gradient clipping is active on every step so training is unchanged up to float chaos (80-epoch control on INH2B). Raises on windows without a missing keypoint. `tests/test_loss_rmse.py` added (98 lines).
- `c27ef51`: comparison table reports each run's best eval RMSE and the **FLOPs change at which the reference's best level is reached** (e.g. "reached reference best level for −48.8% FLOPs").

## Phase 6 — Transfer: rat_FM → bogna by LoRA (2026-09-28 → 09-29)

`afa2081`. **rat_FM** (pre-trained on PAIRS, rat7M, rodent3D and s_DANNCE_RAT; best checkpoint epoch 230) fine-tuned
on **bogna** (mouse, 3D), compared with a chronos_disk trained from scratch on bogna (best at epoch 956).

- **LoRA** (`network.lora`, HF peft), the Chronos-2 `fit(finetune_mode="lora")` default: rank 8, alpha 16, adapters on
  `time_attn`/`group_attn` `self_attention.q/k/v/o`, plus `in_proj`/`out_proj` trained in full. 66 563 trainable
  parameters of 658 051 (10.1 %). Applied after checkpoint loading.
- **Merged checkpoints**: `save_checkpoint` merges the adapters into a plain state dict. Before, a LoRA checkpoint was
  saved peft-wrapped and the auto-test (and impute, and `training.load`) could not load it.
- **Results on bogna** (test RMSE, same holes, 5 repeats; LoRA FLOPs = the fine-tune only):

  | Model | Test RMSE | Training FLOPs |
  |---|---|---|
  | rat_FM zero-shot | 0.053 | 0 |
  | LoRA r8, 50 epochs | 0.0339 | 2.3e15 |
  | LoRA r8, lr 1e-3, early stop (best 340, relative 110) | 0.0330 | 6.5e15 |
  | LoRA r8, lr 1e-4, early stop (best 786, relative 556) | 0.0332 | 2.7e16 |
  | From scratch (best epoch 956) | **0.0312** | 5.3e16 |

  Fine-tuning cuts the zero-shot error by 36 %. At matched epochs LoRA beats scratch in every bin (−67 % → −29 % eval
  RMSE over the first 50 epochs) and reaches scratch's 50-epoch level in 5 epochs. Over whole runs it uses ~4 % of
  scratch's FLOPs but ends **~6 % worse** (paired test, CI excludes 0), at either learning rate: rank-8 attention-only
  LoRA levels off. lr 1e-4 vs 1e-3: not significantly different, 4× the compute.
- **Instability explained**: at lr 1e-3 the fine-tune diverged after ~118 epochs (train RMSE rising, not overfitting).
  `model_scheduler.steps_epoch: 500` is counted in epochs, so `lambdalr` keeps the learning rate constant for 500 epochs
  -- no decay in any run shorter than that. lr 1e-4 is smooth (max epoch-to-epoch eval change 2.1 % vs 22 %).
- **`training_perfs.json` layout** (`DISK/utils/training_perfs.py`): a run from scratch has `total_training`; a transfer
  adds `transfer` (its own epochs, absolute, with `relative_best_epoch`/`relative_last_epoch`; `lora` first when used)
  and `pre_training` (the source's `total_training` cut at the loaded checkpoint). `early_stop` only when it ended the
  run. rat_FM's record, overwritten by its resume at epoch 176, was rebuilt from its log (9.9e17 FLOPs; epochs 1–176
  estimated from 2 169 FLOPs/step measurements, the method matching the recorded second launch within 0.03 %).
- **Resume vs transfer**: a resume is `training.load` = the run's own directory; anything else is a transfer. A resume now
  continues the record (steps/FLOPs cut back to the loaded epoch, `resumed_at_epochs`) and restores the best
  checkpoint, instead of the first eval after the resume always counting as a new best and deleting it.
- **Run comparison**: steps/epoch divided a transfer's steps by its absolute epoch number (the LoRA run looked like
  3 623 windows/epoch instead of 20 288); now from the run's own epochs. A transfer is compared on its transfer part only
  (curve and FLOPs after pre-training). Columns renamed `rmse_vs_reference` / `flops_vs_reference`. `compare_runs.py`
  no longer crashes drawing bin edges on a samples axis.
- **Test plots**: one legend layout (`method_param_legend`: full labels under the figure, ordered like the colours) for
  every model-comparison plot; `plot_save` saves uncropped (`bbox_inches='tight'`).
- Running at the time of writing: LoRA **r = 4, alpha = 16** (33 795 trainable, 4.9 %), alpha fixed across ranks so r is
  the only change in the scale of the update.

## Phase 7 — Real gaps: when do they help? (2026-12-03 → 12-04)

**Question** (supervisor's critique, 2026-12-03): is pretraining with the real missing values ("all-nans", real gaps
masked in the input with no loss, as Chronos-2) better than pretraining on the gap-free data ("0-nans")? Testing on
windows with real gaps and scoring only the artificial holes is confounded (missing not at random), so the fair test is
**transfer to a dataset without real gaps**, zero-shot and fine-tuned. All runs on the current code (no input shift,
observed-frame padding), 50,000 steps, seed 42; one clean (A) and one real-gap (B) model per pretraining dataset.

**Full skeletons, zero-shot** (B vs A, 5 % rule): s_DANNCE_MOUSE ties for both pairs (rat7M +1.1 %, bogna −4.7 %), also
after full fine-tuning on it (63,400 steps: +3.0 %, −2.2 %); on their own clean tests both pairs tie (rat7M 5.617 vs
5.692, bogna 1.057 vs 1.064). But the rat7M pair transfers much better with real gaps to **smaller skeletons**: bogna
−39 %, FL2 −60 %, CLB −10 %, rodent3D −38.5 %, PAIRS −15 % (4–12 keypoints vs rat7M's 20). In-domain realistic tests
(bogna −34 %) only show the expected train/test match and are not evidence.

**Mechanism, measured** — the context around a hole: the visible keypoints in the frame of a scored hole, after
AddMissing (`results/measure_context_after_holes.py`). In pretraining: rat7M clean 19.0, rat7M real gaps 18.2, bogna clean
6.8, bogna real gaps 6.3. Real gaps barely lower the mean; what differs is that about half the real-gap windows are
incomplete (rat7M: 44 % of windows have real gaps, about 11 % missing in those).

**Controlled test** (`evaluate.keep_keypoints`, new test option, `SubsetKeypoints` transform): the same gap-free target
windows and the same scored holes, only the number of kept keypoints changes (keypoints with a hole + random others,
removed before normalisation). Rate, window length and species are fixed inside each sweep. Zero-shot, hole seed 42:

| Pretraining (context in training) | Target | Kept → visible around a hole: B vs A |
|---|---|---|
| rat7M (19) | s_DANNCE_MOUSE, 50 Hz | 23 → 22: +1 % · 12 → 11: −7 % · 8 → 7: −22 % · 6 → 5: −34 % |
| rat7M (19) | rat7M test, 30 Hz | 20 → 19: +1 % · 12 → 11: −7 % · 8 → 7: −25 % · 6 → 5: −38 % |
| bogna (6.8) | s_DANNCE_MOUSE | 23: −4.5 % · 12: −3 % · 8: −3 % · 6: −3 % (all ties) |
| bogna (6.8) | rodent3D, 30 Hz | 10 → 9: +1 % · 8 → 7: 0 % · 6 → 5: −6 % · 4 → 3: −15 % |

**Conclusion:** clean and real-gap pretraining tie as long as the target gives at least as much context as the
pretraining; **below the pretraining context, real-gap pretraining degrades much less**, and the gap grows as context
drops. The threshold follows each model's own pretraining context (19 for rat7M, about 7 for bogna), so the bogna pair
is the control: the same 8- and 6-keypoint windows that give −22 % / −34 % for the rat7M pair give ties for it. Real
gaps never hurt. Decision: the next pretrainings (augmentation arms, `results/launch_combo_aug_v2.sh`) use real gaps.
Limits: one training seed per model; fine-tuning on a small-skeleton target not tested yet.
Tables: `results/temp_tsv/rat7M_AB_v2_keep_keypoints.tsv`, `bogna_AB_v2_keep_keypoints.tsv`,
`bogna_AB_v2_keep_keypoints_rodent3D.tsv`, `AB_v2_clean_vs_realgaps_dannce_transfer.tsv`,
`real_missing_per_window_clean_gaps_transfer.tsv`; figures `results/keep_keypoints_AB_v2_{rat7M,bogna}.png`
(`plot_keep_keypoints_AB_v2.py`).

---

## Phase 8 — Output head: Gaussian NLL vs quantiles (2026-12-04 → 12-06)

**Question:** chronos_disk uses Chronos-2's quantile head (9 levels, pinball loss); original DISK used a Gaussian head
(`training.mu_sigma`: μ and σ per coordinate, NLL loss) whose σ was used to filter imputations. Do the two heads
differ in accuracy, and which gives the more useful uncertainty? The Gaussian head is **not a Chronos-2 method**:
it is tested as a control.

**Implementation (uncommitted at the time of writing).**
- `AlternSTTransformer`: with `training.mu_sigma`, `out_proj` gives 2 values per coordinate, μ and σ (σ through
  `NormalOutput.squareplus`, as original DISK); `get_checkpoint_model_divider` divides its width by 2.
- `train_fillmissing._gaussian_nll`: NLL per coordinate, weighted by σ^β (`beta_mu_sigma` 0.5, detached: β-NLL as
  original DISK), masked by `_loss` like the pinball loss (holes × target mask × channel mask × valid frames).
- `_loss` no longer clamps the NLL per window. The ±20 clamp (DISK's guard against huge DF3D losses) stalled the
  first NLL run: within 5 steps every window was above 20, a clamped window has no gradient, and the loss stayed at
  exactly 2000 (= 20 × `loss.factor` 100). Spikes are left to `max_grad_norm` (Chronos-2). L1 and pinball losses
  never come near 20, so the clamp is unchanged for them.
- `test_fillmissing.py`: every model with an uncertainty gets a Gaussian σ per point (`predictive_interval`: μ ± σ, or
  (q0.9 − q0.1)/2.563 for quantile models), the interval ends untransformed to mm (this also fixes the old mu_sigma
  test, which compared σ in cube units with errors in mm). `correlation_metrics_<n>_repeats.tsv`: Pearson r (window
  RMSE vs mean σ), share of hole values within 2σ, within the central 80 % interval (quantile model: its own
  q0.1–q0.9, no Gaussian assumption; NLL head: μ ± 1.2816σ), Gaussian NLL mean and median per missing keypoint.
- Check: the quantile path is bitwise unchanged (old vs new code on CPU, time aug on: identical weights; on GPU two
  runs of the same code already drift after the first steps).

**Experiment (step 30 / 30b, `results/launch_step30_nll_vs_quantile.sh`, `launch_step30b_calibration_tests.sh`).**
Both heads trained on rat_FM with step 29's recipe on the current code (no input shift), 40 epochs, no early stopping,
seed 42; zero-shot bogna, hole seeds 42–44 × 5 repeats:

| Test | Head | RMSE | Pearson r | Within 80 % interval | Within 2σ (95.4 %) | NLL median / mean |
|---|---|---|---|---|---|---|
| paper | quantile | 1.174 | 0.804 | 72.8 % | 86.9 % | 1.93 / 3.25 |
| paper | Gaussian NLL | 1.169 | 0.826 | 86.1 % | 95.0 % | 2.15 / 2.39 |
| realistic | quantile | 1.563 | 0.700 | 71.3 % | 85.9 % | 2.65 / 4.49 |
| realistic | Gaussian NLL | 1.607 | 0.790 | 85.2 % | 94.6 % | 2.86 / 3.10 |

**Conclusion:** the two heads impute equally well (RMSE gaps −0.4 % and +2.8 %, under the 5 % rule). The Gaussian head
gives the more useful uncertainty: it ranks windows by difficulty better (Pearson r 0.790 vs 0.700 on the realistic
test, +13 %), its 2σ interval holds what it should, and its worst intervals are less wrong (mean NLL 3.10 vs 4.49). The
quantile model is overconfident on bogna even on its own terms: its 80 % interval holds 71–73 % of the hole values
(spread over repeats < 0.5 points). The Gaussian head is slightly too wide at 80 % (85–86 %) while right at 2σ: the
errors have heavier tails than a Gaussian. The quantile model's lower median NLL reflects narrower intervals on typical
points. Limits: one training seed per head, 40 epochs, calibration measured zero-shot only (bogna is out of the
training distribution; in-domain calibration not measured); the Gaussian head is not a Chronos-2 method.
Tables: `results/temp_tsv/step30_nll_vs_quantile.tsv`, `step30b_calibration.tsv`.
Side observation to confirm: step 30's quantile arm after 40 epochs (1.174 on the paper test) is below step 29 after
302 epochs (1.332, trained with the input shift, tested with the frozen code).

**Step 30c (2026-12-06)** (`results/launch_step30c_quantile21.sh`, `results/temp_tsv/step30c_heads.tsv`): a third arm with
Chronos-2's own 21-level grid (step 30 used Chronos-Bolt's 9 levels); the three heads scored on quantile loss
(Chronos' WQL without /Σ|y|, ≈ CRPS) and coverage read from each model's own quantiles; zero-shot bogna (seeds 42–44 × 5)
and in-domain rat_FM test sets (seed 42, 1 repeat, ≤ 20 000 windows).

| Test | RMSE Q9 / Q21 / NLL | quantile loss Q9 / Q21 / NLL | 80 % interval holds Q9 / Q21 / NLL | 98 % Q21 / NLL |
|---|---|---|---|---|
| bogna paper | 1.174 / 1.181 / 1.169 | 0.447 / 0.449 / 0.446 | 73 / 70 / 86 % | 95 / 97 % |
| bogna realistic | 1.563 / 1.566 / 1.607 | 0.567 / 0.565 / 0.572 | 71 / 68 / 85 % | 95 / 96 % |
| rat7M | 5.601 / 5.646 / 5.943 | 1.843 / 1.863 / 2.004 | 79 / 71 / 90 % | 96 / 98 % |
| rodent3D | 1.819 / 1.869 / 1.956 | 0.681 / 0.685 / 0.743 | 85 / 81 / 92 % | 98 / 99 % |
| s_DANNCE_RAT | 2.361 / 2.382 / 2.472 | 0.862 / 0.875 / 0.912 | 81 / 73 / 88 % | 97 / 98 % |
| PAIRS | 1.441 / 1.425 / 1.560 | 0.526 / 0.521 / 0.589 | 86 / 79 / 93 % | 98 / 99 % |

The Gaussian head never wins on quantile loss (ties on bogna, +6 to +12 % in-domain) and is less accurate in-domain
(RMSE +5 to +8 %); its intervals are too wide in the middle (heavy-tailed errors); it ranks windows best. The 9-level
head is calibrated in-domain (79–86 % at 80 %): its bogna overconfidence is the domain shift. The 21-level head ties
with 9 levels on RMSE and quantile loss, is too narrow in the middle (68–81 % at 80 %) but its 98 % interval is right.
Gaussian NLL cannot compare quantile heads (mean NLL up to 617 from tiny σ). **Decision: keep the quantile head
(Chronos-2).**

---

## Phase 9 — Augmentation, normalisation and time (steps 16–32, 2026-10 → 12-08)

Moved here from `ARCHITECTURE.md` on 2026-12-08 (that file now describes only the current code). Zero-shot bogna =
paper test, mean of hole seeds 42–44 unless noted. Launch scripts: `results/launch_step<N>_*.sh`.

### Experiment log

| Step | Recipe | bogna zero-shot | FL2 | CLB | dannce_mouse | bogna fine-tuned |
|---|---|---|---|---|---|---|
| paper | the paper's chronos_disk (`rat_FM_alpha0_hc_quantile9`, Phase 10) | 1.557 | | | | 0.856 |
| 16 | space augmentation | 1.429 | 0.668 | 1.805 | 1.604 | 0.832 |
| 22 | + random rotation, mild time aug, min-max | 1.452 | 0.712 | 1.680 | 1.543 | 0.825 |
| 24 | + whole-frame gaps (one gap with every keypoint missing, MICE-style span masking) | | | | | |
| 25 | + local cube, time aug 60–240, rate-aware (tested in frame positions) | 1.370 | 0.686 | 1.693 | 1.557 | 0.823 |
| 27 | 25 without rate-aware | 1.339 | 0.684 | 1.666 | 1.623 | fine-tuning breaks (×3) |
| 29 | 27 + real gaps, 50 % overhang | 1.332 | 0.687 | 1.576 | 1.555 | 29b (lr 1e-3, broke at 86 ep): 0.943; 29c (lr 1e-4 linear, best epoch 944): 0.915 |

Realistic bogna test (windows with real gaps): step 27 zero-shot 2.617 (seed 42), step 29 zero-shot 2.547;
step 25 fine-tuned 2.467 (seed 42), step 29b fine-tuned (84 epochs) 1.737, step 29c fine-tuned 1.664 (seeds 42–44).
Step 29 pretraining validation: 0.03061 vs step 27's 0.03307 (−7.4 %). Steps 16–29 were trained with the one-frame
input shift (metrics-affecting change 6 below).

### Normalisation

- **Min-max window cube** (`normalizecube_stat=minmax`, DISK's original): centre on the window's bounding box, divide by
  its largest extent. Breaks on long windows: the animal shrinks with window length (−43 % at 240 frames); error 6.67
  at 240 frames.
- **Body / z / dataset scale** (`normalizecube_stat=body` / `z`, `normalizecube=dataset`): tried, did not help.
- **Local cube** (`normalizecube_stat=local`, from step 25): centre follows the 1 s box around each frame, one scale per
  window = median of the 1 s box extents. Keeps the animal's normalised size flat (±3–4 %) from 60 to 240 frames and
  across rates; error flat from 90 to 240 frames (1.22–1.27). Became the recipe.
- **ViewInvariant** (`viewinvariant=plain/fixed/oriented`): rotate the body axis onto +x (SVD), sign variants. Random
  rotation (`rotation=1`, needs `viewinvariant=none`) gave the same results, simpler: replaced it.
  On 2026-12-08 (`efcfd08`) `fixed` (sign from the window's own motion, only on straight windows) was removed, and
  `oriented` was renamed `smart` (same computation); `plain` and `smart` remain. `fixed` is still in `2803bdf`.
  `viewinvariant_on_observed` (added 2026-11-30, `cccba1d`) chose whether ViewInvariant ran before the holes (the
  centring and rotation also read the values about to be hidden) or after them. Original DISK (`main`) ran it after
  the holes; the first chronos_disk version (`ee85686`, 2026-06-02) moved it before them, and every chronos_disk run
  with ViewInvariant until 2026-11-30 used that order (the key's default, false); they are tested with the frozen
  code. It was removed on 2026-12-08: ViewInvariant always runs after the holes, on the observed values only, as in
  original DISK. The option is still in `2d68261`.

### Time

- **Time stretch** (`time_stretch`): a segment of the window stretched to its length by interpolation (slower motion).
  Replaced by the time-aug random crops (length + rate), step 25.
- **Rate-aware time** (`network.rate_aware_time`, Moirai-style RoPE positions in seconds): dropped at step 27, it hurt
  60 Hz zero-shot (spacing 0.5 outside the training range); step 25 ≈ step 27 without it.
- **Whole-frame gaps** (step 24): rare in real data (~1.5 % of windows), set aside; brought back in steps 31–32 (below).
- Uniform random start under-draws the ends of each stretch: `results/draw_profile_<dataset>.png`,
  `draw_coverage_bogna.png`, `draw_profile_*.tsv`.

### Space augmentation

Rotation + mirror + drop-keypoints + jitter (steps 16–22, input shift): about −8 % zero-shot, −4 % fine-tuned on bogna.

### Fine-tuning learning rate

Full fine-tuning at lr 1e-3 (`lambdalr`) broke for models without rate-aware time (steps 27, 29b); lr 1e-4 with linear
decay (Chronos-2 `fit()`, step 29c) trains to the end (best epoch 944) but reaches 0.915 on the paper test, above the
the paper model's 0.856.

### Augmentation arms (2026-12-04 → 12-05)

`results/launch_combo_aug_v2.sh`, all with real gaps, no input shift, short protocol: 50-epoch rat_FM pretraining,
100-epoch bogna fine-tuning on real-gap windows (lr 1e-4 linear). Baseline = no augmentation, min-max cube, plain
ViewInvariant. `results/temp_tsv/combo_aug_v2.tsv`, `combo_aug_v2_vs_paper.tsv`.

| Arm | zero-shot paper bogna | zero-shot realistic bogna (seeds 42, 43) | FL2 | CLB | dannce_mouse | fine-tuned paper bogna | fine-tuned realistic bogna (seed 42) |
|---|---|---|---|---|---|---|---|
| baseline | 1.296 | 1.594 | 0.600 | 1.630 | 1.480 | 0.894 | 1.061 |
| time + space | 1.116 (−13.9 %) | 1.253 (−21.4 %) | 0.526 (−12.3 %) | 1.415 (−13.2 %) | 1.340 (−9.5 %) | 0.832 (−7.0 %) | 0.946 (−10.9 %) |
| time | 1.122 (−13.5 %) | 1.292 (−18.9 %) | 0.548 (−8.6 %) | 1.450 (−11.1 %) | 1.344 (−9.2 %) | 0.837 (−6.4 %) | 0.946 (−10.8 %) |
| space | 1.152 (−11.1 %) | 1.406 (−11.8 %) | 0.560 (−6.7 %) | 1.512 (−7.2 %) | 1.467 (−0.9 %) | 0.883 (−1.3 %) | 1.023 (−3.6 %) |

Time (crops + local cube) carries most of the gain; space adds little on top. Against the paper's chronos_disk model:
zero-shot −28 %, fine-tuned −2.8 % (time + space).

### Whole-frame gaps again (steps 31–32, 2026-12-07 → )

Why: step 30's pretraining never scores a hole value on a frame where nothing else is visible (0 of 544 230 values,
`results/measure_no_context_holes_training.py`); the realistic bogna test has 0.12 % of such frames, where the model
is worse than linear interpolation (`results/step30c_context_heatmap.png`).
Step 31 = step 30's 9-level recipe + `whole_frame_proba=0.02` (gaps 4–12 frames), `results/temp_tsv/step31_wholeframe_summary.tsv`:

| Test | step 30 | step 31 | linear | step 31 vs 30 |
|---|---|---|---|---|
| bogna paper | 1.174 | 1.180 | 5.195 | +0.5 % |
| bogna realistic | 1.563 | 1.575 | 5.904 | +0.8 % |
| rat7M | 5.601 | 5.624 | 15.381 | +0.4 % |
| rodent3D | 1.819 | 1.897 | 8.991 | +4.3 % |
| s_DANNCE_RAT | 2.361 | 2.349 | 9.161 | −0.5 % |
| PAIRS | 1.441 | 1.419 | 4.533 | −1.5 % |
| realistic values with 0 other keypoint visible (n = 390) | 25.60 | 23.98 | 19.67 | −6.3 % |

No change beyond 5 %; the no-context values are still worse than linear.

Step 32 = step 31 with gaps of 4–40 frames (`whole_frame_length=[4,40]`), tested against steps 30 and 31 in the same
calls (`results/temp_tsv/step32_wholeframe_long.tsv`, `step32_no_context_holes.tsv`):

| Test | step 30 | step 31 | step 32 | linear | step 32 vs 30 |
|---|---|---|---|---|---|
| bogna paper | 1.174 | 1.180 | 1.134 | 5.195 | −3.4 % |
| bogna realistic | 1.563 | 1.575 | 1.505 | 5.904 | −3.7 % |
| rat7M | 5.601 | 5.624 | 5.610 | 15.381 | +0.2 % |
| rodent3D | 1.819 | 1.897 | 1.815 | 8.991 | −0.2 % |
| s_DANNCE_RAT | 2.361 | 2.349 | 2.337 | 9.161 | −1.0 % |
| PAIRS | 1.441 | 1.419 | 1.359 | 4.533 | −5.7 % |
| realistic values with 0 other keypoint visible (n = 390) | 25.60 | 23.98 | 21.49 | 19.67 | −16 % |
| of which runs ≤ 10 frames (n = 64) | 15.71 | 15.94 | 11.43 | 2.86 | −27 % |

Every test equal or better, the no-context values −16 % but still worse than linear (four times worse on short runs:
the model barely uses the keypoint's own trajectory when the whole skeleton is hidden). Decision (2026-12-08):
whole-frame gaps of 4–40 frames (proba 0.02) join the recipe; step 32 is the new reference.

### Interpolated frame rates (step 33, 2026-12-08 → )

Time-aug crops so far took every d-th recorded frame (rates 50, 25, 16.7 Hz from 50 Hz; 30, 15 Hz from 30 Hz).
`time_aug.rate_draw=interpolate` draws any rate log-uniform in [min_rate, native × `max_upsample`] and linearly
interpolates the crop's frames (NaN next to a real gap); not a Chronos-2 method. Step 33 = step 32's recipe with
interpolated rates up to the native rate, and up to 1.2 × native (60 Hz from 50 Hz, 36 Hz from 30 Hz), tested against
step 32 (`results/launch_step33_interpolate_rate.sh`).

---

## Phase 10 — Experiments recovered from the archive (written 2026-12-08)

Runs deleted in the 2026-12-08 cleanup, numbers read from `results/archive/` (`all_tests.tsv`, and
`archive/train/<run>/.hydra/overrides.yaml` for the recipes). "Normalised" = RMSE in NormalizeCube units (not
comparable across normalisations); "mm-scale" = original coordinates, as the paper bogna test (linear interpolation
5.195). All trained with the one-frame input shift (metrics-affecting change 6).

### The paper model and Table 4

The "paper" reference used everywhere (1.557 zero-shot, 0.856 fine-tuned) is **the paper's chronos_disk**,
`rat_FM_alpha0_hc_quantile9` (rat_FM, `train_alpha=0`, hole copies, 9 quantiles, early stopping, 500 epochs max),
fine-tuned on bogna in full at lr 1e-3. Bogna paper test, 5 hole draws, hole seeds 42–44
(`test_table4_5gap_draws_*`):

| Model | Seeds 42 / 43 / 44 | Mean |
|---|---|---|
| linear interpolation | | 5.195 |
| rat_FM zero-shot | | 1.557 |
| bogna from scratch | 0.868 / 0.872 / 0.853 | 0.864 |
| rat_FM → full fine-tuning (lr 1e-3) | 0.856 / 0.845 / 0.863 | 0.855 |
| rat_FM → LoRA r16 α32 (attention, FFN, out_proj) | 0.888 / 0.873 / 0.873 | 0.878 |
| same, linear LR decay | – / – / 0.862 | |
| rat_FM → LoRA r8 α16 (attention, out_proj) | 0.915 / 0.906 / 0.922 | 0.914 |
| rat_FM → LoRA r4, blocks 2–3, outer layers frozen | 1.052 / 1.048 / 1.048 | 1.049 |

Full fine-tuning ties training from scratch on bogna (−1 %); LoRA is worse the fewer parameters it trains
(`results/archive/table4_bogna.tsv`).
Other LoRA arms (normalised units, seed 42): r4 on all blocks + head 0.033, r4 block 3 FFN only 0.039, r4 blocks 2–3
FFN 0.036, against full fine-tuning 0.030. Full fine-tuning lr (normalised): 1e-3 0.030, 1e-4 linear 0.032,
1e-5 linear 0.035.

### Sampling: train_alpha and hole copies

`training.sampling.train_alpha` (share of draws per dataset ∝ size^α), bogna paper test, mm-scale, 5 hole draws ×
3 hole seeds:

| α | zero-shot | fine-tuned |
|---|---|---|
| 0 (each dataset equally) | 1.557 | 0.856 |
| 0.3 | 1.660 | 0.854 |
| 1 (proportional to size) | 1.784 | 0.864 |

α = 0 transfers best zero-shot (−13 % vs α = 1); fine-tuning erases the gap. Hole copies (normalised, α = 0, pretraining test →
bogna fine-tuned): `holecopies_frac0.3` 0.019 → 0.032 (`rat_FM_alpha0_fft_lr1e-3_to_bogna_early_stop`),
`val_holecopies_only_frac0.3` 0.018 → 0.031, `no_train_hc` 0.020 → 0.031: no difference beyond 5 %. **Group attention** (same budget): multivariate 0.019 → 0.032, univariate
(no group attention) 0.075 → 0.227: the keypoints must see each other.

### ViewInvariant and normalisation comparisons (50 000 steps, rat_FM → bogna 10 000 steps)

Fine-tuned bogna, normalised units, seed 42. ViewInvariant (window cube): fixed 0.041, plain 0.040, none 0.043,
none + random rotation 0.042. With a dataset-level cube (`normalizecube=dataset`, "ncds"), mm-scale: plain 1.207,
none 1.227, none + rotation 1.246. All within 5 %: ViewInvariant was dropped for random rotation (simpler, same
result).

### Location embedding with zero fallback

`location=true` (arena position and heading as an embedding), plain ViewInvariant, dataset cube, 3 seeds, mm-scale:
zero-shot bogna 4.06–5.14 (linear 5.18), FL2 3.41–4.48 (linear 1.84), CLB 4.77–6.33, dannce_mouse 5.52–6.95: it does
not transfer (each arena differs). Fine-tuned bogna 1.11–1.20. Dropped.

### Steps 17–23 and 26 (rat_FM, 500 epochs max, bogna paper test mean of seeds 42–44, mm-scale)

| Step | Recipe | bogna zero-shot | FL2 | CLB | dannce_mouse |
|---|---|---|---|---|---|
| 17 | oriented ViewInvariant, body-length cube, time aug 60–150 frames down to 10 Hz | 1.698 | 0.732 | 2.123 | 1.584 |
| 18 | 17 + linear LR decay | (no test kept) | | | |
| 19 | 18 + qk_norm | 2.071 | 0.780 | 2.200 | |
| 21 | oriented ViewInvariant, min-max cube, mild time aug 60–90 frames, 15 Hz | 2.050 | 0.724 | 2.227 | 1.544 |
| 23r | no ViewInvariant + rotation, body cube + arcsinh, time aug 60–240 | 1.850 (epoch 279) | | | |
| 26 | oriented ViewInvariant, min-max cube, mirror 0.5, drop keypoints 0.2, jitter 0.01 (no time aug) | 1.463 | 0.666 | 1.773 | 1.622 |

Step 26 fine-tuned on bogna (lr 1e-3): 0.815. Step 26 on longer windows (seed 42): 90 frames 2.78, 180 frames 5.38,
240 frames 11.61 (linear 5.68 / 6.02 / 5.90): min-max breaks on long windows, which led to the local cube (step 25).
Body-length cube and qk_norm both hurt; linear decay alone was not tested separately.

Early checkpoints (seed 42, zero-shot bogna): the zero-shot error keeps falling late in pretraining — step 22
1.748 / 1.540 / 1.425 at epochs 13 / 37 / 89, step 25 1.521 / 1.405 / 1.343 at 15 / 39 / 79, step 27
1.572 / 1.379 / 1.360 at 16 / 42 / 86, step 29 1.525 / 1.394 / 1.372 at 15 / 36 / 70.

### Time-only blocks (bogna, real gaps, 50 000 steps)

`network.time_only_blocks` (first blocks without group attention). In-domain bogna paper / realistic, zero-shot FL2 /
CLB: 4 alternating blocks 1.170 / 2.242 / 0.669 / 1.329; 2 time-only + 4 alternating 1.183 / 2.251 / 0.672 / 1.358;
2 time-only + 3 alternating 1.270 / 2.336 / 0.731 / 1.482. No gain: dropped.

### chronos_disk vs DISK on single datasets (`disk_vs_safari`, kept runs)

Each dataset trained alone, 1000 epochs, seeds 42–44, own test set, normalised RMSE (mean of the 3 seeds):

| Dataset | DISK (transformer) | chronos_disk | chronos_disk vs DISK |
|---|---|---|---|
| CLB | 0.0265 | 0.0224 | −15 % |
| FL2 | 0.0268 | 0.0225 | −16 % |
| rat7M | 0.0794 | 0.0650 | −18 % |
| rat7M (sequential split) | 0.0393 | 0.0374 | −5 % |
| rodent3D | 0.0199 | 0.0180 | −10 % |

chronos_disk beats the original DISK model on every dataset, by 5–18 %, with seed spreads below 5 %
(`results/archive/disk_vs_chronos_single_dataset.tsv`).

---

## Design decisions, in one place

| Question | Path taken |
|---|---|
| Where does the missing mask go? | attention mask + embedding → 4th input channel (removed, then reintroduced as the `feed_data.mask` flag) → today a config-gated early-fusion input channel, concatenated to coordinates before `in_proj` |
| Time positions? | RoPE → absolute embedding → both behind `use_rope` flag (`conf/network/chronos_disk.yaml` ships it **on**, so RoPE is what runs unless a config overrides it) |
| Variable skeleton size? | flattened `(B, T*K)` → row per keypoint + `group_ids` block-diagonal mask |
| 2D vs 3D? | hardcoded 3 → zero-pad + `channel_mask` → checkpoint widening |
| Output head | point projection → optional quantile heads (default, Chronos-2) → optional Gaussian (μ, σ) head with NLL (original DISK, `training.mu_sigma`): same accuracy, better-ranked and better-calibrated uncertainty on bogna |
| Loss/RMSE normalisation | per coordinate (buggy, 3 different flavours) → per missing keypoint, single implementation |
| How to compare runs? | seed sweeps → milestone ladder → binned RMSE/FLOPs table vs reference run |
| Adapting a pre-trained model | reload and train everything / freeze time attention → LoRA (Chronos-2's default), checkpoints saved merged |
| Training cost of a run | one flat record per launch (a resume overwrote it) → `total_training` / `pre_training` / `transfer`, continued across resumes |
| Pretrain with real missing values? | gap-free stretches only → real gaps masked in the input, no loss (Chronos-2); helps transfer when the target has less context than the pretraining, ties otherwise |

## Metrics-affecting changes (read before comparing old runs)

These make numbers from older runs **not directly comparable** with recent ones:
1. `f8bd57d` (08-10): loss ~3× smaller for 3D.
2. `11bfe2d` (09-24): logged chronos RMSE was √D too small before; group-run train holes weren't redrawn.
3. `0f09cb5` (09-25): chronos loss now D× larger again (per-keypoint normalisation).
4. `81c33d8` / `11bfe2d`: hole and batch draws changed, and val is now fixed.
5. `afa2081` (09-29): a resumed run keeps its best checkpoint and early-stopping state across the resume (before, the
   first eval after a resume always became the new best). Comparison TSVs renamed `rel_diff` → `rmse_vs_reference`,
   `rel_diff_flops` → `flops_vs_reference`; transfer runs are compared on their transfer part only.
6. 2026-12-03 (uncommitted at the time of writing): **the one-frame input shift is removed.** Since DISK's first commit,
   `feed_forward` moved the whole input one frame later (`x[:, 1:] = x[:, :-1]`, meant for causal / GRU models), so
   chronos_disk never saw the last frame of a window and saw frame 0 twice. Found on bogna window 730: unhiding the
   left back at frame 59 left the output unchanged to 4 decimals, while frame 58 cut the error by ~80 %. The shift is
   gone from `train_fillmissing.feed_forward` (coordinates, mask channel, `location`) and `embedding_umap.py`.
   **Every model trained before 2026-12-03 was trained with the shift**: test it with the frozen copy of the old
   code, `/home/hippolyte/projects/my_DISK_frozen_shift/` (`PYTHONPATH=` that folder, run its
   `DISK/test_fillmissing.py` from the repo root). The combo_short queue of 2026-12-03 (base, base_clean: the
   real-gaps 2×2) runs entirely on that frozen code, so its arms stay comparable with each other but not with runs
   trained after the change.
7. 2026-12-03 (uncommitted at the time of writing): **hole padding counted from each keypoint's own observed
   frames when training with real gaps** (`AddMissing_LengthProba.__call__`, `holes_on_real_gaps` only). With
   `add_missing.pad = [before, after]`, a keypoint's first `before` and last `after` observed frames are never
   artificial holes, wherever they fall in the window (before: only the window's first/last frames were protected,
   which is useless when they are real gaps). A keypoint coming back after a real gap therefore keeps one visible
   frame, so no hole is ever blind: on 2,000 bogna real-gap training windows, blind holes went from 1.7 % of scored
   values to 0 with pad [1, 0] (0.15 % → 0 with [1, 1]). Why: blind holes are unsolvable (error ~24–30 vs ~2 on the
   realistic test; bogna window 730: the left back's only stretch, frames 33–59, was all one hole). Windows where every
   keypoint is observed at the window's edges get exactly the same holes as before; clean training is untouched.
   Training keeps pad [1, 0]; the paper test keeps [1, 1].

## Open items visible in the tree
- The LR schedule does not decay in practice (`model_scheduler.steps_epoch` counted in epochs); changing it changes every future run.
- Older runs' `training_perfs.json` are still flat (read everywhere, but a transfer or resume among them has no `pre_training` / continued record).
- HF Trainer: on branch `chronos_disk_trainer` its loop replaces main_fillmissing.py's; not ported yet there:
  `training.load` (resume, transfer, fine-tuning), `auto_test`, end-of-run plots, `do_sanity_check`, `log_grad_spikes`.
- Five figures in `results/` can no longer be regenerated (their runs were deleted on 2026-12-08):
  `example_clean_vs_gaps` (+ `_grid`), `window730_predictions`, `window730_reference_frames` (+ `_noshift`).
