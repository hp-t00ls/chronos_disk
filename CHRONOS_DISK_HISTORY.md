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

---

## Design decisions, in one place

| Question | Path taken |
|---|---|
| Where does the missing mask go? | attention mask + embedding → 4th input channel (removed, then reintroduced as the `feed_data.mask` flag) → today a config-gated early-fusion input channel, concatenated to coordinates before `in_proj` |
| Time positions? | RoPE → absolute embedding → both behind `use_rope` flag (`conf/network/chronos_disk.yaml` ships it **on**, so RoPE is what runs unless a config overrides it) |
| Variable skeleton size? | flattened `(B, T*K)` → row per keypoint + `group_ids` block-diagonal mask |
| 2D vs 3D? | hardcoded 3 → zero-pad + `channel_mask` → checkpoint widening |
| Output head | point projection → optional quantile heads |
| Loss/RMSE normalisation | per coordinate (buggy, 3 different flavours) → per missing keypoint, single implementation |
| How to compare runs? | seed sweeps → milestone ladder → binned RMSE/FLOPs table vs reference run |
| Adapting a pre-trained model | reload and train everything / freeze time attention → LoRA (Chronos-2's default), checkpoints saved merged |
| Training cost of a run | one flat record per launch (a resume overwrote it) → `total_training` / `pre_training` / `transfer`, continued across resumes |

## Metrics-affecting changes (read before comparing old runs)

These make numbers from older runs **not directly comparable** with recent ones:
1. `f8bd57d` (08-10): loss ~3× smaller for 3D.
2. `11bfe2d` (09-24): logged chronos RMSE was √D too small before; group-run train holes weren't redrawn.
3. `0f09cb5` (09-25): chronos loss now D× larger again (per-keypoint normalisation).
4. `81c33d8` / `11bfe2d`: hole and batch draws changed, and val is now fixed.
5. `afa2081` (09-29): a resumed run keeps its best checkpoint and early-stopping state across the resume (before, the
   first eval after a resume always became the new best). Comparison TSVs renamed `rel_diff` → `rmse_vs_reference`,
   `rel_diff_flops` → `flops_vs_reference`; transfer runs are compared on their transfer part only.

## Open items visible in the tree
- Uncommitted: `.hydra_proba_temp/*`, `conf_missing.yaml`, `conf_test.yaml`, `results/big_picture/__marimo__/...`, untracked `.run_lock`, `model_params.json`.
- The LR schedule does not decay in practice (`model_scheduler.steps_epoch` counted in epochs); changing it changes every future run.
- Older runs' `training_perfs.json` are still flat (read everywhere, but a transfer or resume among them has no `pre_training` / continued record).
- LoRA below rank 8 (r = 4 running) and above it (r = 16–32, `ffn` targets) or a full fine-tune from rat_FM: not yet compared.
- Many near-duplicate files still tracked (`transforms copy.py`, `transforms_fixed_VI*.py`, `rotated_dataset_*.py`).
- HF Trainer path has disclosed gaps: no checkpoint resume, no `auto_test` subprocess.
- `HierarchicalDISK` (W0/W1) still contains the debug identity return from Phase 0.
