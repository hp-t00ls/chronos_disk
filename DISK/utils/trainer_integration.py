"""
Hugging Face `transformers.Trainer` integration for DISK.

The loss/model/eval numerics are NOT reimplemented here: DISKTrainer.compute_loss calls
feed_forward() directly (it already returns a ready-to-backprop scalar loss via
apply_model -> _loss), and DISKTrainer.evaluate() calls train_fillmissing's
compute_loss() (the full-DataLoader eval helper -- aliased on import to avoid confusion with
Trainer.compute_loss, an unrelated per-batch method) directly. The data is main_fillmissing.py's too:
DISKTrainer is handed the train/val DataLoaders build_loaders made (training.sampling's samplers, hole
copies, fixed val subset) and returns them from get_train_dataloader/get_eval_dataloader. Only the
orchestration layer (loop, scheduling, dataset reseeding, checkpointing, reporting, FLOP measurement)
is Trainer's, made to match main_fillmissing.py's hand-rolled loop: no eval after the first epoch, the
best checkpoint and early stopping on main_fillmissing.py's min_delta / patience / patience_steps rules
(not Trainer's EarlyStoppingCallback), training.num_steps as max_steps, training.comparison.save_reached,
and training_perfs.json in its layout (DISK/utils/training_perfs.py).

Not ported (main_fillmissing.py only):
  - Loading a checkpoint (training.load): no resume, no transfer -- main_fillmissing_trainer.py refuses
    to start if it is set. LoRA (network.lora.rank) is applied as in main_fillmissing.py, from scratch.
  - auto_test (the post-training subprocess call into test_fillmissing.py) and the end-of-run plots --
    run DISK/test_fillmissing.py manually against the saved checkpoint.
  - The data sanity-check tables (training.do_sanity_check).
  - Per-keypoint TensorBoard scalars use Trainer's own global_step as the x-axis (via self.log),
    not epoch number like the old loop's writer.add_scalar(..., global_step=ith_epoch) -- Trainer
    owns TensorBoard logging once report_to=["tensorboard"] is set, and repurposing its writer
    directly is a fragile, version-sensitive HF-internals reach-in not worth it for a cosmetic
    x-axis match.
  - Report files are flushed after every write instead of the old "close/reopen every 50 epochs"
    batching -- simpler, and eval epochs are infrequent enough that this isn't a real cost.
"""
import contextlib
import json
import logging
import math
import os
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import Trainer, TrainerCallback

from DISK.main_fillmissing import _report_filename
from DISK.utils.dataset_utils import set_dataset_epoch
from DISK.utils.train_fillmissing import feed_forward
from DISK.utils.train_fillmissing import compute_loss as run_full_eval_loop
from DISK.utils import run_comparison
from DISK.utils import training_perfs as perfs_record
from DISK.utils.utils import save_checkpoint, loss_tag, timeSince

# Fields chronos_collate_fn attaches to a batch dict beyond X/x_supp/mask_holes, passed through
# to feed_forward untouched when present (absent entirely for non-chronos_disk backbones).
_EXTRA_KWARG_KEYS = ('group_ids', 'attention_mask', 'channel_mask', 'location', 'frame_rate', 'target_mask', 'batch_kp_names', 'batch_dataset_names')


class DISKTrainer(Trainer):
    """Trainer subclass that routes loss/eval through DISK's existing feed_forward/compute_loss
    helpers instead of reimplementing them, and reproduces main_fillmissing.py's bespoke
    checkpointing/reporting/FLOP-tracking behavior via method overrides
    (see module docstring for exactly what is and isn't ported)."""

    def __init__(self, *args, train_loader, val_loader, n_dim, disk_cfg, criterion_seq,
                 dataset_group=None, dataset_constants=None, outputdir=None,
                 keep_every_n_best_epochs=None, comparison_reference=None, reached_targets=(),
                 flop_remeasure_every_n_steps=None, is_multi_skeleton=False,
                 print_every=1, n_epochs=None, n_params_total=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.lr_scheduler, EpochStepScheduler):
            raise TypeError('DISKTrainer takes its scheduler wrapped in EpochStepScheduler')
        self.add_callback(_EpochEndSchedulerStep(self.lr_scheduler))
        # main_fillmissing.build_loaders' DataLoaders, returned by get_train/eval_dataloader below
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.n_dim = n_dim
        self.disk_cfg = disk_cfg
        # Loss tags carry the objective's name (see loss_tag): different objectives' loss values
        # are not on one scale, so TensorBoard must not overlay them. RMSE tags stay shared.
        self._loss_tb = f'Loss_{loss_tag(disk_cfg)}'
        self.criterion_seq = criterion_seq
        self.dataset_group = dataset_group or []
        self.dataset_constants = dataset_constants
        self.outputdir = outputdir or self.args.output_dir
        self.keep_every_n_best_epochs = keep_every_n_best_epochs
        self.comparison_reference = comparison_reference
        self.reached_targets = list(reached_targets)
        self.reached_reference = []
        self.n_epochs = n_epochs
        self.n_params_total = n_params_total
        self.flop_remeasure_every_n_steps = flop_remeasure_every_n_steps
        self.is_multi_skeleton = is_multi_skeleton
        self.print_every = print_every
        es_cfg = disk_cfg.training.get('early_stopping', None) or {}
        self._es_enabled = bool(es_cfg.get('enabled', False))
        self._es_patience = es_cfg.get('patience', 10)
        self._es_patience_steps = es_cfg.get('patience_steps', None)
        self._es_min_delta = es_cfg.get('min_delta', 0.0)

        # main_fillmissing.py's min_delta-based "is this the best checkpoint" bookkeeping -- always
        # runs; early_stopping.enabled only gates whether patience stops training.
        self.best_val_rmse = float('inf')
        self.best_epoch = None
        self.n_best_epochs_seen = 0
        self._epochs_since_improvement = 0
        self._steps_at_best = 0
        self._stop_training = False
        # The 1-based epoch being trained (main_fillmissing.py's ith_epoch), set by training_step:
        # int(self.state.epoch) is off by one at the eval of a last epoch cut short by max_steps.
        self._ith_epoch = 0
        self._start_time = None

        # FLOP tracking (main_fillmissing.py:813-833, 1050-1084)
        self._flops_per_step = None
        self._flops_measured_n_rows = None
        self._total_steps_run = 0
        self._total_training_flops_accum = 0.0
        self._flops_per_step_measurements = []
        self._flops_per_sample_measurements = []
        # One entry per completed epoch: the FLOPs accumulated (total_training_flops_accum's own
        # delta) during that epoch, so flops_per_epoch_avg has a std alongside its mean -- see
        # main_fillmissing.py's mirror of this (flops_per_epoch_totals) for the full rationale.
        self._flops_per_epoch_totals = []
        self._epoch_flops_start = 0.0
        self._flops_accum_epoch = None

        # Per-epoch train-side accumulators (main_fillmissing.py:1015, 1086-1103), reset on
        # each new epoch inside compute_loss (no separate on_epoch_begin coordination needed).
        self._accum_epoch = None
        self._train_loss_sum = 0.0
        self._train_rmse_sum = 0.0
        self._train_n_batches = 0
        self._train_loss_per_kp_accum = None
        self._train_rmse_per_kp_accum = None

        # One open file handle per dataset (multi-skeleton runs get one training_losses_<ds>.txt
        # each, see _report_filename); columns frozen the first time each dataset is seen.
        self._report_columns = {}
        self._file_outputs = {}

    # ------------------------------------------------------------------------------ data --

    def get_train_dataloader(self):
        # Batches stay on the CPU here; Trainer's _prepare_inputs moves them to args.device.
        return self.train_loader

    def get_eval_dataloader(self, eval_dataset=None):
        return self.val_loader

    # ------------------------------------------------------------------ loss / eval numerics --

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Trainer's per-batch loss: train_fillmissing.feed_forward's loss; also accumulates the epoch's
        train loss / RMSE (overall and per keypoint) for the reports."""
        current_epoch_int = int(self.state.epoch or 0)
        if self._accum_epoch != current_epoch_int:
            self._accum_epoch = current_epoch_int
            self._train_loss_sum = 0.0
            self._train_rmse_sum = 0.0
            self._train_n_batches = 0
            self._train_loss_per_kp_accum = None
            self._train_rmse_per_kp_accum = None

        data_with_holes = inputs['X']
        data_full = inputs['x_supp']
        mask_holes = inputs['mask_holes']
        extra_kwargs = {k: inputs[k] for k in _EXTRA_KWARG_KEYS if k in inputs}

        de_out, uncertainty, loss, loss_original, rmse, loss_per_kp, rmse_per_kp = feed_forward(
            data_with_holes, mask_holes, self.n_dim, model, self.disk_cfg,
            data_full=data_full, criterion_seq=self.criterion_seq, **extra_kwargs)

        self._train_loss_sum += loss.item()
        self._train_rmse_sum += rmse.mean().item()
        self._train_n_batches += 1
        if self._train_loss_per_kp_accum is None:
            if isinstance(loss_per_kp, dict):
                self._train_loss_per_kp_accum = {k: [v] for k, v in loss_per_kp.items()}
                self._train_rmse_per_kp_accum = {k: [v] for k, v in rmse_per_kp.items()}
            else:
                self._train_loss_per_kp_accum = loss_per_kp.detach() if loss_per_kp is not None else None
                self._train_rmse_per_kp_accum = rmse_per_kp.detach() if rmse_per_kp is not None else None
        else:
            if isinstance(loss_per_kp, dict):
                for k, v in loss_per_kp.items():
                    self._train_loss_per_kp_accum.setdefault(k, []).append(v)
                    self._train_rmse_per_kp_accum.setdefault(k, []).append(rmse_per_kp[k])
            else:
                if loss_per_kp is not None:
                    self._train_loss_per_kp_accum += loss_per_kp.detach()
                if rmse_per_kp is not None:
                    self._train_rmse_per_kp_accum += rmse_per_kp.detach()

        return (loss, de_out) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Validation on the fixed val loader with train_fillmissing.compute_loss, then reports, best
        checkpoint and early stopping (_report_and_checkpoint)."""
        # Full override, not a compute_metrics= callback: this codebase's per-keypoint metrics
        # are dict-valued (keyed by keypoint name, or (dataset_name, keypoint_name) for
        # chronos_disk), which doesn't fit Trainer's default
        # evaluation_loop -> compute_metrics(EvalPrediction(predictions, label_ids)) flat-array
        # contract. Reuse the existing, already-correct full-loader eval helper directly instead.
        # Evaluated as in main_fillmissing.py's loop: every print_every epochs, never after the first.
        ith_epoch = self._ith_epoch
        if ith_epoch % self.print_every != 0 or ith_epoch == 1:
            return {}
        self.model.eval()
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        with torch.no_grad():
            ave_loss, ave_rmse, loss_original, loss_per_kp, rmse_per_kp = run_full_eval_loop(
                self.model, eval_dataloader, self.n_dim, self.criterion_seq, self.disk_cfg,
                self.args.device)

        metrics = {
            f'{metric_key_prefix}_loss': ave_loss,
            f'{metric_key_prefix}_rmse': ave_rmse,
            f'{metric_key_prefix}_loss_original': loss_original,
        }

        self._report_and_checkpoint(ith_epoch, ave_loss, ave_rmse, loss_per_kp, rmse_per_kp)

        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        if self._stop_training:
            self.control.should_training_stop = True
        return metrics

    # --------------------------------------------------------------------------- FLOP tracking --

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Trainer's training step, plus the epoch counter and FLOP measurement for training_perfs.json."""
        # self.state.epoch is in [e, e+1) during the steps of 0-based epoch e
        self._ith_epoch = int(self.state.epoch or 0) + 1
        # Epoch-boundary detection for _flops_per_epoch_totals, same self.state.epoch-truncation
        # trick compute_loss uses for its own train accumulators: self.state.epoch is a fractional
        # epoch progress that ticks over an integer exactly at each epoch boundary.
        current_epoch_int = int(self.state.epoch or 0)
        if self._flops_accum_epoch is None:
            self._flops_accum_epoch = current_epoch_int
        elif current_epoch_int != self._flops_accum_epoch:
            self._flops_per_epoch_totals.append(self._total_training_flops_accum - self._epoch_flops_start)
            self._epoch_flops_start = self._total_training_flops_accum
            self._flops_accum_epoch = current_epoch_int

        measuring = (self._flops_per_step is None) or (
            self.flop_remeasure_every_n_steps
            and self._total_steps_run % self.flop_remeasure_every_n_steps == 0)
        ctx = FlopCounterMode(display=False) if measuring else contextlib.nullcontext()
        with ctx:
            loss = super().training_step(model, inputs, num_items_in_batch)

        if measuring:
            self._flops_per_step = ctx.get_total_flops()
            self._flops_measured_n_rows = inputs['X'].shape[0]
            n_samples_this_step = (
                int(inputs['group_ids'].max().item()) + 1
                if 'group_ids' in inputs else self.args.per_device_train_batch_size)
            self._flops_per_step_measurements.append(self._flops_per_step)
            self._flops_per_sample_measurements.append(self._flops_per_step / n_samples_this_step)
            logging.info(
                f'[FLOP remeasure @ step {self._total_steps_run}] {self._flops_per_step:,} '
                f'FLOPs/step (forward+backward, {self._flops_measured_n_rows} rows across '
                f'{n_samples_this_step} samples)')

        # Same safety net as main_fillmissing.py: a NaN scan of the weights every 100 steps.
        if self._total_steps_run % 100 == 0 and torch.stack([torch.isnan(p).any() for p in model.parameters()]).any():
            raise ValueError('[DISKTrainer] Nans in the model weights after optimizer step')

        self._total_steps_run += 1
        if self._flops_per_step is not None:
            self._total_training_flops_accum += self._flops_per_step * (
                inputs['X'].shape[0] / self._flops_measured_n_rows)

        return loss

    # ---------------------------------------------------------- reporting / checkpointing --

    def _write_report_row(self, ds_key, new_row):
        fname = os.path.join(self.outputdir, _report_filename(ds_key, self.dataset_group))
        fh = self._file_outputs.get(fname)
        if fh is None:
            fh = open(fname, 'w')
            self._file_outputs[fname] = fh
        fh.writelines(new_row)
        fh.flush()

    def _report_and_checkpoint(self, ith_epoch, ave_loss_eval, ave_rmse_eval, ave_loss_per_kp, ave_rmse_per_kp):
        """After an eval: log the epoch, write the per-dataset loss reports and TensorBoard scalars, save
        the best checkpoint (and every keep_every_n_best_epochs-th one), update early stopping and the
        comparison targets."""
        n_batches = max(1, self._train_n_batches)
        ave_loss_train = self._train_loss_sum / n_batches
        ave_rmse_train = self._train_rmse_sum / n_batches
        if isinstance(self._train_loss_per_kp_accum, dict):
            ave_loss_per_kp_train = {k: sum(v) / len(v) for k, v in self._train_loss_per_kp_accum.items()}
            ave_rmse_per_kp_train = {k: sum(v) / len(v) for k, v in self._train_rmse_per_kp_accum.items()}
        elif self._train_loss_per_kp_accum is not None:
            ave_loss_per_kp_train = self._train_loss_per_kp_accum / n_batches
            ave_rmse_per_kp_train = self._train_rmse_per_kp_accum / n_batches
        else:
            ave_loss_per_kp_train = None
            ave_rmse_per_kp_train = None

        lr = self.optimizer.param_groups[0]['lr']

        logging.info(f'Epoch {ith_epoch:>3}: TrainLoss {ave_loss_train:.6f} EvalLoss {ave_loss_eval:.6f} ')
        logging.info(f'{"":>11}TrainRMSE {ave_rmse_train:.6f} EvalRMSE {ave_rmse_eval:.6f} ')
        if self.n_epochs:
            logging.info(f'{"":>11}Time since beginning: {timeSince(self._start_time, (ith_epoch - 1) / self.n_epochs)} '
                         f'-- Completed: {(ith_epoch - 1) / self.n_epochs * 100:.1f}% \n')

        is_new_best = False
        if ave_rmse_eval < self.best_val_rmse - self._es_min_delta:
            self.best_val_rmse = ave_rmse_eval
            self.best_epoch = ith_epoch
            self._epochs_since_improvement = 0
            self._steps_at_best = self._total_steps_run
            is_new_best = True
        else:
            self._epochs_since_improvement += 1
        logging.info(f'{"":>11}EvalRMSE {ave_rmse_eval:.6f} '
                     f'(best {self.best_val_rmse:.6f} @ epoch {self.best_epoch}, '
                     f'{self._epochs_since_improvement} eval-epochs / {self._total_steps_run - self._steps_at_best} steps '
                     f'since improvement)')
        patience_left = (self._total_steps_run - self._steps_at_best < int(self._es_patience_steps)
                         if self._es_patience_steps is not None else self._epochs_since_improvement < self._es_patience)
        if self._es_enabled and not patience_left:
            patience_text = (f'{int(self._es_patience_steps):,} steps' if self._es_patience_steps is not None
                             else f'{self._es_patience} eval-epochs')
            logging.info(f'[EARLY STOPPING] Eval RMSE has not improved by at least '
                         f'min_delta for {patience_text} (best={self.best_val_rmse:.6f} '
                         f'@ epoch {self.best_epoch}). Stopping at epoch {ith_epoch}.')
            self._stop_training = True

        tb_log = {f'{self._loss_tb}/train': ave_loss_train, f'{self._loss_tb}/eval': ave_loss_eval,
                  'RMSE/train': ave_rmse_train, 'RMSE/eval': ave_rmse_eval, 'LearningRate': lr}

        if isinstance(ave_loss_per_kp, dict):
            ds_names = sorted(
                {ds for ds, kp in ave_loss_per_kp.keys()} |
                ({ds for ds, kp in ave_loss_per_kp_train.keys()} if isinstance(ave_loss_per_kp_train, dict) else set()))
            single_dataset = len(ds_names) == 1
            for ds in ds_names:
                write_key = None if single_dataset else ds
                if write_key is None:
                    kps = list(self.dataset_constants.KEYPOINTS) if self.dataset_constants is not None else \
                        sorted({kp for (d, kp) in ave_loss_per_kp.keys() if d == ds})
                else:
                    if ds not in self._report_columns:
                        self._report_columns[ds] = sorted(
                            {kp for (d, kp) in ave_loss_per_kp.keys() if d == ds} |
                            ({kp for (d, kp) in ave_loss_per_kp_train.keys() if d == ds}
                             if isinstance(ave_loss_per_kp_train, dict) else set()))
                    kps = self._report_columns[ds]

                loss_per_kp_eval_str = ' '.join(f'{ave_loss_per_kp.get((ds, kp), 0.0):.6f}' for kp in kps)
                rmse_per_kp_eval_str = ' '.join(f'{ave_rmse_per_kp.get((ds, kp), 0.0):.6f}' for kp in kps)
                loss_per_kp_train_str = ' '.join(f'{(ave_loss_per_kp_train or {}).get((ds, kp), 0.0):.6f}' for kp in kps)
                rmse_per_kp_train_str = ' '.join(f'{(ave_rmse_per_kp_train or {}).get((ds, kp), 0.0):.6f}' for kp in kps)
                new_row = '%.6f %.6f %.6f %.6f %.4f %s %s %s %s \n' % (
                    ave_loss_train, ave_rmse_train, ave_loss_eval, ave_rmse_eval, lr,
                    loss_per_kp_train_str, rmse_per_kp_train_str, loss_per_kp_eval_str, rmse_per_kp_eval_str)
                self._write_report_row(write_key, new_row)

                for kp in kps:
                    tag = kp if single_dataset else f'{ds}/{kp}'
                    if (ds, kp) in ave_loss_per_kp:
                        tb_log[f'{self._loss_tb}_per_kp_eval/{tag}'] = ave_loss_per_kp[(ds, kp)]
                    if (ds, kp) in ave_rmse_per_kp:
                        tb_log[f'RMSE_per_kp_eval/{tag}'] = ave_rmse_per_kp[(ds, kp)]
        else:
            loss_per_kp_eval_str = ' '.join(f'{v:.6f}' for v in ave_loss_per_kp.cpu().numpy()) if ave_loss_per_kp is not None else ''
            rmse_per_kp_eval_str = ' '.join(f'{v:.6f}' for v in ave_rmse_per_kp.cpu().numpy()) if ave_rmse_per_kp is not None else ''
            loss_per_kp_train_str = ' '.join(f'{v:.6f}' for v in ave_loss_per_kp_train.cpu().numpy()) if ave_loss_per_kp_train is not None else ''
            rmse_per_kp_train_str = ' '.join(f'{v:.6f}' for v in ave_rmse_per_kp_train.cpu().numpy()) if ave_rmse_per_kp_train is not None else ''
            new_row = '%.6f %.6f %.6f %.6f %.4f %s %s %s %s \n' % (
                ave_loss_train, ave_rmse_train, ave_loss_eval, ave_rmse_eval, lr,
                loss_per_kp_train_str, rmse_per_kp_train_str, loss_per_kp_eval_str, rmse_per_kp_eval_str)
            self._write_report_row(None, new_row)

            if ave_loss_per_kp is not None and self.dataset_constants is not None:
                for kp_idx, kp_name in enumerate(self.dataset_constants.KEYPOINTS):
                    tb_log[f'{self._loss_tb}_per_kp_eval/{kp_name}'] = ave_loss_per_kp[kp_idx].item()
                    tb_log[f'RMSE_per_kp_eval/{kp_name}'] = ave_rmse_per_kp[kp_idx].item()

        self.log(tb_log)

        if is_new_best:
            self.n_best_epochs_seen += 1
            for item in os.listdir(self.outputdir):
                if item.startswith('model_epoch') and not item.endswith('txt'):
                    open(os.path.join(self.outputdir, item), 'w').close()
                    os.remove(os.path.join(self.outputdir, item))
            path_model = os.path.join(self.outputdir, f'model_epoch{ith_epoch}')
            value_dict = {'ave_loss_train': ave_loss_train, 'ave_rmse_train': ave_rmse_train,
                          'ave_loss_eval': ave_loss_eval, 'ave_rmse_eval': ave_rmse_eval,
                          'lr': lr, 'print_every': self.print_every, 'best_epoch': self.best_epoch}
            save_checkpoint(self.model, ith_epoch, self.optimizer, value_dict, path_model,
                             scheduler=self.lr_scheduler, cfg=self.disk_cfg)
            logging.info('saving model...')

            if self.keep_every_n_best_epochs and self.n_best_epochs_seen % self.keep_every_n_best_epochs == 0:
                milestone_path = os.path.join(self.outputdir, f'model_milestone_epoch{ith_epoch}')
                save_checkpoint(self.model, ith_epoch, self.optimizer, dict(value_dict), milestone_path,
                                 scheduler=self.lr_scheduler, cfg=self.disk_cfg)
                logging.info(f'kept milestone checkpoint {os.path.basename(milestone_path)}')

        # training.comparison.save_reached, as main_fillmissing.py: the first eval at or below each
        # target keeps its own checkpoint (model_reached_<factor>x_epoch<N>, never deleted), with the
        # steps and FLOPs this run needed to get there.
        done = {r['factor'] for r in self.reached_reference}
        for target in self.reached_targets:
            if target['factor'] in done or ave_rmse_eval > target['threshold']:
                continue
            reached = {**target, 'epoch': ith_epoch, 'eval_rmse': float(ave_rmse_eval),
                       'steps': self._total_steps_run,
                       'flops': self._total_training_flops_accum if self._flops_per_step is not None else None}
            self.reached_reference.append(reached)
            reached_path = os.path.join(self.outputdir, f"model_reached_{target['factor']:.2f}x_epoch{ith_epoch}")
            save_checkpoint(self.model, ith_epoch, self.optimizer,
                            {'ave_loss_train': ave_loss_train, 'ave_rmse_train': ave_rmse_train,
                             'ave_loss_eval': ave_loss_eval, 'ave_rmse_eval': ave_rmse_eval,
                             'lr': lr, 'reached_reference': reached},
                            reached_path, scheduler=self.lr_scheduler, cfg=self.disk_cfg)
            logging.info(f"[COMPARISON] Eval RMSE {ave_rmse_eval:.6f} reached {target['factor']:.2f}x the "
                         f"reference best ({target['threshold']:.6f}) at epoch {ith_epoch}, "
                         f"step {reached['steps']}: kept {os.path.basename(reached_path)}")

    # ------------------------------------------------------------------------------- lifecycle --

    def train(self, *args, **kwargs):
        """Trainer.train, then _finalize (last epoch's FLOPs, training_perfs.json, last checkpoint)."""
        self._start_time = time.time()
        if self._es_enabled:
            logging.info('[EARLY STOPPING] patience ' +
                         (f'{int(self._es_patience_steps):,} steps (~{math.ceil(int(self._es_patience_steps) / len(self.train_loader))} '
                          f'eval-epochs at {len(self.train_loader):,} steps/epoch)' if self._es_patience_steps is not None else
                          f'{self._es_patience} eval-epochs (~{self._es_patience * len(self.train_loader):,} steps at '
                          f'{len(self.train_loader):,} steps/epoch)') + f', min_delta {self._es_min_delta}')
        result = super().train(*args, **kwargs)
        self._finalize()
        return result

    def _finalize(self):
        """End of run: flush the last epoch's FLOPs and write training_perfs.json and the last checkpoint."""
        ith_epoch = self._ith_epoch
        # training_step's epoch-boundary check only flushes a completed epoch's total once the
        # *next* epoch starts -- there is no "epoch N+1 begins" event after the last epoch, so
        # its total is still sitting unflushed in the running accumulator. Flush it here.
        if self._flops_accum_epoch is not None:
            self._flops_per_epoch_totals.append(self._total_training_flops_accum - self._epoch_flops_start)
            self._epoch_flops_start = self._total_training_flops_accum
            self._flops_accum_epoch = None  # guard against _finalize somehow running twice
        with torch.no_grad():
            eval_dataloader = self.get_eval_dataloader()
            ave_loss_eval, ave_rmse_eval, _, _, _ = run_full_eval_loop(
                self.model, eval_dataloader, self.n_dim, self.criterion_seq, self.disk_cfg,
                self.args.device)
        lr = self.optimizer.param_groups[0]['lr']
        save_checkpoint(
            self.model, ith_epoch, self.optimizer,
            {'ave_loss_eval': ave_loss_eval, 'ave_rmse_eval': ave_rmse_eval, 'lr': lr},
            os.path.join(self.outputdir, f'model_last_epoch{ith_epoch}'),
            scheduler=self.lr_scheduler, cfg=self.disk_cfg)

        # training_perfs.json as main_fillmissing.py writes it for a run that loaded no checkpoint
        # ('total_training' only; layout: DISK/utils/training_perfs.py).
        n_params_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        own_flops = self._total_training_flops_accum if self._flops_per_step is not None else None
        own = {
            'n_params_trainable': n_params_trainable,
            'flops_per_step': self._flops_per_step,
            'flops_per_step_avg': float(np.mean(self._flops_per_step_measurements)) if self._flops_per_step_measurements else None,
            'flops_per_step_std': float(np.std(self._flops_per_step_measurements)) if self._flops_per_step_measurements else None,
            'flops_per_sample_avg': float(np.mean(self._flops_per_sample_measurements)) if self._flops_per_sample_measurements else None,
            'flops_per_sample_std': float(np.std(self._flops_per_sample_measurements)) if self._flops_per_sample_measurements else None,
            'flops_per_epoch_avg': own_flops / max(1, ith_epoch) if own_flops is not None else None,
            'flops_per_epoch_std': float(np.std(self._flops_per_epoch_totals)) if self._flops_per_epoch_totals else None,
            'total_steps_run': self._total_steps_run,
            'total_training_flops': own_flops,
            'final_epoch': ith_epoch,
            'best_epoch': self.best_epoch,
            'best_val_rmse': self.best_val_rmse,
            **({'reached_reference': self.reached_reference} if self.reached_targets or self.reached_reference else {}),
        }
        if self._stop_training:  # only written when early stopping actually ended the run
            own['early_stop'] = ({'patience_steps': int(self._es_patience_steps)} if self._es_patience_steps is not None
                                 else {'patience': self._es_patience}) | {'min_delta': self._es_min_delta}
        training_perfs = {'total_training': {'n_params_total': self.n_params_total, **own}}
        with open(os.path.join(self.outputdir, perfs_record.FILENAME), 'w') as f:
            json.dump(training_perfs, f, indent=2)
        # After training_perfs.json: the comparison reads this run's FLOPs/steps back from it.
        run_comparison.write_end_of_run(self.disk_cfg, self.outputdir, self.comparison_reference)

        for fh in self._file_outputs.values():
            fh.close()


class DatasetEpochCallback(TrainerCallback):
    """Reseeds DISK's per-sample hole-generation transform once per epoch.

    Trainer has no built-in hook for this: its own `set_epoch` convention is for
    DistributedSampler/IterableDataset shuffling, unrelated to DISK's ParentDataset.set_epoch
    (which reseeds AddMissing_LengthProba's per-sample draw). Safe to call from the main process
    even with persistent_workers=True: ParentDataset.epoch is a real shared-memory
    multiprocessing.Value created before any DataLoader/worker fork, so writes here propagate to
    already-running workers without needing to respawn them (see dataset_utils.py:442-454).
    """

    def __init__(self, train_dataset, eval_dataset, start_epoch_offset=0):
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.start_epoch_offset = start_epoch_offset

    def on_epoch_begin(self, args, state, control, **kwargs):
        """Reseed the datasets for this epoch (new crops and holes; the val set stays fixed under fixed_val)."""
        # state.epoch is a float that increments continuously through an epoch, not an integer
        # bumped only at the boundary -- but progress is exactly 0 at on_epoch_begin time, so
        # int(state.epoch) here gives the same phase-epoch integer main_fillmissing.py's loop
        # uses (ith_epoch - start_epoch). Confirmed empirically (Phase 1 parity testing): logged
        # state.epoch=0/1.0/2.0/3.0 -> phase_epoch=0/1/2/3 at each on_epoch_begin, exactly as
        # expected, no off-by-one.
        phase_epoch = int(state.epoch) - self.start_epoch_offset
        set_dataset_epoch(self.train_dataset, phase_epoch)
        # eval_dataset is None under training.fixed_val (see main_fillmissing_trainer.py), so it
        # stays at epoch 0: fixed eval holes, as in main_fillmissing.py's epoch loop.
        set_dataset_epoch(self.eval_dataset, phase_epoch)


class EpochStepScheduler:
    """main_fillmissing.build_scheduler's scheduler, stepped once per epoch as main_fillmissing.py steps it.
    Trainer calls step() after every optimizer step; that is a no-op here, and _EpochEndSchedulerStep
    steps the wrapped scheduler at each epoch's end, before that epoch's eval -- so every step's
    learning rate, and the one each eval reports, are main_fillmissing.py's, a last epoch cut short by
    training.num_steps included. (An object with a step() method is also what keeps accelerate from
    wrapping it in its own per-step scheduler.)"""

    def __init__(self, scheduler):
        self.scheduler = scheduler

    def step(self, *args, **kwargs):
        pass

    def epoch_step(self):
        self.scheduler.step()

    def get_last_lr(self):
        return self.scheduler.get_last_lr()

    def state_dict(self):
        return self.scheduler.state_dict()

    def load_state_dict(self, state_dict):
        self.scheduler.load_state_dict(state_dict)


class _EpochEndSchedulerStep(TrainerCallback):
    def __init__(self, scheduler):
        self.scheduler = scheduler

    def on_epoch_end(self, args, state, control, **kwargs):
        self.scheduler.epoch_step()
