"""
Hugging Face `transformers.Trainer` integration for DISK -- Phase 0+1+2+3.

The loss/model/eval numerics are NOT reimplemented here: DISKTrainer.compute_loss calls
feed_forward() directly (it already returns a ready-to-backprop scalar loss via
apply_model -> _loss), and DISKTrainer.evaluate() calls train_fillmissing's
compute_loss() (the full-DataLoader eval helper -- aliased on import to avoid confusion with
Trainer.compute_loss, an unrelated per-batch method) directly. Only the orchestration layer
(loop, scheduling, dataset reseeding, checkpointing, reporting, FLOP measurement) is new code,
ported from DISK/main_fillmissing.py's hand-rolled loop. See
/home/hippolyte/.claude/plans/squishy-herding-stroustrup.md for the Phase 0+1 design rationale
(Phase 2/3 extend that same design, not re-planned separately).

Known, disclosed simplifications relative to main_fillmissing.py's loop (not silently dropped):
  - No checkpoint-resume support (training.load) -- main_fillmissing_trainer.py refuses to start
    if it's set. No "ragged history" merge logic in report-file writing as a result.
  - Per-keypoint TensorBoard scalars use Trainer's own global_step as the x-axis (via self.log),
    not epoch number like the old loop's writer.add_scalar(..., global_step=ith_epoch) -- Trainer
    owns TensorBoard logging once report_to=["tensorboard"] is set, and repurposing its writer
    directly is a fragile, version-sensitive HF-internals reach-in not worth it for a cosmetic
    x-axis match.
  - Report files are flushed after every write instead of the old "close/reopen every 50 epochs"
    batching -- simpler, and eval epochs are infrequent enough that this isn't a real cost.
  - auto_test (the post-training subprocess call into test_fillmissing.py) is NOT ported --
    run DISK/test_fillmissing.py manually against the saved checkpoint if needed.
  - The old loop's "skip evaluating right after the very first epoch" quirk
    (main_fillmissing.py:1134, `ith_epoch != start_epoch`) is not replicated -- Trainer's
    eval_strategy="epoch" evaluates every epoch including the first. Harmless, previously
    confirmed in Phase 1 parity testing.
"""
import contextlib
import json
import logging
import os

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import Trainer, TrainerCallback

from DISK.main_fillmissing import _report_filename
from DISK.utils.dataset_utils import set_dataset_epoch
from DISK.utils.train_fillmissing import feed_forward
from DISK.utils.train_fillmissing import compute_loss as run_full_eval_loop
from DISK.utils import run_comparison
from DISK.utils.utils import save_checkpoint, loss_tag

# Fields chronos_collate_fn attaches to a batch dict beyond X/x_supp/mask_holes, passed through
# to feed_forward untouched when present (absent entirely for non-chronos_disk backbones).
_EXTRA_KWARG_KEYS = ('group_ids', 'attention_mask', 'channel_mask', 'batch_kp_names', 'batch_dataset_names')


class DISKTrainer(Trainer):
    """Trainer subclass that routes loss/eval through DISK's existing feed_forward/compute_loss
    helpers instead of reimplementing them, and reproduces main_fillmissing.py's bespoke
    checkpointing/reporting/FLOP-tracking behavior via method overrides
    (see module docstring for exactly what is and isn't ported)."""

    def __init__(self, *args, n_dim, disk_cfg, criterion_seq,
                 dataset_group=None, dataset_constants=None, outputdir=None,
                 keep_every_n_best_epochs=None, comparison_reference=None,
                 flop_remeasure_every_n_steps=None, is_multi_skeleton=False,
                 print_every=1, **kwargs):
        super().__init__(*args, **kwargs)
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
        self.flop_remeasure_every_n_steps = flop_remeasure_every_n_steps
        self.is_multi_skeleton = is_multi_skeleton
        self.print_every = print_every
        es_cfg = disk_cfg.training.get('early_stopping', None) or {}
        self._es_min_delta = es_cfg.get('min_delta', 0.0)

        # min_delta-based "is this the best checkpoint" bookkeeping (main_fillmissing.py:855-862)
        # -- always runs, independent of whether EarlyStoppingCallback is attached.
        self.best_val_rmse = float('inf')
        self.best_epoch = None
        self.n_best_epochs_seen = 0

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

    # ------------------------------------------------------------------ loss / eval numerics --

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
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
        # Full override, not a compute_metrics= callback: this codebase's per-keypoint metrics
        # are dict-valued (keyed by keypoint name, or (dataset_name, keypoint_name) for
        # chronos_disk), which doesn't fit Trainer's default
        # evaluation_loop -> compute_metrics(EvalPrediction(predictions, label_ids)) flat-array
        # contract. Reuse the existing, already-correct full-loader eval helper directly instead.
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

        ith_epoch = int(self.state.epoch or 0)
        if ith_epoch % self.print_every == 0:
            self._report_and_checkpoint(ith_epoch, ave_loss, ave_rmse, loss_per_kp, rmse_per_kp)

        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics

    # --------------------------------------------------------------------------- FLOP tracking --

    def training_step(self, model, inputs, num_items_in_batch=None):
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

        is_new_best = False
        if ave_rmse_eval < self.best_val_rmse - self._es_min_delta:
            self.best_val_rmse = ave_rmse_eval
            self.best_epoch = ith_epoch
            is_new_best = True
        logging.info(f'{"":>11}EvalRMSE {ave_rmse_eval:.6f} (best {self.best_val_rmse:.6f} @ epoch {self.best_epoch})')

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

    # ------------------------------------------------------------------------------- lifecycle --

    def train(self, *args, **kwargs):
        result = super().train(*args, **kwargs)
        self._finalize()
        return result

    def _finalize(self):
        ith_epoch = int(self.state.epoch or 0)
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

        n_params_total = sum(p.numel() for p in self.model.parameters())
        n_params_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        epochs_completed = max(1, ith_epoch)
        training_perfs = {
            'n_params_total': n_params_total,
            'n_params_trainable': n_params_trainable,
            'flops_per_step': self._flops_per_step,
            'flops_per_step_avg': float(np.mean(self._flops_per_step_measurements)) if self._flops_per_step_measurements else None,
            'flops_per_step_std': float(np.std(self._flops_per_step_measurements)) if self._flops_per_step_measurements else None,
            'flops_per_sample_avg': float(np.mean(self._flops_per_sample_measurements)) if self._flops_per_sample_measurements else None,
            'flops_per_sample_std': float(np.std(self._flops_per_sample_measurements)) if self._flops_per_sample_measurements else None,
            'flops_per_epoch_avg': (self._total_training_flops_accum / epochs_completed) if self._flops_per_step is not None else None,
            'flops_per_epoch_std': float(np.std(self._flops_per_epoch_totals)) if self._flops_per_epoch_totals else None,
            'total_steps_run': self._total_steps_run,
            'total_training_flops': self._total_training_flops_accum if self._flops_per_step is not None else None,
            # No checkpoint loading on this path (main_fillmissing_trainer.py refuses training.load),
            # so every run is a from-scratch 'total_training'.
            'final_epoch': ith_epoch,
            'best_epoch': self.best_epoch,
            'best_val_rmse': self.best_val_rmse,
        }
        es_cfg = self.disk_cfg.training.get('early_stopping', None) or {}
        # only written when early stopping actually ended the run
        if bool(es_cfg.get('enabled', False)) and ith_epoch < self.disk_cfg.training.epochs:
            training_perfs['early_stop'] = {'patience': es_cfg.get('patience', 10), 'min_delta': es_cfg.get('min_delta', 0.0)}
        training_perfs = {'total_training': training_perfs}  # layout: DISK/utils/training_perfs.py
        with open(os.path.join(self.outputdir, 'training_perfs.json'), 'w') as f:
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


def build_lambdalr_step_fn(rate, steps_epoch, steps_per_epoch):
    """Step-indexed equivalent of main_fillmissing.py's epoch-indexed LambdaLR lambda.

    Trainer calls lr_scheduler.step() once per optimizer step (every batch) when a custom
    (optimizer, scheduler) tuple is passed via the Trainer constructor's `optimizers=` arg --
    not once per epoch like the current hand-rolled loop (main_fillmissing.py:1120). Flooring
    global_step down to whole epochs before applying the original rate**(epoch // steps_epoch)
    formula reproduces identical LR values at every epoch boundary despite being called every
    batch instead of every epoch.
    """
    def lr_lambda(global_step):
        ith_epoch = global_step // steps_per_epoch
        return rate ** (ith_epoch // steps_epoch)
    return lr_lambda
