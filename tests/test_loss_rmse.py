"""
The RMSE and the loss must use the same maths for every architecture (so runs of different models
can be compared): DISK.utils.train_fillmissing._rmse / _loss, on one row per (window, keypoint)
with group_ids. Runs with pytest or as a plain script: python tests/test_loss_rmse.py
"""
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from DISK.utils.train_fillmissing import _loss, _rmse, _to_rows

CFG = OmegaConf.create({'training': {'loss': {'type': 'l1', 'mask': True, 'factor': 100, 'quantile_levels': None}}})
CRIT = nn.L1Loss(reduction='none')
T, D = 12, 3


def _mixed_batch():
    """Window 0: 8 keypoints in 3D. Window 1: 5 keypoints in 2D, zero-padded to 3 channels."""
    torch.manual_seed(0)
    R = 13
    group_ids = torch.tensor([0] * 8 + [1] * 5)
    data = torch.randn(R, T, D)
    out = data + 0.3 * torch.randn(R, T, D)
    channel_mask = torch.ones(R, D)
    channel_mask[8:, 2] = 0
    hole = (torch.rand(R, T) < 0.3).float()
    hole[:, 0] = 0
    hole[0, 3] = 1
    hole[8, 4] = 1   # every window has at least one missing keypoint
    return data, out.requires_grad_(), hole.unsqueeze(-1) * channel_mask.unsqueeze(1), group_ids, channel_mask, hole


def test_rmse_is_per_keypoint_euclidean():
    data, out, mask, group_ids, _, hole = _mixed_batch()
    rmse, _ = _rmse(data, out, mask, group_ids)
    for g in (0, 1):
        rows = group_ids == g
        sq = (((out - data) ** 2) * mask)[rows][:, 1:].sum()          # over missing points and their real coordinates
        n_missing_keypoints = hole[rows][:, 1:].sum()                  # NOT the number of coordinates
        assert torch.allclose(rmse[g], torch.sqrt(sq / n_missing_keypoints), rtol=1e-5)


def test_loss_is_normalised_per_keypoint_and_handles_mixed_dimensions():
    data, out, mask, group_ids, channel_mask, _ = _mixed_batch()
    loss = lambda rows: _loss(data[rows], out[rows], mask[rows], torch.zeros(int(rows.sum()), dtype=torch.long),
                              CRIT, CFG, channel_mask=channel_mask[rows])[1]
    for g, n_channels in ((0, 3), (1, 2)):
        rows = group_ids == g
        el = (torch.abs(out - data) * mask)[rows][:, 1:].sum()
        n_missing_keypoints = mask[rows][:, 1:, 0].sum()
        assert torch.allclose(loss(rows), el / n_missing_keypoints, rtol=1e-5)
        # per-coordinate error is the same in both windows, so the loss is proportional to the coordinates
        per_coordinate = el / (n_missing_keypoints * n_channels)
        assert torch.allclose(loss(rows) / per_coordinate, torch.tensor(float(n_channels)), rtol=1e-4)


def test_zero_padded_channels_get_no_gradient():
    data, out, mask, group_ids, channel_mask, _ = _mixed_batch()
    final = _loss(data, out, mask, group_ids, CRIT, CFG, channel_mask=channel_mask)[0]
    grad, = torch.autograd.grad(final, out)
    assert torch.all(grad[8:, :, 2] == 0) and grad[:8].abs().sum() > 0


def test_window_without_a_missing_keypoint_raises():
    data, out, mask, group_ids, channel_mask, hole = _mixed_batch()
    hole = hole.clone()
    hole[8:] = 0
    mask = hole.unsqueeze(-1) * channel_mask.unsqueeze(1)
    for fn in (lambda: _loss(data, out, mask, group_ids, CRIT, CFG, channel_mask=channel_mask),
               lambda: _rmse(data, out, mask, group_ids)):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError('a window without any missing keypoint must raise')


def test_transformer_layout_gives_the_same_numbers_as_rows():
    """(B, T, K, D) tensors reshaped with _to_rows must equal the same batch built row by row."""
    torch.manual_seed(1)
    B, K = 3, 4
    data, out = torch.randn(B, T, K, D), torch.randn(B, T, K, D)
    hole = (torch.rand(B, T, K) < 0.3).float()
    hole[:, 0] = 0
    hole[:, 2, 1] = 1
    mask = hole.unsqueeze(-1).repeat(1, 1, 1, D)
    group_ids = torch.arange(B).repeat_interleave(K)
    rmse, _ = _rmse(_to_rows(data), _to_rows(out), _to_rows(mask), group_ids)
    for b in range(B):
        sq = (((out[b] - data[b]) ** 2) * mask[b])[1:].sum()
        assert torch.allclose(rmse[b], torch.sqrt(sq / hole[b, 1:].sum()), rtol=1e-5)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
