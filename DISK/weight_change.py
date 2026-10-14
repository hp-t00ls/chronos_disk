"""How much fine-tuning moved each part of a model: relative weight change between two checkpoints.

    python -m DISK.weight_change <pretrained_run_or_checkpoint> <finetuned_run_or_checkpoint> [--out file.tsv]

A run folder means its best checkpoint (model_epoch*). Parameters are grouped by module --
blocks.<i>.time_attn / group_attn / ffn / norms, and in_proj, out_proj, final_norm -- and each group
gets ||W_ft - W_pre|| / ||W_pre|| (Frobenius norms over all its parameters together). Groups that
barely move are candidates to freeze; groups that move a lot are the ones LoRA should adapt
(network.lora.targets / network.lora.layers). Parameters whose shape differs between the two
checkpoints (e.g. a re-sized head) are reported as such, not compared. Written as a TSV next to the
fine-tuned run unless --out is given.
"""
import argparse
import glob
import os

import pandas as pd
import torch


def load_state_dict(path):
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, 'model_epoch*')))
        if not found:
            raise FileNotFoundError(f'no model_epoch* checkpoint in {path}')
        path = found[-1]
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt, path


def group_of(name):
    parts = name.split('.')
    if parts[0] == 'blocks':
        module = parts[2]
        if module not in ('time_attn', 'group_attn', 'ffn'):
            module = 'norms' if 'norm' in module else module
        return f'blocks.{parts[1]}', module
    return 'head', parts[0]


def weight_change(pre_sd, ft_sd):
    sums = {}
    skipped = []
    for name, w_pre in pre_sd.items():
        w_ft = ft_sd.get(name)
        if w_ft is None or w_ft.shape != w_pre.shape or not torch.is_floating_point(w_pre):
            skipped.append(name)
            continue
        key = group_of(name)
        d, n, c = sums.get(key, (0.0, 0.0, 0))
        sums[key] = (d + (w_ft.double() - w_pre.double()).pow(2).sum().item(),
                     n + w_pre.double().pow(2).sum().item(), c + w_pre.numel())
    rows = [{'layer': layer, 'module': module, 'n_params': c, 'sq_change': d, 'sq_pretrained': n}
            for (layer, module), (d, n, c) in sums.items()]
    df = pd.DataFrame(rows).sort_values(['layer', 'module']).reset_index(drop=True)
    return with_relative_change(df), skipped


def with_relative_change(df):
    df = df.copy()
    df['relative_change'] = (df['sq_change'] / df['sq_pretrained']).pow(0.5)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pretrained')
    parser.add_argument('finetuned')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    pre_sd, pre_path = load_state_dict(args.pretrained)
    ft_sd, ft_path = load_state_dict(args.finetuned)
    df, skipped = weight_change(pre_sd, ft_sd)

    print(f'pretrained: {pre_path}\nfine-tuned: {ft_path}\n')
    cols = ['layer', 'module', 'n_params', 'relative_change']
    print(df[cols].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    per_layer = with_relative_change(df.groupby('layer', as_index=False)[['n_params', 'sq_change', 'sq_pretrained']].sum())
    print('\nper layer (all its modules together):')
    print(per_layer[['layer', 'n_params', 'relative_change']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    if skipped:
        print(f'\nnot compared (missing, non-float or reshaped): {skipped}')

    out = args.out or os.path.join(ft_path if os.path.isdir(ft_path) else os.path.dirname(ft_path),
                                   'weight_change_vs_pretrained.tsv')
    df[cols].to_csv(out, sep='\t', index=False)
    print(f'\nwritten: {out}')


if __name__ == '__main__':
    main()
