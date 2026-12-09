"""Frozen-checkpoint factorial gradient pilot for Achilles Soft-Time."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from user_soft.data import load_official_splits, sha256
from . import run_time_soft as temporal
from . import soft_trial_safe as encoder
from .factorial_estimators import factorial_loss

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/stime_condivise_1e_ext4_2d/thesis_completion/gradient_pilot'
FITS = ROOT / 'results/figura_2/fig2d/output/metriche/time_soft_10seed/run_001/fits/seed_42/time_soft/transformer/fold_0/checkpoints'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the fixed full-pool gradient pilot')
    torch.manual_seed(42)
    device = torch.device('cuda:0')
    rows = load_official_splits(ROOT, 'achilles', 0)['train']
    data = temporal.prepare_windows({k: getattr(rows, k) for k in ('neural', 'behavior', *temporal.ROW_FIELDS)})
    sampler = temporal.TimeSoftSampler(data['time_id'], data['trial_id'], 10, 2.)
    batch_rng = torch.Generator().manual_seed(9420)
    indices, anchors = sampler.sample(512, batch_rng)
    stamps, trials = data['time_id'][indices].to(device), data['trial_id'][indices].to(device)
    anchors = anchors.to(device)
    mask = anchors[:, None] != torch.arange(len(indices), device=device)
    residual = stamps[None, :] - stamps[anchors, None] - 10
    target = torch.exp(-.5 * (residual.float() / 2).square())
    target = target.masked_fill((trials[None, :] != trials[anchors, None]) | ~mask, 0)
    target = target / target.sum(1, keepdim=True)
    windows = data['windows'][indices].to(device)
    output = []
    for step in (500, 5000, 10000):
        start = time.perf_counter()
        checkpoint = FITS / f'step_{step:05}.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['step'] != step:
            raise ValueError(f'Checkpoint step mismatch: {checkpoint}')
        model = encoder.make_model('transformer', windows.shape[-1], 3, device)
        model.load_state_dict(saved['model'])
        model.eval()
        z = F.normalize(encoder._encode(model, windows), dim=1)
        scores = z[anchors] @ z.T
        params = tuple(model.parameters())
        rng = torch.Generator(device=device).manual_seed(10000 + step)
        def gradient(positive, denominator):
            loss = factorial_loss(scores, target, mask, positive, denominator, rng, sample_size=512)
            grad = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=False)
            return loss.detach(), torch.cat([x.reshape(-1) for x in grad]).detach()
        reference_loss, reference = gradient('exact', 'full')
        for arm, positive, denominator in (
            ('B', 'exact', 'reduced'), ('C', 'sampled', 'full'), ('D', 'sampled', 'reduced')):
            gradients, losses = [], []
            for _ in range(64):
                loss, grad = gradient(positive, denominator)
                losses.append(loss.item())
                gradients.append(grad)
            stack = torch.stack(gradients)
            mean = stack.mean(0)
            bias = (mean - reference).square().sum()
            variance = (stack - mean).square().sum(1).mean()
            mse = (stack - reference).square().sum(1).mean()
            output.append(dict(step=step, arm=arm, replicates=len(stack), candidate_count=len(indices),
                anchors=len(anchors), sample_size=512, full_loss=reference_loss.item(),
                sampled_loss_mean=np.mean(losses), sampled_loss_std=np.std(losses, ddof=1),
                full_gradient_norm=reference.norm().item(), mean_gradient_norm=mean.norm().item(),
                empirical_bias_norm=bias.sqrt().item(), relative_bias=bias.sqrt().item()/reference.norm().item(),
                variance_trace=variance.item(), monte_carlo_mean_se=(variance/len(stack)).sqrt().item(),
                mse=mse.item(), decomposition_residual=(mse-bias-variance).item(),
                cosine=F.cosine_similarity(stack, reference[None, :], dim=1).mean().item(),
                norm_ratio=(stack.norm(dim=1)/reference.norm()).mean().item(),
                checkpoint_sha256=sha256(checkpoint), seconds_elapsed=time.perf_counter()-start))
        del model, z, scores
        torch.cuda.empty_cache()
    pd.DataFrame(output).to_csv(OUT/'GRADIENT_DIAGNOSTICS.csv', index=False)
    (OUT/'CONFIG.json').write_text(json.dumps(dict(rat='achilles', seed=42, fold=0,
        batch_seed=9420, repetition_seed='10000+step', dropout='disabled (model.eval())',
        train_updates=0, checkpoints=[500, 5000, 10000], initial_checkpoint='not present',
        mc_repeats=64, warning='Exploratory: finite-MC uncertainty; common one train batch only.'), indent=2), encoding='utf-8')
    print(pd.DataFrame(output)[['step','arm','relative_bias','cosine','monte_carlo_mean_se']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
