"""Review the original UEA runs and qualify four VALID-only temperature pilots."""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

from user_soft import uea_benchmark as benchmark
from user_soft.legacy_infonce import pairwise_cosine_logits
from user_soft.loss import evaluate_soft
from user_soft.rat_runner import atomic_json
from user_soft.uea_data import sha256
from user_soft.uea_report import write_csv


TEMPERATURES = (1., .5, .25)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verified_fits(root, frozen):
    protocol = frozen['protocol']
    folders = {}
    for name, arch, seed, arm in product(benchmark.DATASETS, benchmark.ARCHITECTURES,
                                         benchmark.SEEDS, benchmark.OBJECTIVES):
        folder = root / 'fits' / frozen['tag'] / name / arch / arm / f'seed_{seed}'
        manifest = read_json(folder / 'manifest.json')
        config = manifest['config']
        if (any(config[key] != value for key, value in protocol.items())
                or (config['dataset'], config['architecture'], config['seed'], config['arm']) != (name, arch, seed, arm)
                or manifest['diagnostic'][-1]['step'] != protocol['updates']
                or sha256(folder / 'checkpoint.pt') != manifest['checkpoint_sha256']
                or (folder / 'test.npz').exists()):
            raise ValueError(f'Original fit is incompatible or TEST was accessed in {folder}')
        if arm == 'hard':
            paired = folders[name, arch, seed, 'soft']
            soft = read_json(paired / 'manifest.json')
            if (manifest['batch_rng_sha256'] != soft['batch_rng_sha256']
                    or manifest['mean_windows'] != soft['mean_windows']
                    or manifest['diagnostic'][0]['train'] != soft['diagnostic'][0]['train']):
                raise ValueError(f'Original pairing failed for {folder}')
        folders[name, arch, seed, arm] = folder
    return folders


def saved_embeddings(folder, manifest, data):
    out = {}
    for split in ('train', 'valid'):
        path = folder / f'{split}.npz'
        if sha256(path) != manifest['embedding_sha256'][split]:
            raise ValueError(f'Unverified embedding {path}')
        with np.load(path, allow_pickle=False) as saved:
            part = getattr(data, split)
            if (not np.array_equal(saved['source_id'], part.sources.numpy())
                    or not np.array_equal(saved['pooled_trial_id'], part.trial_ids)):
                raise ValueError(f'Misaligned source or pooled trial IDs in {path}')
            out[split] = saved['embedding'], saved['pooled']
    return out


def initial_embeddings(data, arch, seed, dim):
    torch.manual_seed(seed)
    model = benchmark.make_model(arch, data.train.channels, dim, data.device)
    out = {}
    for split in ('train', 'valid'):
        pooled, windows, _ = benchmark.encode(model, getattr(data, split), keep_windows=True)
        out[split] = windows, pooled
    return out


def decoder_metrics(embeddings, data):
    _, train = embeddings['train']
    _, valid = embeddings['valid']
    started = perf_counter()
    c, score = benchmark.select_classifier(train, data.train_y, valid, data.valid_y)
    clf = SVC(C=c, gamma='scale').fit(train, data.train_y)
    return {'train': accuracy_score(data.train_y, clf.predict(train)), 'valid': score,
            'c': c, 'seconds': perf_counter()-started}


class FixedProbe:
    def __init__(self, dataset, config):
        self.anchors = {}
        self.config = config
        for split in ('train', 'valid'):
            part = getattr(dataset, split)
            sampler = benchmark.sampler_for(part, config)
            candidates, anchors = sampler.sample(config['anchors'], torch.Generator().manual_seed(9420))
            metadata = part.metadata(candidates.to(dataset.device))
            self.anchors[split] = (candidates, anchors.to(dataset.device), metadata)
        self.device = dataset.device

    @torch.no_grad()
    def evaluate(self, embeddings, split, temperatures):
        candidates, anchors, metadata = self.anchors[split]
        z = torch.as_tensor(embeddings[candidates.numpy()], device=self.device)
        reference = evaluate_soft(z, metadata, (), mode='time_soft', anchor_indices=anchors,
                                  time_offset=self.config['delta'], time_sigma=self.config['sigma'],
                                  temperature=1.)
        q, mask = reference.Q, reference.candidate_mask
        cosine = pairwise_cosine_logits(z, 1., anchor_indices=anchors)
        top_q, top_index = q.topk(3, dim=1)
        hq = -(q*q.clamp_min(1e-30).log()).sum(1).mean().item()
        k = len(candidates)-1
        rows = []
        for temperature in temperatures:
            lp = F.log_softmax((cosine/temperature).masked_fill(~mask, -torch.inf), dim=1)
            p = lp.exp()
            hp = -(p * lp.masked_fill(~mask, 0.)).sum(1).mean().item()
            ce = -(q * lp.masked_fill(~mask, 0.)).sum(1).mean().item()
            if temperature == 1. and abs(ce - reference.loss.item()) > 1e-6:
                raise ValueError(f'Complete cross-entropy disagrees with original loss on {split}')
            p_top = p.gather(1, top_index)
            maxima = p.max(1).values
            bound = 1 / (1 + (k-1)*math.exp(-2/temperature))
            if maxima.max().item() > bound + 1e-6:
                raise ValueError(f'Empirical maximum exceeds cosine bound on {split}')
            rows.append(dict(eval_tau=temperature, k=k, ce=ce, hq=hq, hp=hp, kl=ce-hq,
                             p_upper=bound, p_row_max_mean=maxima.mean().item(), p_max=maxima.max().item(),
                             q_row_max_mean=top_q[:, 0].mean().item(), q_max=top_q.max().item(),
                             p_at_q_top1=p_top[:, 0].mean().item(), p_mass_q_top3=p_top.sum(1).mean().item()))
        return rows


def geometry(embeddings):
    rng = np.random.default_rng(9420)
    count = len(embeddings)
    left = rng.integers(count, size=16384)
    right = (left + rng.integers(1, count, size=left.size)) % count
    pairwise = np.einsum('ij,ij->i', embeddings[left], embeddings[right])
    q05, q50, q95 = np.quantile(pairwise, [.05, .50, .95])
    return dict(resultant_length=float(np.linalg.norm(embeddings.mean(0))),
                cosine_q05=float(q05), cosine_q50=float(q50), cosine_q95=float(q95))


def split_rows(probe, estimates, initial, data, identity, manifest, folder):
    accuracy = decoder_metrics(estimates, data)
    baseline = decoder_metrics(initial, data)
    out = []
    for split in ('train', 'valid'):
        start = perf_counter()
        trained = probe.evaluate(estimates[split][0], split, TEMPERATURES)
        untrained = probe.evaluate(initial[split][0], split, TEMPERATURES)
        fit_tau_index = TEMPERATURES.index(identity['fit_tau'])
        old = manifest['diagnostic']
        delta = trained[fit_tau_index]['ce']-old[-1][split]['ce']
        if abs(untrained[fit_tau_index]['ce']-old[0][split]['ce']) > 1e-4:
            raise ValueError(f'Probe failed to reproduce initialization {identity}, {split}')
        if abs(delta) > 1e-4:
            config = manifest['config']
            model = benchmark.make_model(identity['architecture'], data.train.channels, config['dim'], data.device)
            model.load_state_dict(benchmark._read_checkpoint(folder / 'checkpoint.pt')['model'])
            model.eval()
            part = getattr(data, split)
            direct = benchmark.diagnose(model, part, benchmark.sampler_for(part, config), config)
            if abs(direct['ce']-old[-1][split]['ce']) > 1e-5 or abs(delta) > 1e-3:
                raise ValueError(f'Probe failed to verify checkpoint diagnostics {identity}, {split}')
            print(f'{identity} {split}: same-batch checkpoint CE verified. '
                  f'Exported-embedding CE delta {delta:+.6f} nats', flush=True)
        geometry_fields = geometry(estimates[split][0])
        for metrics, initial_metrics in zip(trained, untrained):
            out.append(dict(**identity, split=split, **metrics, decoder_accuracy=accuracy[split],
                            untrained_accuracy=baseline[split], accuracy_gain=accuracy[split]-baseline[split],
                            svm_c=accuracy['c'], untrained_svm_c=baseline['c'],
                            fit_seconds=manifest['training_seconds'], peak_mib=manifest['peak_bytes']/2**20,
                            diagnostics_seconds=perf_counter()-start, decoder_seconds=accuracy['seconds'],
                            init_ce=initial_metrics['ce'], init_kl=initial_metrics['kl'], **geometry_fields))
    return out


def write_recommendation(review, retrained, original):
    rows = [row for row in [*original, *retrained] if row['dataset'] == 'NATOPS'
            and row['seed'] == 42 and row['arm'] == 'soft' and row['split'] == 'valid'
            and row['fit_tau'] == row['eval_tau']]
    sections = ['# Temperature analysis — VALID only', '',
                '| Encoder | Fit temperature | Initial accuracy | Final accuracy | CE | KL(Q‖P) | '
                'P on top Q | Median cosine | Fit time |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in sorted(rows, key=lambda x: (x['architecture'], -x['fit_tau'])):
        sections.append(f"| {row['architecture']} | {row['fit_tau']:.2f} | {row['untrained_accuracy']:.1%} | "
                        f"{row['decoder_accuracy']:.1%} | {row['ce']:.3f} | {row['kl']:.3f} | "
                        f"{row['p_at_q_top1']:.3%} | {row['cosine_q50']:.3f} | {row['fit_seconds']:.1f} s |")
    sections.extend(['', 'The frozen-geometry analysis rescales fixed cosine logits. Accuracy is invariant in that '
                     'analysis because the embeddings and classifier are fixed. Retraining uses the original '
                     'CNN and Transformer, the same batch stream, and changes only the embedding temperature.', ''])
    improved = [row for row in rows if row['fit_tau'] != 1 and row['accuracy_gain'] >= 0]
    if improved:
        candidate = max(improved, key=lambda x: x['decoder_accuracy'])
        sections.extend(['The most promising exploratory result is '
                         f"{candidate['architecture']} at temperature {candidate['fit_tau']:.2f}. "
                         'It reaches or exceeds its own untrained VALID accuracy. '
                         'The smallest confirmatory step would be one NATOPS seed with Hard and Soft at '
                         'that temperature and the same complete pool. A fresh seed would require two fits. '
                         'No additional comparison has been started.', ''])
    else:
        sections.extend(['The lower-temperature pilots do not recover the VALID accuracy of their matched '
                         'untrained encoders. Keep temperature 1 as the prespecified Hard/Soft comparison '
                         'and report the lower-temperature results as diagnostics. A smaller KL alone is '
                         'insufficient grounds for a second campaign.', ''])
    (review / 'RECOMMENDATION.md').write_text('\n'.join(sections), encoding='utf-8')


def write_original_overview(review, original):
    def mean(rows, key):
        return float(np.mean([row[key] for row in rows]))

    sections = ['# Original campaign diagnostics', '',
                'Values are means over the five paired seeds. Each full CE uses the same fixed '
                'anchor draw, candidate identities and Gaussian target within a split. The '
                'training accuracy is measured on the rows used to fit the decoder.', '',
                '| Dataset | Encoder | Arm | Split | CE | H(Q) | H(P) | KL change | '
                'Mean row max P / max Q | P on top Q | Untrained → trained accuracy |',
                '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for dataset, arch, arm, split in product(benchmark.DATASETS, benchmark.ARCHITECTURES,
                                             benchmark.OBJECTIVES, ('train', 'valid')):
        rows = [r for r in original if (r['dataset'], r['architecture'], r['arm'], r['split'], r['eval_tau'])
                == (dataset, arch, arm, split, 1.)]
        m = {key: mean(rows, key) for key in ('ce', 'hq', 'hp', 'init_kl', 'kl', 'p_row_max_mean',
                                             'q_row_max_mean', 'p_at_q_top1', 'untrained_accuracy', 'decoder_accuracy')}
        sections.append(f"| {dataset} | {arch} | {arm} | {split} | {m['ce']:.3f} | {m['hq']:.3f} | "
                        f"{m['hp']:.3f} | {m['init_kl']:.3f} → {m['kl']:.3f} | "
                        f"{m['p_row_max_mean']:.3%} / {m['q_row_max_mean']:.2%} | "
                        f"{m['p_at_q_top1']:.3%} | {m['untrained_accuracy']:.1%} → "
                        f"{m['decoder_accuracy']:.1%} |")
    valid = [r for r in original if r['eval_tau'] == 1. and r['split'] == 'valid']
    n_kl = sum(r['kl'] < r['init_kl'] for r in valid)
    drops = sum(r['kl'] < r['init_kl'] and r['accuracy_gain'] < 0 for r in valid)
    sections.extend(['', f'Full VALID KL fell in {n_kl}/{len(valid)} fits. In {drops} of those '
                     'fits the VALID accuracy was lower than the untrained reference. The loss '
                     'and classifier therefore provide distinct evidence about the representations.', '',
                     '## Rescaling the same embeddings', '',
                     '| Dataset | Training temperature | Evaluation temperature | Mean VALID KL | '
                     'Empirical mean row max P | Mean P on top Q | Theoretical max P |',
                     '|---|---:|---:|---:|---:|---:|---:|'])
    for dataset, tau in product(benchmark.DATASETS, TEMPERATURES):
        rows = [r for r in original if r['dataset'] == dataset and r['split'] == 'valid' and r['eval_tau'] == tau]
        sections.append(f"| {dataset} | 1.00 | {tau:.2f} | {mean(rows, 'kl'):.3f} | "
                        f"{mean(rows, 'p_row_max_mean'):.3%} | {mean(rows, 'p_at_q_top1'):.3%} | "
                        f"{mean(rows, 'p_upper'):.3%} |")
    sections.extend(['', 'This operation leaves the cosine ordering, Q and downstream accuracy fixed. '
                     'The exact per-run values, absolute maxima, top-three mass and times are in '
                     '[paired diagnostics](paired_diagnostics.csv) and [frozen-geometry results](frozen_geometry_temperature.csv).', ''])
    (review / 'ORIGINAL_DIAGNOSTICS.md').write_text('\n'.join(sections), encoding='utf-8')


def run(root, device):
    torch.set_num_threads(2)
    frozen = read_json(root / 'campaign_manifest.json')
    protocol = frozen['protocol']
    folders = verified_fits(root, frozen)
    review = root / 'temperature_validation'
    pilot_refs = {root / row['reference'] for row in frozen['pilot']}
    if len(pilot_refs) != 4 or pilot_refs != {folder / 'manifest.json' for (_, _, seed, arm), folder
                                              in folders.items() if seed == 42 and arm == 'soft'}:
        raise ValueError('Pilot provenance does not match the four reused original fits')
    fit_records = []
    for (name, arch, seed, arm), folder in folders.items():
        path = folder / 'manifest.json'
        manifest = read_json(path)
        fit_records.append(dict(dataset=name, architecture=arch, seed=seed, arm=arm,
                                updates=manifest['diagnostic'][-1]['step'], reused_pilot=path in pilot_refs,
                                manifest=path.relative_to(root).as_posix(),
                                checkpoint_sha256=manifest['checkpoint_sha256']))
    atomic_json(root / 'completed_fit_manifest.json', dict(count=len(fit_records),
                reused_pilots=len(pilot_refs), new_fits=len(fit_records)-len(pilot_refs), fits=fit_records))
    atomic_json(review / 'state.json', dict(phase='frozen_geometry', original_fits=len(folders)))
    original, retrained, dynamics = [], [], []
    cache = review / 'frozen_geometry_temperature.csv'
    if cache.exists():
        identity_fields = ('dataset', 'architecture', 'arm', 'split')
        with cache.open(encoding='utf-8', newline='') as stream:
            original = [{key: value if key in identity_fields else int(value) if key in ('seed', 'k') else float(value)
                         for key, value in row.items()} for row in csv.DictReader(stream)]
        expected = {(*keys, split, tau) for keys in folders for split, tau in product(('train', 'valid'), TEMPERATURES)}
        actual = {(r['dataset'], r['architecture'], r['seed'], r['arm'], r['split'], r['eval_tau']) for r in original}
        if actual != expected or len(original) != len(expected) or any(row['fit_tau'] != 1. for row in original):
            raise ValueError('Incomplete frozen-geometry cache')
        print('Reused all 240 verified frozen-geometry rows', flush=True)
    else:
        for name in benchmark.DATASETS:
            data = benchmark.PreparedDataset(name, review, device)
            if data.archive_sha256 != frozen['benchmark_data'][name]['archive_sha256']:
                raise ValueError(f'Unexpected validation archive for {name}')
            probe = FixedProbe(data, protocol)
            for arch, seed in product(benchmark.ARCHITECTURES, benchmark.SEEDS):
                initial = initial_embeddings(data, arch, seed, protocol['dim'])
                for arm in benchmark.OBJECTIVES:
                    folder = folders[name, arch, seed, arm]
                    manifest = read_json(folder / 'manifest.json')
                    estimates = saved_embeddings(folder, manifest, data)
                    identity = dict(dataset=name, architecture=arch, seed=seed, arm=arm, fit_tau=1.)
                    original.extend(split_rows(probe, estimates, initial, data, identity, manifest, folder))
            print(f'{name}: complete paired TRAIN and VALID diagnostics', flush=True)
            del probe, data
        write_csv(review / 'paired_diagnostics.csv', [row for row in original if row['eval_tau'] == 1.])
        write_csv(cache, original)
        write_original_overview(review, original)

    data = benchmark.PreparedDataset('NATOPS', review, device)
    probe = FixedProbe(data, protocol)
    for arch in benchmark.ARCHITECTURES:
        initial = initial_embeddings(data, arch, 42, protocol['dim'])
        for tau in TEMPERATURES:
            config = dict(protocol, temperature=tau)
            if tau == 1.:
                folder = folders['NATOPS', arch, 42, 'soft']
                manifest = read_json(folder / 'manifest.json')
            else:
                atomic_json(review / 'state.json', dict(phase='retraining', architecture=arch, temperature=tau))
                tag = f'tau_{tau:.2f}'.replace('.', 'p')
                manifest = benchmark.train_job(data, arch, 'soft', 42, config, review, tag, pilot=True)
                folder = review / 'fits' / tag / 'NATOPS' / arch / 'soft' / 'seed_42'
                reference = read_json(folders['NATOPS', arch, 42, 'soft'] / 'manifest.json')
                if manifest['batch_rng_sha256'] != reference['batch_rng_sha256']:
                    raise ValueError(f'Unmatched sampling stream in {folder}')
            identity = dict(dataset='NATOPS', architecture=arch, seed=42, arm='soft', fit_tau=tau)
            for stage in manifest['diagnostic']:
                for split in ('train', 'valid'):
                    dynamics.append(dict(**identity, split=split, step=stage['step'],
                                         training_seconds=stage['training_seconds'],
                                         observed_loss=stage['mean_loss'],
                                         valid_accuracy=stage['validation_svm']['accuracy'], **stage[split]))
            if tau != 1.:
                estimates = saved_embeddings(folder, manifest, data)
                retrained.extend(split_rows(probe, estimates, initial, data, identity, manifest, folder))

    write_csv(review / 'retraining_summary.csv', [row for row in [*original, *retrained]
              if row['eval_tau'] == row['fit_tau'] and row['dataset'] == 'NATOPS'
              and row['arm'] == 'soft' and row['seed'] == 42])
    write_csv(review / 'retraining_dynamics.csv', dynamics)
    write_recommendation(review, retrained, original)
    atomic_json(review / 'review_complete.json', dict(original_fits=len(folders), reused_pilots=4,
                new_original_fits=len(folders)-4, new_temperature_fits=4, test_read=False,
                temperatures=list(TEMPERATURES), reference_protocol=protocol))
    atomic_json(review / 'state.json', dict(phase='complete', temperature_fits=4))


def update_final_report(root):
    review = root / 'temperature_validation'
    verified = read_json(review / 'review_complete.json')
    if verified['test_read'] or verified['original_fits'] != 40 or verified['new_temperature_fits'] != 4:
        raise ValueError('Incomplete pre-TEST review')
    path = root / 'REPORT.md'
    existing = path.read_text(encoding='utf-8')
    heading = '## Temperature review before TEST'
    if heading in existing:
        return
    recommendation = (review / 'RECOMMENDATION.md').read_text(encoding='utf-8').split('\n', 1)[1]
    tag = read_json(root / 'campaign_manifest.json')['tag']
    folder = root / 'fits' / tag / 'PEMS-SF' / 'transformer'
    hard_early, soft_early = (
        next(row['training_seconds'] for row in read_json(folder / arm / 'seed_42' / 'manifest.json')['diagnostic']
             if row['step'] == 1000) for arm in ('hard', 'soft'))
    worker_note = ''
    worker_path = root / 'worker_timing.csv'
    if worker_path.is_file():
        with worker_path.open(encoding='utf-8', newline='') as stream:
            timing = list(csv.DictReader(stream))
        fresh = [float(row['seconds']) for row in timing if row['worker'] == 'fresh_process']
        if fresh:
            worker_note = (f'\nAfter the active fit completed, the {len(fresh)} remaining fits ran in independent '
                           f'Python/CUDA processes and took {min(fresh):.1f}–{max(fresh):.1f} s each. '
                           'The verified sampler replay gives the same workload within each seed. '
                           '[Resource audit](RESOURCE_AUDIT.md) · [Worker times](worker_timing.csv) · '
                           '[Sampler replay](sampling_load_audit.csv)\n\n')
    with path.open('a', encoding='utf-8') as stream:
        stream.write(f'\n{heading}\n\n'
                     'Verified 40 original checkpoints, including four reused Soft-Time pilots. '
                     'The original trainer finished before the diagnostic phase. Its automatic TEST entry '
                     'was blocked by temporarily moving the NATOPS archive out of its scoring path. The file '
                     'was restored with the original hash after the VALID-only review. All scoring in the '
                     'main results refers to the original temperature 1 cohort. No TEST labels or scores '
                     'are produced for the temperature pilots.\n\n'
                     '[Completed fit manifest](completed_fit_manifest.json) · '
                     '[Original TRAIN/VALID diagnostics](temperature_validation/ORIGINAL_DIAGNOSTICS.md) · '
                     '[Frozen-geometry temperature sweep](temperature_validation/frozen_geometry_temperature.csv) · '
                     '[Temperature pilot dynamics](temperature_validation/retraining_dynamics.csv)\n\n'
                     'Operational timing varied during the original campaign. The seed 42 PEMS-SF '
                     f'Transformer Hard run took {hard_early:.1f} s for its first 1,000 updates during a period of '
                     f'high GPU allocation, whereas the separate pilot for Soft took {soft_early:.1f} s. The campaign '
                     'kept its original settings. The measured timings describe these runs and do not '
                     'isolate the computational cost of positive sampling.\n'
                     f'{worker_note}'
                     f'{recommendation}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=benchmark.ROOT)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.root, torch.device(args.device))
