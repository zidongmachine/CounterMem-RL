"""Evaluate locked checkpoints and export action traces plus per-read query inputs."""
import csv
from collections import defaultdict
import numpy as np
import torch
from .catalog import ROOT, RESULTS, digest, load, save
from .dataset import DATA, compressed, read
from .engine import LEGAL, READ, combined, counts, group, payoff_matrix, rollout
from .features import features, verify_scores
from .train import ALGS, HEADS, fingerprints, log_policy


def write_csv(path, items):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)


def ids(mask):
    return [i+1 for i in range(32) if int(mask) & (1 << i)]


def encode_actions(values):
    return ''.join('ABCDEF'[int(a)] for a in values)


def trace_name(policy, seed):
    return f'{policy}_{seed}' if seed else policy


def templates(rows, episodes, grouped):
    decisions, reads = [], {}
    cursor = 0
    for batch in grouped.values():
        for r in range(len(batch.ids)):
            ep = episodes[cursor]
            decisions.append(dict(episode=ep['id'], expert=encode_actions(batch.labels[r])))
            recent = {}
            for t, (k, i) in enumerate(ep['events'], 1):
                if rows[i]['value'] is not None:
                    recent[k] = [t]
                if batch.labels[r,t-1] == READ:
                    user, slot = ep['keys'][k]
                    reads[cursor,t] = dict(episode=ep['id'], turn=t, user=user, project=ep['project'],
                                           key=k, slot=slot, expected=ids(batch.targets[r,t-1]),
                                           recent=recent.get(k, []), lex={}, hybrid={}, lex_action={}, hybrid_action={})
            cursor += 1
    return decisions, reads


def test_tables(rows, conf):
    matrices = features(rows, conf, True)
    scores = verify_scores(DATA / 'qwen', rows)
    yield 'qwen', 0, np.where(LEGAL, scores[:,None,:], -np.inf).argmax(-1)
    for seed in conf['seeds']:
        hashes = set()
        for view in ('lex','hybrid'):
            meta = load(RESULTS / 'training' / f'{view}_{seed}.json')
            hashes.add(meta['schedule_sha256'])
            path = HEADS / f'{view}_{seed}.npz'
            assert meta['inputs'] == fingerprints(view)
            assert meta['model_sha256'] == digest(path.read_bytes())
            x = torch.from_numpy(matrices[view])
            with np.load(path, allow_pickle=False) as state:
                for alg in ALGS:
                    table = log_policy(x, torch.from_numpy(state[alg])).argmax(-1).numpy()
                    yield f'{view}_{alg}', seed, table
        assert len(hashes) == 1


def bootstrap(data, denominators):
    """Paired cluster bootstrap of a micro-average. Resample whole sessions across all seeds."""
    comparisons = [(f'{v}_replan', f'{v}_{a}') for v in ('lex','hybrid')
                   for a in ('sft','rtg','fixed')] + [
        ('hybrid_replan','lex_replan'), ('hybrid_replan','qwen'),
        ('hybrid_fixed','lex_fixed'), ('hybrid_rtg','lex_rtg'),
        ('hybrid_fixed','hybrid_sft'), ('hybrid_fixed','hybrid_rtg'),
        ('hybrid_fixed','qwen'), ('lex_fixed','lex_rtg')]
    records = []
    rng = np.random.default_rng(417)
    n = len(denominators)
    index = rng.integers(n, size=(4000, n), dtype=np.int32)
    den = denominators[index].sum(1)
    for lhs, rhs in comparisons:
        # Shape [seed, episode], with broadcasting for the frozen baseline.
        diff = np.stack(data[lhs]) - np.stack(data[rhs])
        mean = diff.mean(0)
        low, high = np.quantile(mean[index].sum(1)/den, [.025, .975])
        by_seed = diff.sum(1)/denominators.sum()
        records.append(dict(lhs=lhs, rhs=rhs, read_delta=mean.sum()/denominators.sum(),
                            ci025=low, ci975=high, seed_min=by_seed.min(), seed_max=by_seed.max(),
                            positive=int((by_seed > 0).sum()), replicates=len(index)))
    return records


def evaluate():
    torch.set_num_threads(2)
    conf = load(ROOT / 'config.json')
    rows, episodes = read('messages'), read('test')
    grouped = group(rows, episodes, conf)
    pay = payoff_matrix(conf)
    decisions, reads = templates(rows, episodes, grouped)
    scores, by_bucket, contrasts = [], [], []
    numerators = defaultdict(list)
    denominator = np.concatenate([(b.labels == READ).sum(1) for b in grouped.values()])
    for policy, seed, table in test_tables(rows, conf):
        pieces, numbers = [], []
        cursor = 0
        for (h, k), batch in grouped.items():
            draws = table[batch.ids]
            tr = rollout(batch, draws, pay)
            pieces.append(counts(batch, tr))
            numbers.append(((batch.labels == READ) & (tr['actions'] == READ)
                            & (batch.targets == tr['post'])).sum(1))
            export = policy.endswith('_replan')
            if export or policy.endswith('_fixed'):
                fixed = rollout(batch, draws, pay, 'fixed')
                live = rollout(batch, draws, pay, 'replan')
                assert np.array_equal(tr['actions'], live['actions'])
                d = live['advantages'] - fixed['advantages']
                contrasts.append(dict(policy=policy, seed=seed, turns=h, slots=k,
                                      interventions=d.size, changed_suffix_steps=live['changed'],
                                      illegal_fixed_steps=fixed['invalid'], different=int((d != 0).sum()),
                                      absolute_delta_sum=float(abs(d).sum())))
            for i in range(len(batch.ids)):
                decisions[cursor][trace_name(policy, seed)] = encode_actions(tr['actions'][i])
                if export:
                    view = policy.split('_')[0]
                    for col in np.flatnonzero(batch.labels[i] == READ):
                        rec = reads[cursor, col + 1]
                        a = int(tr['actions'][i,col])
                        rec[view][str(seed)] = ids(tr['post'][i,col]) if a == READ else []
                        rec[view + '_action'][str(seed)] = a
                cursor += 1
            for offset, mode in enumerate(('even', 'skew')):
                keep = np.arange(offset, len(batch.ids), 2)
                assert all(episodes[cursor - len(batch.ids) + i]['mode'] == mode for i in keep)
                sub = batch.subset(keep)
                by_bucket.append(dict(policy=policy, seed=seed, turns=h, slots=k, mode=mode,
                                      **combined([counts(sub, rollout(sub, draws[keep], pay))])))
        scores.append(dict(policy=policy, seed=seed, **combined(pieces)))
        numerators[policy].append(np.concatenate(numbers))
    compressed(RESULTS/'decisions.jsonl.gz', decisions)
    compressed(RESULTS/'reads.jsonl.gz', reads.values())
    write_csv(RESULTS/'metrics.csv', scores)
    write_csv(RESULTS/'buckets.csv', by_bucket)
    write_csv(RESULTS/'interventions.csv', contrasts)
    write_csv(RESULTS/'paired.csv', bootstrap(numerators, denominator))
    summary = []
    for name in numerators:
        group_scores = [s for s in scores if s['policy'] == name]
        mean = {k: float(np.mean([s[k] for s in group_scores])) for k in scores[0] if k not in ('policy', 'seed')}
        values = [s['read'] for s in group_scores]
        item = dict(policy=name, seeds=len(values), read_sd=float(np.std(values, ddof=1)) if len(values)>1 else 0., **mean)
        summary.append(item)
        print(name, f"read={mean['read']:.4f} multi={mean['read_multiple']:.4f} "
              f"return={mean['return_per_episode']:.3f} wrong_delete={mean['wrong_delete']:.1f}")
    write_csv(RESULTS/'summary.csv', summary)
    save(RESULTS/'evaluation.json', dict(test_sha256=digest((DATA/'test.jsonl.gz').read_bytes()),
                                         episodes=len(episodes), queries=len(reads), policies=len(scores),
                                         outputs={name:digest((RESULTS/name).read_bytes()) for name in
                                                  ('decisions.jsonl.gz','reads.jsonl.gz')}))


if __name__ == '__main__':
    evaluate()
