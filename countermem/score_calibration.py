"""Score only the four candidates selected and locked in countermem.calibrate."""
from collections import defaultdict
import csv
import numpy as np
import torch
from .catalog import ROOT, RESULTS, digest, load, save
from .dataset import compressed, read, records
from .engine import combined, counts, group, payoff_matrix, rollout
from .evaluate import encode_actions, ids, write_csv
from .features import features
from .train import fingerprints, log_policy
from .calibrate import CHECKPOINTS, LOCK, PLAN, PROTOCOL_HASH, REPORT, matrix


def detailed(batch, trace):
    metrics = counts(batch,trace)
    metrics['read_calls'] = int((trace['actions'] == 4).sum())
    metrics['read_detected'] = int(((trace['actions'] == 4) & (batch.labels == 4)).sum())
    return metrics


def score():
    torch.set_num_threads(2)
    selection = load(LOCK)
    assert digest(PLAN.read_bytes()) == selection['plan_sha256'] == PROTOCOL_HASH
    assert selection['inputs'] == fingerprints('hybrid')
    for name, sha in selection['models'].items():
        assert digest((CHECKPOINTS/name).read_bytes()) == sha
    plan, conf = load(PLAN), load(ROOT/'config.json')
    assert selection['selected'] == {a:max(d,key=d.get) for a,d in selection['dev_reward_mills'].items()}
    rows = read('messages')
    episodes = read('test')
    x = torch.from_numpy(features(rows, conf, True)['hybrid'])
    pay = payoff_matrix(conf)
    groups = group(rows, episodes, conf)
    source = 'reads_fixed.jsonl.gz' if selection['export'] == 'fixed' else 'reads.jsonl.gz'
    queries = {(r['episode'], r['turn']): r for r in records(RESULTS/source)}
    decisions = [{'episode':ep['id']} for ep in episodes]
    scores = []
    for alg, name in selection['selected'].items():
        data = matrix(x, plan['candidates'][name])
        for seed in conf['seeds']:
            path = CHECKPOINTS/f'{name}_{seed}.npz'
            with np.load(path, allow_pickle=False) as state:
                table = log_policy(data, torch.from_numpy(state[alg])).argmax(-1).numpy()
            subtotal = []
            cursor = 0
            for batch in groups.values():
                tr = rollout(batch, table[batch.ids], pay)
                subtotal.append(detailed(batch,tr))
                for row in range(len(batch.ids)):
                    decisions[cursor][f'{alg}_{seed}'] = encode_actions(tr['actions'][row])
                    if alg == selection['export']:
                        for t in np.flatnonzero(batch.labels[row] == 4):
                            event = queries[episodes[cursor]['id'],t+1]
                            assert ids(batch.targets[row,t]) == event['expected']
                            action = int(tr['actions'][row,t])
                            event['hybrid'][str(seed)] = ids(tr['post'][row,t]) if action == 4 else []
                            event['hybrid_action'][str(seed)] = action
                    cursor += 1
            m = combined(subtotal)
            scores.append(dict(policy=alg, candidate=name, seed=seed, **m,
                               read_recall=m['read_detected']/m['reads'],
                               read_precision=m['read_detected']/m['read_calls'] if m['read_calls'] else 0.,
                               delete_precision=m['delete_ok']/max(1,m['delete_ok']+m['wrong_delete'])))
    write_csv(REPORT/'metrics.csv',scores)
    summary = []
    for alg, name in selection['selected'].items():
        detail = [r for r in scores if r['policy'] == alg]
        mean = {k:float(np.mean([r[k] for r in detail])) for k in detail[0] if k not in ('policy','candidate','seed')}
        summary.append(dict(policy=alg, candidate=name, **mean))
        print(alg, name, 'read', round(mean['read'],4), 'nonempty',round(mean['read_nonempty'],4),
              'delete_recall',round(mean['delete_recall'],4),'wrong_delete',mean['wrong_delete'])
    write_csv(REPORT/'summary.csv', summary)
    compressed(REPORT/'decisions.jsonl.gz', decisions)
    compressed(RESULTS/'reads_calibrated.jsonl.gz',queries.values())
    save(REPORT/'evaluation.json', dict(selection_sha256=digest(LOCK.read_bytes()), export=selection['export'],
                                        queries=len(queries), source=source,
                                        reads_sha256=digest((RESULTS/'reads_calibrated.jsonl.gz').read_bytes())))


if __name__ == '__main__':
    score()
