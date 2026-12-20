"""Post-training length and capacity transfer using held-out language families."""
import numpy as np
import torch
from .catalog import ROOT, RESULTS, load, save, digest, encoded
from .dataset import DATA, compressed, generate, read, summary
from .engine import combined, counts, group, payoff_matrix, rollout
from .evaluate import test_tables, write_csv


def run():
    torch.set_num_threads(2)
    conf = load(ROOT / 'config.json')
    extra = dict(conf, data_seed=6531937, per_bucket={'test':120}, buckets=[[48,4],[48,8],[48,12]])
    rows = read('messages')
    episodes = generate(rows, 'test', extra)
    for ep in episodes:
        ep['id'] = ep['id'].replace('test-', 'stress-')
    prior = {digest(encoded(e['events'])) for e in read('test')}
    assert not prior.intersection(digest(encoded(e['events'])) for e in episodes)
    stats = summary(rows, 'test', episodes)
    compressed(DATA/'stress.jsonl.gz', episodes)
    save(RESULTS/'stress.json', dict(data_seed=extra['data_seed'], **stats))
    pay = payoff_matrix(conf)
    batches = group(rows, episodes, extra)
    result = []
    for name, seed, lookup in test_tables(rows, conf):
        recs = []
        for (h,k), b in batches.items():
            d = lookup[b.ids]
            trace = rollout(b, d, pay)
            # Renaming every physical slot must preserve the trajectory.
            renamed = b.subset(slice(None))
            renamed.keys = k - 1 - b.keys
            other = rollout(renamed, d, pay)
            for attr in ('actions','pre','post','reward'):
                assert np.array_equal(trace[attr], other[attr])
            stats = counts(b, trace)
            recs.append(stats)
            result.append(dict(policy=name, seed=seed, turns=h, slots=k, **combined([stats])))
        result.append(dict(policy=name, seed=seed, turns=48, slots='all', **combined(recs)))
    write_csv(RESULTS/'stress.csv', result)
    values = [r['read'] for r in result if r['policy']=='hybrid_replan' and r['slots']=='all']
    print('48-step read', np.mean(values), 'decisions rechecked', len(result)//4*48*len(episodes))


if __name__ == '__main__':
    run()
