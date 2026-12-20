"""Standard-library validation of the secondary experiment and joint exports."""
import csv
from collections import Counter, defaultdict
from .catalog import ROOT, RESULTS, load, digest
from .dataset import read, records
from .fixed import fixed_rows
from .reference import trajectory, payment


def check_extras():
    conf = load(ROOT/'config.json')
    report = RESULTS/'calibration'
    lock = load(report/'selection.json')
    meta = load(report/'evaluation.json')
    assert meta['selection_sha256'] == digest((report/'selection.json').read_bytes())
    assert lock['plan_sha256'] == digest((ROOT/'calibration.json').read_bytes())
    for path,sha in lock['models'].items():
        assert digest((ROOT/'models'/'calibration'/path).read_bytes()) == sha
    for alg, candidates in lock['dev_reward_mills'].items():
        for name, expected in candidates.items():
            total = 0
            for seed in conf['seeds']:
                curve = load(report/f'{name}_{seed}.json')['curves'][alg]
                rewards = [e['dev']['reward_mills'] for e in curve['epochs']]
                assert curve['best_epoch'] == rewards.index(max(rewards))+1
                total += max(rewards)
            assert total == expected
        assert lock['selected'][alg] == max(candidates, key=candidates.get)
    assert lock['export'] == max(('fixed','replan'), key=lambda a:max(lock['dev_reward_mills'][a].values()))
    for reference, exported in zip(fixed_rows(), records(RESULTS/'reads_fixed.jsonl.gz'), strict=True):
        assert reference == exported
    assert digest((RESULTS/'reads_calibrated.jsonl.gz').read_bytes()) == meta['reads_sha256']
    baseline = records(RESULTS/meta['source'])
    selected = {}
    for rec, base in zip(records(RESULTS/'reads_calibrated.jsonl.gz'), baseline, strict=True):
        for key, item in base.items():
            if key not in ('hybrid','hybrid_action'):
                assert rec[key] == item
        selected[rec['episode'],rec['turn']] = rec
    assert len(selected) == meta['queries']
    scores = defaultdict(Counter)
    primary = records(RESULTS/'decisions.jsonl.gz')
    calibrated = records(report/'decisions.jsonl.gz')
    for ep, base, words in zip(read('test'), primary, calibrated, strict=True):
        assert ep['id'] == base['episode'] == words['episode']
        goal = list(trajectory(ep,base['expert']))
        for name, word in words.items():
            if name == 'episode':
                continue
            method, seed = name.split('_')
            counts = scores[name]
            for (_,_,_,y,_,target), (t,_,_,a,old,new) in zip(goal, trajectory(ep,word)):
                counts['reward_mills'] += payment(conf,y,a,target == new)
                counts['read_calls'] += a == 4
                counts['read_detected'] += a == y == 4
                counts['wrong_read'] += a == 4 and y != 4
                counts['wrong_delete'] += a == 2 and y != 2
                counts['destructive_delete'] += a == 2 and y != 2 and bool(old)
                counts['delete_ok'] += a == y == 2
                if y == 4:
                    counts['read_ok'] += a == 4 and target == new
                    counts['nonempty_ok'] += a == 4 and target == new and bool(target)
                    counts['multiple_ok'] += a == 4 and target == new and len(target)>1
                    if method == lock['export']:
                        r = selected[ep['id'],t]
                        assert r['hybrid'][seed] == (sorted(new) if a == 4 else [])
                        assert r['hybrid_action'][seed] == a
    with (report/'metrics.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(scores) == 20
    for row in rows:
        name = row['policy'] + '_' + row['seed']
        for key, value in scores[name].items():
            assert int(row[key]) == value, (name,key,value)
    print('OK: 20 calibrated policies and all fixed/calibrated query exports')


if __name__ == '__main__':
    check_extras()
