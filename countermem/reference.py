"""Independent reference replay using only Python sets and the standard library."""
from collections import Counter, defaultdict
import csv
from .catalog import ROOT, RESULTS, SPLITS, catalog, digest, encoded, load
from .dataset import read, records, summary
from .expert import OPS


def apply(old, action, turn):
    if action == 0 and not old or action == 1 and old:
        return frozenset([turn])
    if action == 2:
        return frozenset()
    if action == 5 and old:
        return old | {turn}
    return old


def legal(active, action):
    return action in ((1, 2, 3, 4, 5) if active else (0, 2, 3, 4))


def payment(config, y, a, exact):
    terms = config['reward']
    r = 0.
    if a in (0, 1, 2, 5):
        r += terms['write']
    if a == 2:
        r += terms['delete' if y == 2 else 'false_delete']
    if a == 4:
        if y != 4:
            r += terms['false_read']
        elif exact:
            r += terms['read']
    return round(1000 * r)


def decode(word):
    return ['ABCDEF'.index(letter) for letter in word]


def trajectory(ep, word):
    state = defaultdict(frozenset)
    assert len(word) == len(ep['events'])
    for turn, (a, (key, row)) in enumerate(zip(decode(word), ep['events']), 1):
        old = state[key]
        assert legal(old, a)
        new = state[key] = apply(old, a, turn)
        yield turn, key, row, a, old, new


def demo(episode, name):
    rows = read('messages')
    ep = next(e for e in read('test') if e['id'] == episode)
    words = next(d for d in records(RESULTS/'decisions.jsonl.gz') if d['episode'] == ep['id'])
    print(ep['id'], ep['project'], name)
    expert = trajectory(ep, words['expert'])
    for actual, goal in zip(trajectory(ep, words[name]), expert):
        t, key, idx, a, old, after = actual
        y, target = goal[3], goal[5]
        print(f"{t:02d} {ep['keys'][key][0]}  {rows[idx]['text']}")
        indicator = '✓' if target == after and a == y else '×'
        print(f'   {indicator} {OPS[a]} {sorted(old)} → {sorted(after)}  /  参考 {OPS[y]} {sorted(target)}')


def check_data(rows):
    assert rows == catalog()
    stats = load(RESULTS / 'dataset.json')
    assert stats['messages_sha256'] == digest(encoded(rows))
    seen = set()
    for split in SPLITS:
        eps = read(split)
        assert stats[split] == summary(rows, split, eps)
        ids = {i for ep in eps for _, i in ep['events']}
        assert not seen.intersection(ids)
        seen |= ids
    assert len(seen) == len(rows)


def check():
    rows = read('messages')
    check_data(rows)
    test = read('test')
    conf = load(ROOT/'config.json')
    metadata = load(RESULTS/'evaluation.json')
    for file, sha in metadata['outputs'].items():
        assert digest((RESULTS/file).read_bytes()) == sha
    table = {}
    with (RESULTS/'metrics.csv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            name = row['policy'] + ('_' + row['seed'] if row['seed'] != '0' else '')
            table[name] = row
    assert len(table) == metadata['policies']
    scores = defaultdict(Counter)
    outputs = iter(records(RESULTS/'reads.jsonl.gz'))
    n_read = 0
    for ep, labels in zip(test, records(RESULTS/'decisions.jsonl.gz'), strict=True):
        assert ep['id'] == labels['episode']
        assert set(labels) == {'episode', 'expert'} | table.keys()
        gold = list(trajectory(ep, labels['expert']))
        latest = {}
        by_turn = {}
        for t, k, i, y, _, target in gold:
            assert rows[i]['action'] == y
            if rows[i]['value'] is not None:
                latest[k] = [t]
            if y == 4:
                rec = by_turn[t] = next(outputs)
                n_read += 1
                assert (rec['episode'], rec['turn'], rec['key']) == (ep['id'], t, k)
                assert [rec['user'], rec['slot']] == ep['keys'][k] and rec['project'] == ep['project']
                assert rec['expected'] == sorted(target) and rec['recent'] == latest.get(k, [])
        for name, expected in table.items():
            counts = scores[name]
            counts['sessions'] += 1
            counts['all_actions'] += labels[name] == labels['expert']
            all_correct = True
            for step, fact in zip(trajectory(ep, labels[name]), gold):
                t, _, _, a, old, new = step
                y, target = fact[3], fact[5]
                exact = new == target
                counts['steps'] += 1
                counts['actions_ok'] += y == a
                counts['states_ok'] += exact
                counts['reward_mills'] += payment(conf, y, a, exact)
                counts['writes'] += a in (0, 1, 2, 5)
                counts['delete_requests'] += y == 2
                counts['delete_ok'] += y == 2 and a == 2
                counts['wrong_delete'] += y != 2 and a == 2
                counts['destructive_delete'] += a == 2 and y != 2 and bool(old)
                counts['wrong_read'] += a == 4 and y != 4
                if y == 4:
                    success = a == 4 and exact
                    all_correct &= success
                    counts['reads'] += 1
                    counts['read_ok'] += success
                    counts['nonempty'] += bool(target)
                    counts['nonempty_ok'] += bool(target) and success
                    counts['multiple'] += len(target) > 1
                    counts['multiple_ok'] += len(target) > 1 and success
                    if expected['policy'].endswith('_replan'):
                        view, seed = name.split('_')[0], expected['seed']
                        assert by_turn[t][view][seed] == (sorted(new) if a == 4 else [])
                        assert by_turn[t][view + '_action'][seed] == a
            counts['all_reads'] += all_correct
    assert next(outputs, None) is None and n_read == metadata['queries']
    for name, row in table.items():
        counts = scores[name]
        for key, value in counts.items():
            assert value == int(row[key]), (name, key, value, row[key])
        assert float(row['read']) == counts['read_ok']/counts['reads']
    print(f'OK: {len(rows)} messages, {len(test)} episodes, {len(table)} policies, '
          f'{n_read} queries, {sum(c["steps"] for c in scores.values())} decisions')
