"""Generate interleaved conversations. Every key is one (user, field) pair."""
import gzip
import json
import random
from collections import Counter, defaultdict
from .catalog import ROOT, RESULTS, SPLITS, catalog, digest, encoded, load, save
from .expert import PROJECTS, DOMAINS, OPS

DATA = ROOT / 'data'
USERS = ('A', 'B')
# A cleared slot may be filled again. Do not claim it was never configured.
REFILL = {2, 4, 10, 11, 17, 23, 29, 31, 35}
# Avoid presupposing there is still a valid choice on an empty read.
CHECK_EMPTY = {1, 2, 3, 5, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19,
               20, 22, 24, 27, 28, 29, 31, 32, 33}


def compressed(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as stream:
        for record in records:
            stream.write(encoded(record) + b'\n')


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def local_plan(rng, size):
    """Build intentions against the reference history only, before choosing wording."""
    active = 0
    plan = []
    for t in range(size):
        if active == 0:
            if not t:
                a = 3 if size > 2 and rng.random() < .22 else 0
            else:
                a = rng.choices([0, 3, 4], [64, 12, 24])[0]
        elif t == size - 1 and rng.random() < .80:
            a = 4
        else:
            a = rng.choices([1, 2, 3, 4, 5], [19, 13, 24, 17, 27 if active < 5 else 0])[0]
        active = 0 if a == 2 else 1 if a in (0, 1) else active + int(a == 5)
        plan.append((a, active))
    return plan


def schedule(rng, horizon, slots, mode):
    while True:
        if mode == 'even':
            lengths = [horizon // slots] * slots
        else:
            lengths = [1] * slots
            hot = rng.randrange(slots)
            lengths[hot] = min(horizon - slots + 1, (2*horizon + 1)//3)
            choices = [i for i in range(slots) if i != hot]
            for _ in range(horizon - sum(lengths)):
                lengths[rng.choice(choices)] += 1
        plans = [local_plan(rng, n) for n in lengths]
        if any(a == 4 and live > 0 for plan in plans for a, live in plan):
            break
    order = [k for k, n in enumerate(lengths) for _ in range(n)]
    rng.shuffle(order)
    return [(k, plans[k].pop(0)[0]) for k in order]


def generate(rows, split, conf):
    rng = random.Random(conf['data_seed'] + list(SPLITS).index(split))
    pools = defaultdict(list)
    for index, item in enumerate(rows):
        if item['split'] == split:
            pools[item['project'], item['field'], item['action']].append(index)
    visits = Counter()
    totals = Counter()
    episodes = []
    for horizon, slots in conf['buckets']:
        n = conf['per_bucket'][split]
        assert horizon % slots == slots % 2 == n % 2 == 0
        for j in range(n):
            project = PROJECTS[(j//2 + j%2 + horizon + slots) % len(PROJECTS)]
            mode = 'even' if j % 2 == 0 else 'skew'
            plan = schedule(rng, horizon, slots, mode)
            # Balance domain coverage for rare operations (especially DELETE).
            counts = [Counter(a for k, a in plan if k//2 == g) for g in range(slots//2)]
            fields = [None] * len(counts)
            for g in sorted(range(len(counts)), key=lambda i: -counts[i][2]):
                available = [f for f in DOMAINS if f not in fields]
                rng.shuffle(available)
                fields[g] = min(available, key=lambda f: sum(
                    totals[project, f, a] * count * (5 if a == 2 else 1)
                    for a, count in counts[g].items()))
                for a, count in counts[g].items():
                    totals[project, fields[g], a] += count
            keys = [[u, f] for f in fields for u in USERS]
            values = [set() for _ in keys]
            cleared = set()
            events = []
            for k, a in plan:
                field = keys[k][1]
                choices = pools[project, field, a]
                if a == 0 and k in cleared:
                    choices = [i for i in choices if rows[i]['family'] in REFILL]
                if a == 4 and not values[k]:
                    choices = [i for i in choices if rows[i]['family'] in CHECK_EMPTY]
                candidates = [i for i in choices if a not in (0, 1, 5) or rows[i]['value'] not in values[k]]
                fewest = min(visits[i] for i in candidates)
                i = rng.choice([i for i in candidates if visits[i] == fewest])
                visits[i] += 1
                if a in (1, 2):
                    values[k].clear()
                if a == 2:
                    cleared.add(k)
                if a in (0, 1, 5):
                    values[k].add(rows[i]['value'])
                events.append([k, i])
            episodes.append(dict(id=f'{split}-{len(episodes)+1:04}', project=project, keys=keys,
                                 mode=mode, events=events))
    return episodes


def check_episode(rows, split, ep):
    keys = ep['keys']
    assert len({tuple(k) for k in keys}) == len(keys)
    assert set(k for k, _ in ep['events']) == set(range(len(keys)))
    truth = [{} for _ in keys]
    cleared = set()
    reads = []
    for t, (key, idx) in enumerate(ep['events'], 1):
        item = rows[idx]
        assert (item['split'], item['project'], item['field']) == (split, ep['project'], keys[key][1])
        a, value, live = item['action'], item['value'], truth[key]
        if a in (0, 1, 5):
            assert (a == 0) == (not live)
            assert a != 0 or key not in cleared or item['family'] in REFILL
            assert value in DOMAINS[item['field']].split() and value in item['text'] and value not in live
            if a == 1:
                live.clear()
            live[value] = t
        elif a == 2:
            assert live
            live.clear()
            cleared.add(key)
        elif a == 4:
            assert live or item['family'] in CHECK_EMPTY
            reads.append(len(live))
        else:
            assert a == 3
    assert any(reads)
    return reads


def summary(rows, split, episodes):
    trace_hashes = set()
    seen = Counter()
    reads = []
    for ep in episodes:
        trace_hashes.add(digest(encoded(ep['events'])))
        seen.update(i for _, i in ep['events'])
        reads.extend(check_episode(rows, split, ep))
    assert len(trace_hashes) == len(episodes)
    dist = Counter(rows[i]['action'] for ep in episodes for _, i in ep['events'])
    return dict(episodes=len(episodes), events=sum(dist.values()), distinct=len(seen),
                families=len({(rows[i]['action'], rows[i]['family']) for i in seen}),
                queries=len(reads), empty=reads.count(0), multiple=sum(x > 1 for x in reads),
                nonempty=sum(x > 0 for x in reads), ops={OPS[i]: dist[i] for i in range(6)},
                episodes_sha256=digest(encoded(episodes)))


def build():
    conf = load(ROOT / 'config.json')
    rows = catalog()
    compressed(DATA / 'messages.jsonl.gz', rows)
    stats = {'messages': len(rows), 'messages_sha256': digest(encoded(rows))}
    for split in SPLITS:
        episodes = generate(rows, split, conf)
        compressed(DATA / (split + '.jsonl.gz'), episodes)
        stats[split] = summary(rows, split, episodes)
        print(split, stats[split], flush=True)
    save(RESULTS / 'dataset.json', stats)


def read(split):
    return list(records(DATA / (split + '.jsonl.gz')))


if __name__ == '__main__':
    build()
