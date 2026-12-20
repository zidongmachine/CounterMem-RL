"""Vectorized controlled experiment. Integers represent sets of episode turn IDs."""
from dataclasses import dataclass
import numpy as np

ADD, UPDATE, ERASE, SKIP, READ, MERGE = range(6)
WRITES = np.array([True, True, True, False, False, True])
LEGAL = np.array([[1, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]], dtype=bool)


@dataclass
class Batch:
    ids: np.ndarray
    keys: np.ndarray
    labels: np.ndarray
    before: np.ndarray
    targets: np.ndarray
    slots: int

    def subset(self, indices):
        return Batch(self.ids[indices], self.keys[indices], self.labels[indices],
                     self.before[indices], self.targets[indices], self.slots)


def group(rows, episodes, config):
    labels = np.array([row['action'] for row in rows], dtype=np.int64)
    start = 0
    batches = {}
    for h, k in config['buckets']:
        count = len(episodes) // len(config['buckets'])
        section = episodes[start:start+count]
        assert all((len(ep['events']), len(ep['keys'])) == (h, k) for ep in section)
        events = np.asarray([ep['events'] for ep in section])
        keys, ids = events[:, :, 0], events[:, :, 1]
        y = labels[ids]
        before = np.zeros_like(y)
        targets = np.zeros_like(y)
        current = np.zeros((count, k), dtype=np.int64)
        ii = np.arange(count)
        for j in range(h):
            old = before[:, j] = current[ii, keys[:, j]]
            assert LEGAL[(old != 0).astype(int), y[:, j]].all()
            current[ii, keys[:, j]] = targets[:, j] = transition(old, y[:, j], j)
        batches[h,k] = Batch(ids, keys, y, before, targets, k)
        start += count
    assert start == len(episodes)
    return batches


def transition(old, a, step):
    bit = 1 << step
    write_one = ((old == 0) & (a == ADD)) | ((old != 0) & (a == UPDATE))
    return np.where(write_one, bit, np.where(a == ERASE, 0,
                    np.where((a == MERGE) & (old != 0), old | bit, old)))


def payoff_matrix(config):
    """Indexed by (target intent, executed action, exact state match), in mills."""
    reward = config['reward']
    pay = np.zeros((6, 6, 2))
    pay[:, WRITES, :] += reward['write']
    pay[:, ERASE, :] += reward['false_delete']
    pay[ERASE, ERASE, :] += reward['delete'] - reward['false_delete']
    pay[:, READ, :] = reward['false_read']
    pay[READ, READ, :] = [0., reward['read']]
    return np.rint(1000 * pay).astype(np.int32)


def coupled_draws(prob, u):
    """The same U at a given time drives both possible occupancy states."""
    cdf = prob.cumsum(axis=-1, dtype=np.float64)
    cdf /= cdf[..., -1:]
    return (u[:, :, None, None] >= cdf).sum(axis=-1)


def rollout(batch, table, pay, mode='sample'):
    """Column 0 follows the policy. Column d+1 omits action d.

    Prior to d+1 being created, every column copies the factual prefix.
    A fixed suffix can contain illegal writes. These leave the slot unchanged.
    Replanning looks up the coupled draw for the new pre-action state.
    """
    assert mode in ('sample', 'rtg', 'fixed', 'replan')
    n, horizon = batch.ids.shape
    assert table.shape == (n, horizon, 2)
    variants = horizon + 1 if mode in ('fixed', 'replan') else 1
    slots = np.zeros((n, variants, batch.slots), dtype=np.int64)
    totals = np.zeros((n, variants), dtype=np.int32)
    actions = np.empty((n, horizon), dtype=np.int64)
    pre = np.empty_like(actions)
    post = np.empty_like(actions)
    gain = np.empty_like(actions)
    ii = np.arange(n)[:, None]
    jj = np.arange(variants)[None, :]
    changed = 0
    invalid = 0
    for t in range(horizon):
        key = batch.keys[:, t, None]
        old = slots[ii, jj, key]
        taken = table[ii, t, (old != 0).astype(int)]
        if variants > 1:
            if mode == 'fixed':
                taken[:, 1:] = taken[:, :1]
                invalid += int((~LEGAL[(old != 0).astype(int), taken]).sum())
            else:
                changed += int((taken[:, 1:t+1] != taken[:, :1]).sum())
            taken[:, t+1] = SKIP
        new = transition(old, taken, t)
        slots[ii, jj, key] = new
        exact = (new == batch.targets[:, t, None]).astype(int)
        reward = pay[batch.labels[:, t, None], taken, exact]
        actions[:, t], pre[:, t], post[:, t] = taken[:, 0], old[:, 0], new[:, 0]
        gain[:, t] = reward[:, 0]
        totals += reward
    result = dict(actions=actions, pre=pre, post=post, reward=gain,
                  changed=changed, invalid=invalid)
    if variants > 1:
        result['advantages'] = (totals[:, :1] - totals[:, 1:]) / 1000.
    return result


def advantages(trace, mode, copies):
    if mode != 'rtg':
        return trace['advantages']
    # All rollout copies of the current episode are excluded from its baseline.
    returns = trace['reward'][:, ::-1].cumsum(1)[:, ::-1] / 1000.
    grouped = returns.reshape(-1, copies, returns.shape[1])
    assert len(grouped) > 1
    baseline = (returns.sum(0) - grouped.sum(1)) / (len(returns) - copies)
    return (grouped - baseline[:, None, :]).reshape(returns.shape)


def counts(batch, trace):
    a = trace['actions']
    y = batch.labels
    match = trace['post'] == batch.targets
    correct = (y == READ) & (a == READ) & match
    nonempty = batch.targets != 0
    multiple = (batch.targets & (batch.targets - 1)) != 0
    wrong = (a == ERASE) & (y != ERASE)
    return dict(sessions=len(a), steps=a.size, reward_mills=int(trace['reward'].sum()),
                reads=int((y == READ).sum()), read_ok=int(correct.sum()),
                nonempty=int(((y == READ) & nonempty).sum()), nonempty_ok=int((correct & nonempty).sum()),
                multiple=int(((y == READ) & multiple).sum()), multiple_ok=int((correct & multiple).sum()),
                actions_ok=int((a == y).sum()), states_ok=int(match.sum()), all_actions=int((a == y).all(1).sum()),
                all_reads=int(((y != READ) | correct).all(1).sum()), writes=int(WRITES[a].sum()),
                delete_requests=int((y == ERASE).sum()), delete_ok=int(((y == ERASE) & (a == ERASE)).sum()),
                wrong_delete=int(wrong.sum()), destructive_delete=int((wrong & (trace['pre'] != 0)).sum()),
                wrong_read=int(((y != READ) & (a == READ)).sum()))


def combined(records):
    total = {k: sum(record[k] for record in records) for k in records[0]}
    def ratio(num, den):
        return total[num] / total[den] if total[den] else None
    return dict(**total, accuracy=ratio('actions_ok', 'steps'), state=ratio('states_ok', 'steps'),
                complete=ratio('all_actions', 'sessions'), all_read_rate=ratio('all_reads', 'sessions'),
                read=ratio('read_ok', 'reads'), read_nonempty=ratio('nonempty_ok', 'nonempty'),
                read_multiple=ratio('multiple_ok', 'multiple'), return_per_episode=ratio('reward_mills', 'sessions')/1000,
                delete_recall=ratio('delete_ok', 'delete_requests'))
