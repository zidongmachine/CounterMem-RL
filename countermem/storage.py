"""Separate revocation controller. It takes explicit, already authorized commands."""
from .catalog import RESULTS, save
from .dataset import read
from .reference import apply


class Vault:
    def __init__(self, snapshot=None):
        self.values = dict(snapshot or {})
        self.revoked_keys = set()
        self.revoked_users = set()

    def blocked(self, key):
        return key in self.revoked_keys or key[0] in self.revoked_users

    def operate(self, key, action, event):
        if self.blocked(key):
            return frozenset()
        old = self.values.get(key, frozenset())
        new = apply(old, action, event)
        if new:
            self.values[key] = new
        else:
            self.values.pop(key, None)
        return new

    def revoke_key(self, key):
        self.revoked_keys.add(key)
        self.values.pop(key, None)

    def revoke_user(self, user):
        self.revoked_users.add(user)
        for key in list(self.values):
            if key[0] == user:
                self.values.pop(key)


def audit():
    """A separate snapshot for each nonempty prefix, at the currently addressed key."""
    messages = read('messages')
    report = dict(prefixes=0, key_revocations=0, user_revocations=0,
                  rejected_writes=0, isolated_updates=0, cases_with_live_value=0)
    for ep in read('test'):
        store = Vault()
        for t, (index, i) in enumerate(ep['events'], 1):
            user, slot = ep['keys'][index]
            key = (user, ep['project'], slot)
            before = dict(store.values)
            store.operate(key, messages[i]['action'], t)
            assert {k:v for k,v in before.items() if k != key} == {k:v for k,v in store.values.items() if k != key}
            report['isolated_updates'] += 1
            report['prefixes'] += 1
            report['cases_with_live_value'] += int(key in store.values)
            # Sentinels guarantee non-vacuous checks even at the first turn.
            extra = {(user, ep['project'], '_other'), (user, '_elsewhere', slot), ('_other', ep['project'], slot)}
            snapshot = {**store.values, **{k:frozenset({-1}) for k in extra}}
            for scope in ('key','user'):
                trial = Vault(snapshot)
                affected = {key}
                if scope == 'key':
                    trial.revoke_key(key)
                else:
                    trial.revoke_user(user)
                    affected.update(k for k in snapshot if k[0] == user)
                report[scope + '_revocations'] += 1
                expected = {k:v for k,v in snapshot.items() if k not in affected}
                for target in affected:
                    assert trial.blocked(target) and not trial.operate(target, 4, t)
                    for action in (0, 1, 5):
                        assert not trial.operate(target, action, t + 1)
                        report['rejected_writes'] += 1
                assert trial.values == expected
                assert not any(trial.blocked(k) for k in expected)
    save(RESULTS/'storage.json', report)
    print(report)


if __name__ == '__main__':
    audit()
