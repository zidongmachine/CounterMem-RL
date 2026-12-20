"""Deterministic prompt catalog. No state, history or labels enter the encoder."""
import hashlib
import json
import random
from pathlib import Path
from .expert import DOMAINS, OPS, PROJECTS, families

ROOT = Path(__file__).resolve().parents[1]
QWEN = ROOT / 'work' / 'qwen'
RESULTS = ROOT / 'results'
SPLITS = {'train': (0, 20), 'dev': (20, 26), 'test': (26, 36)}
PROMPT = """根据用户原话为个人长期记忆选择一个操作。
A 新增首个常用值
B 用新值整体更新旧值
C 删除整项长期偏好
D 忽略临时请求、引述或未确认意见
E 检索现有完整记录
F 合并旧值与并列新值
用户原话：
{message}
只输出一个选项字母。"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8') + b'\n')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def catalog():
    items = []
    templates = [families(a) for a in range(6)]
    assert len(set(sum(templates, []))) == 216
    for action, lines in enumerate(templates):
        assert len(lines) == 36
        for family, line in enumerate(lines):
            split, start = next((s, lo) for s, (lo, hi) in SPLITS.items() if lo <= family < hi)
            for p, project in enumerate(PROJECTS):
                for d, (domain, options) in enumerate(DOMAINS.items()):
                    values = options.split()
                    assert len(values) == 6
                    # Same rotation for each intent. Each template covers all six values
                    # for a domain, and each split contains all values for each scope.
                    value = values[(family - start + p + d) % 6] if '{v}' in line else None
                    surface = line.format(v=value)
                    message = f'{project}项目的{domain}，{surface}'
                    items.append(dict(text=message, value=value, field=domain, project=project,
                                      split=split, family=family, action=action))
    assert len(items) == len(set(x['text'] for x in items)) == 12960
    random.Random(135719).shuffle(items)
    return items


def prompts(items):
    return encoded([PROMPT.format(message=item['text']) for item in items])


def prepare():
    rows = catalog()
    data = prompts(rows)
    QWEN.mkdir(parents=True, exist_ok=True)
    path = QWEN / 'prompts.json'
    if path.exists() and path.read_bytes() != data:
        raise ValueError('Move the previous encoder cache before changing prompts')
    if not path.exists():
        path.write_bytes(data)
    print(len(rows), digest(data))


if __name__ == '__main__':
    prepare()
