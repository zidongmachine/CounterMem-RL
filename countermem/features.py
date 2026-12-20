"""The feature boundary accepts only message strings and frozen score rows."""
import shutil
import zlib
import numpy as np
from .catalog import ROOT, QWEN, digest, load, prompts, save
from .dataset import DATA


def lexical(texts, width):
    """Signed hashing over the utterance after its fixed routing prefix."""
    result = np.zeros((len(texts), width), dtype=np.float32)
    for row, message in zip(result, texts):
        _, sep, body = message.partition('，')
        text = body if sep else message
        for length, weight in ((1, .7), (2, 1.), (3, .5)):
            for pos in range(len(text) + 1 - length):
                index = zlib.crc32(text[pos:pos+length].encode('utf-8'))
                row[index % width] += weight if index & 0x80000000 else -weight
    result *= 4. / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-6)
    return result


def verify_scores(folder, rows):
    meta = load(folder / 'cache.json')
    assert meta['letters'] == 'ABCDEFGH' and meta['mode'] == 'logits'
    assert meta['prompt_sha256'] == digest(prompts(rows))
    file = folder / 'logits.npy'
    assert digest(file.read_bytes()) == meta['outputs']['logits.npy']
    logits = np.load(file, allow_pickle=False)
    assert logits.shape == (len(rows), 8) and np.isfinite(logits).all()
    return logits[:, :6]


def install(rows):
    verify_scores(QWEN, rows)
    folder = DATA / 'qwen'
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('cache.json', 'logits.npy'):
        shutil.copyfile(QWEN / name, folder / name)


def features(rows, config, use_qwen):
    x = lexical([r['text'] for r in rows], config['hash_size'])
    out = {'lex': x}
    if use_qwen:
        scores = verify_scores(DATA / 'qwen', rows)
        centered = (scores - scores.mean(1, keepdims=True)) / config['qwen_scale']
        out['hybrid'] = np.concatenate([x, centered], axis=1)
    return out


if __name__ == '__main__':
    from .dataset import read
    install(read('messages'))
