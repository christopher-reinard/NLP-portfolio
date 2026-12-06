import json
from pathlib import Path
from random import Random

from datasets import load_dataset

DATA = Path('src/lora/data')
SEED = 1


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def prepare():
    for name in ('forget', 'retain'):
        split = {'forget': 'forget10', 'retain': 'retain90'}[name]
        rows = list(load_dataset('locuslab/TOFU', split, split='train'))
        Random(SEED).shuffle(rows)
        save(DATA / f'{name}_eval.json', rows[:80])
        save(DATA / f'{name}_train.json', rows[80:])

if __name__ == '__main__':
    prepare()