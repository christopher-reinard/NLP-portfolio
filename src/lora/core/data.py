import json
from pathlib import Path
from random import Random
from torch.utils.data import Dataset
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


class UnlearningDataset(Dataset):
    def __init__(self, size=1000, seed=SEED):
        rng = Random(seed)

        forget = json.loads((DATA / 'forget_train.json').read_text())
        retain = json.loads((DATA / 'retain_train.json').read_text())

        rng.shuffle(forget)
        rng.shuffle(retain)

        n_forget = int(size * 0.32) # Ratio 0f 32 as 320 out of 1000 rows are forget rows. Keep the ratio.
        n_retain = size - n_forget

        self.rows = (
            [(row, True) for row in forget[:n_forget]]
            + [(row, False) for row in retain[:n_retain]]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]

if __name__ == '__main__':
    prepare()