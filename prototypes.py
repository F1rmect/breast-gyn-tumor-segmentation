"""Ten class prototypes in the image-text space: python prototypes.py examples.csv work

prompts.json holds five sentences per class. examples.csv names labeled training windows of each class, with the columns
class, patient, slide (file name without extension), row, and column.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import read_image
from teachers import ImageText


def mean(x):
    """Mean of unit vectors, scaled to unit length: of the windows of a slide, its patient, and its class."""
    return F.normalize(torch.stack([mean(v) for v in x.values()] if isinstance(x, dict) else x).mean(0), dim=0)


@torch.inference_mode()
def main(args):
    model = ImageText().cuda().eval()
    prompts = json.loads(Path(__file__).with_name('prompts.json').read_text())
    text = torch.stack([mean(list(model.encode_text(sentences))) for sentences in prompts.values()])

    vectors = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(args.examples, newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    for i in range(0, len(rows), 48):
        windows = []
        for row in rows[i:i + 48]:
            folder = f"{args.work}/windows/{row['slide']}"
            spots = np.load(f'{folder}/index.npy')[:, :2]
            number = np.flatnonzero((spots == (int(row['row']), int(row['column']))).all(1))[0]
            windows.append(read_image(folder, number))
        x = torch.from_numpy(np.stack(windows)).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.autocast('cuda', torch.bfloat16):
            x = model(x)
        for row, vector in zip(rows[i:], x):
            vectors[row['class']][row['patient']][row['slide']].append(vector)
    image = torch.stack([mean(vectors[name]) for name in prompts])
    torch.save(F.normalize(0.6 * text + 0.4 * image, dim=1).cpu(), f'{args.work}/prototypes.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('examples')
    parser.add_argument('work')
    main(parser.parse_args())
