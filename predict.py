"""Tumor map of whole-slide images: python predict.py SLIDE [SLIDE ...] [--out FOLDER]"""
import argparse
import io
import math
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import openslide
import torch
from PIL import Image

from model import load_model


def tissue(rgb):
    """Colored pixels that are neither white nor black."""
    rgb = rgb.astype(np.float32) / 255
    high, low, mean = rgb.max(2), rgb.min(2), rgb.mean(2)
    return ((high - low) / np.maximum(high, 1e-6) > 0.045) & (mean > 0.075) & (mean < 0.94) & (high > 0.12)


def decode(jpeg, mode=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), mode)[..., ::-1]


def shrink(jpeg):
    """Window at 10 um per pixel (16 x 16 pixels)."""
    return cv2.resize(decode(jpeg, cv2.IMREAD_REDUCED_COLOR_8), (16, 16), interpolation=cv2.INTER_AREA)


def join(tiles):
    """5 x 5 feature maps -> one map."""
    return torch.cat([torch.cat(row, 2) for row in tiles], 1)


def read_windows(path, pool, mpp=None):
    """Size of the window grid and the windows with tissue: {(row, column): JPEG, 160 um = 320 pixels}."""
    slide = openslide.OpenSlide(path)
    size = slide.dimensions
    mpp = [mpp or float(slide.properties.get(f'openslide.mpp-{axis}', 0)) for axis in 'xy']
    if not all(mpp):
        raise ValueError(f'{path} does not give its pixel size: use --mpp')
    steps = [160 / Fraction(str(m)) for m in mpp]
    xs, ys = ([int(k * step) for k in range(math.ceil(n / step))] for n, step in zip(size, steps))
    w, h = 160 / mpp[0], 160 / mpp[1]

    # candidates: at least 5% tissue on a thumbnail, without specks of fewer than 6 pixels
    mask = tissue(np.asarray(slide.get_thumbnail((1536, 1536)).convert('RGB')))
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    mask &= stats[label, cv2.CC_STAT_AREA] >= 6
    dx, dy = size[0] / mask.shape[1], size[1] / mask.shape[0]
    spots = [(r, c) for r, y in enumerate(ys) for c, x in enumerate(xs)
             if mask[int(y / dy):math.ceil((y + h) / dy), int(x / dx):math.ceil((x + w) / dx)].mean() >= 0.05]

    level = slide.get_best_level_for_downsample(max(1, min(w, h) / 320))
    box = (0, 0, w / slide.level_downsamples[level], h / slide.level_downsamples[level])

    def cut(spot):
        region = slide.read_region((xs[spot[1]], ys[spot[0]]), level, (math.ceil(box[2]), math.ceil(box[3])))
        window = Image.new('RGB', region.size, 'white')
        window.paste(region, mask=region.getchannel('A'))
        window = window.resize((320, 320), Image.BILINEAR, box)
        if tissue(np.asarray(window)[::4, ::4]).mean() < 0.3:
            return None
        jpeg = io.BytesIO()
        window.save(jpeg, 'JPEG', quality=90)       # as in training
        return jpeg.getvalue()

    return (len(ys), len(xs)), {spot: jpeg for spot, jpeg in zip(spots, pool.map(cut, spots)) if jpeg}


@torch.inference_mode()
def predict(path, model, mpp=None, workers=16):
    """Tumor map of a slide, 2.5 um per pixel, 8 bit: 256 x probability, so that tumor is 128 or more. 0 = no tissue."""
    device = next(model.parameters()).device
    half = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    with ThreadPoolExecutor(workers) as pool, torch.autocast(device.type, torch.bfloat16, enabled=half):
        (rows, cols), windows = read_windows(path, pool, mpp)
        result = np.zeros((64 * rows, 64 * cols), np.uint8)
        if not windows:
            return result
        top, left = (min(axis) for axis in zip(*windows))
        windows = {(r - top, c - left): jpeg for (r, c), jpeg in windows.items()}
        inner = result[64 * top:, 64 * left:]

        # the whole slide at low resolution, with a margin of 23 windows
        present = np.zeros((rows + 49, cols + 49), bool)
        low = np.full((16 * (rows + 49), 16 * (cols + 49), 3), 255, np.uint8)
        for (r, c), tile in zip(windows, pool.map(shrink, windows.values())):
            present[r + 23, c + 23] = True
            low[16 * (r + 23):, 16 * (c + 23):][:16, :16] = tile
        present, low = torch.from_numpy(present).to(device), torch.from_numpy(low).to(device).permute(2, 0, 1)

        # blocks of 5 x 5 windows, three windows apart; the inner 3 x 3 windows of each block are kept
        blocks = sorted({(r // 3, c // 3) for r, c in windows})
        blank = [torch.zeros(c, s, s, device=device) for c, s in ((64, 64), (128, 32), (256, 16), (512, 8))]
        features = {}
        for i in sorted({i for i, _ in blocks}):
            first = 3 * i - 1
            features = {spot: maps for spot, maps in features.items() if spot[0] >= first}
            new = [spot for spot in windows if first <= spot[0] < first + 5 and spot not in features]
            for k in range(0, len(new), 64):
                batch = np.stack(list(pool.map(decode, (windows[spot] for spot in new[k:k + 64]))))
                maps = model.encode(torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255)
                features.update(zip(new[k:k + 64], zip(*maps)))
            row = [j for r, j in blocks if r == i]
            for k in range(0, len(row), 8):
                batch = row[k:k + 8]
                grids = [[[features.get((r, c), blank) for c in range(3 * j - 1, 3 * j + 4)]
                          for r in range(first, first + 5)] for j in batch]
                maps = [torch.stack([join([[maps[level] for maps in line] for line in grid]) for grid in grids])
                        for level in range(4)]
                field = torch.stack([low[:, 48 * i:48 * i + 784, 48 * j:48 * j + 784] for j in batch]).float() / 255
                seen = torch.stack([present[3 * i:3 * i + 49, 3 * j:3 * j + 49] for j in batch])
                tumor = model.decode(maps, field, seen)[:, 0, 64:256, 64:256].float().sigmoid()
                tumor = tumor * seen[:, 23:26, 23:26].repeat_interleave(64, 1).repeat_interleave(64, 2)
                for j, tile in zip(batch, (256 * tumor).clamp(max=255).byte().cpu().numpy()):
                    part = inner[192 * i:, 192 * j:][:192, :192]
                    part[:] = tile[:part.shape[0], :part.shape[1]]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slides', nargs='+')
    parser.add_argument('--out', default='results')
    parser.add_argument('--weights', default=Path(__file__).with_name('model.safetensors'))
    parser.add_argument('--mpp', type=float, help='pixel size in um, if the slide file does not give it')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    model = load_model(args.weights, args.device)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for path in args.slides:
        tumor = predict(path, model, args.mpp)
        cv2.imwrite(str(Path(args.out, Path(path).stem + '.png')), tumor)
        print(f'{path}: {(tumor >= 128).sum() * 2.5 ** 2 / 1e6:.2f} mm2 tumor')
