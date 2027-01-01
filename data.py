import argparse
import csv
import functools
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from predict import decode, read_windows, shrink

cv2.setNumThreads(1)                                            


def read_table(table, work):
    with open(table, newline='', encoding='utf-8-sig') as file:
        return [{**row, 'folder': f"{work}/windows/{Path(row['slide']).stem}"} for row in csv.DictReader(file)]


def prepare(row):
    """Write the windows of a slide.

    images.bin  all windows as JPEG files, one after the other
    low.npy     all windows at 10 um per pixel (N, 16, 16, 3)
    label.npy   their labels, if the slide has a mask (N, 64, 64)
    share.npy   the shares of no tumor and tumor in the quarters of each window (N, 2, 2, 2)
    index.npy   row, column, first byte, and number of bytes of each window
    """
    folder = Path(row['folder'])
    if (folder / 'index.npy').exists():
        return
    with ThreadPoolExecutor(4) as pool:
        (rows, cols), windows = read_windows(row['slide'], pool, float(row.get('mpp') or 0))
        low = list(pool.map(shrink, windows.values()))
    if not windows:
        return print(f"{row['slide']}: no window with tissue, remove the slide from the table")
    spots, size = np.array(list(windows)), np.array([len(jpeg) for jpeg in windows.values()])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'images.bin').write_bytes(b''.join(windows.values()))
    np.save(folder / 'low.npy', np.stack(low))
    if row.get('mask'):
        mask = cv2.imread(row['mask'], cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (64 * rows, 64 * cols) or mask.max() > 2:
            raise ValueError(f"{row['mask']}: expected {64 * rows} rows and {64 * cols} columns of 0, 1, and 2")
        label = np.stack([mask[64 * r:, 64 * c:][:64, :64] for r, c in spots])
        share = [(label == value).reshape(-1, 2, 32, 2, 32).mean((2, 4)) for value in (1, 2)]
        np.save(folder / 'label.npy', label)
        np.save(folder / 'share.npy', np.stack(share, -1).astype(np.float32))
    np.save(folder / 'index.npy', np.column_stack([spots, size.cumsum() - size, size]))


def read_image(folder, number):
    """One window of a slide (320, 320, 3)."""
    start, size = np.load(f'{folder}/index.npy', mmap_mode='r')[number, 2:]
    with open(f'{folder}/images.bin', 'rb') as file:
        file.seek(start)
        return decode(file.read(size))


@functools.lru_cache(256)
def load(folder, free):
    """Positions, labels, and small pictures of the windows of a slide. free: the whole slide is free of tumor."""
    index = np.load(f'{folder}/index.npy')
    rows, cols, n = index[:, 0] + 26, index[:, 1] + 26, len(index)
    table = np.full((rows.max() + 27, cols.max() + 27), -1)     
    table[rows, cols] = np.arange(n)
    return SimpleNamespace(
        folder=folder, spots=index[:, :2], table=table, low=np.load(f'{folder}/low.npy', mmap_mode='r'),
        label=np.broadcast_to(np.uint8(1), (n, 64, 64)) if free else np.load(f'{folder}/label.npy', mmap_mode='r'),
        share=np.broadcast_to(np.float32([1, 0]), (n, 2, 2, 2)) if free else np.load(f'{folder}/share.npy'))


def mosaic(tiles):
    """Tiles (k, k, s, s, ...) -> one map (ks, ks, ...)."""
    k, _, s = tiles.shape[:3]
    return tiles.swapaxes(1, 2).reshape(k * s, k * s, *tiles.shape[4:])


def cut(slide, row, col):
    """The block of 5 x 5 windows around a position and the field of 49 x 49 windows around the block."""
    field = slide.table[row + 2:row + 51, col + 2:col + 51]
    block, present = field[22:27, 22:27], field >= 0
    rgb, label = np.full((5, 5, 320, 320, 3), 255, np.uint8), np.zeros((5, 5, 64, 64), np.uint8)
    for spot in zip(*np.nonzero(block >= 0)):
        rgb[spot], label[spot] = read_image(slide.folder, block[spot]), slide.label[block[spot]]
    low, wide = np.full((49, 49, 16, 16, 3), 255, np.uint8), np.zeros((49, 49, 2, 2, 2), np.float32)
    low[present], wide[present] = slide.low[field[present]], slide.share[field[present]]
    return dict(rgb=mosaic(rgb), label=mosaic(label), here=block >= 0,
                low=mosaic(low), wide=mosaic(wide), present=present)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table')
    parser.add_argument('work')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as processes:
        for _ in processes.map(prepare, read_table(args.table, args.work)):
            pass
