"""Train the segmentation network on the fixed encoder: python train_segmentation.py slides.csv work [--seed 1]"""
import argparse
import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data import cut, load, read_table
from model import TumorSegmenter, normalize, resize
from train_encoder import STAINS, Student, parameter_groups

STEPS = 10000
# the groups of the column "segment" and their shares of the blocks
SHARES = {'outline breast': 0.154, 'outline endometrium': 0.099, 'outline cervix': 0.088, 'outline ovary': 0.088,
          'bcss': 0.077, 'expert breast': 0.058, 'expert gynecological': 0.079, 'CAMELYON16': 0.106,
          'CAMELYON17': 0.055, 'free lymph node': 0.085, 'free gynecological': 0.066, 'free breast': 0.044}
# the window in the center of a block: at the border of a tumor, at least half tumor, no tumor, or with any label
CENTERS = {'outline': dict(border=0.25, tumor=0.5, free=0.25), 'bcss': dict(labeled=1),
           'expert': dict(border=0.3, tumor=0.4, free=0.3), 'CAMELYON16': dict(border=0.3, tumor=0.4, free=0.3),
           'CAMELYON17': dict(border=0.5, tumor=0.5), 'free': dict(any=1)}
# tumor-free backgrounds for pasted tumors and the shares of the steps in which they are used
BACKGROUNDS = {'background GTEx': 0.1, 'background endometrial biopsy': 0.05, 'background cervical biopsy': 0.05,
               'free lymph node': 0.08}


def paste(back, donor):
    """Paste the largest tumor area in the center of the donor block into a background block, with a soft edge and with
    colors shifted toward those of the background."""
    tumor = (donor['label'] == 2) & back['here'].repeat(64, 0).repeat(64, 1)
    _, areas, stats, _ = cv2.connectedComponentsWithStats(tumor.astype(np.uint8))
    central = np.unique(areas[128:192, 128:192][tumor[128:192, 128:192]])
    area = areas == central[stats[central, cv2.CC_STAT_AREA].argmax()]

    alpha = cv2.GaussianBlur(cv2.resize(area.astype(np.float32), (1600, 1600)), (11, 11), 2)
    alpha *= (back['here'] & donor['here']).repeat(320, 0).repeat(320, 1)
    inside = alpha >= 0.6 * alpha.max()
    old, new = donor['rgb'][inside].astype(np.float32), back['rgb'][inside].astype(np.float32)
    ratio = 0.75 + 0.25 * ((new.std(0) + 10) / (old.std(0) + 10)).clip(0.7, 1.3)
    shift = 0.25 * (new.mean(0) - old.mean(0)).clip(-50, 50) + (1 - ratio) * old.mean(0)
    alpha = alpha[..., None]
    rgb = (donor['rgb'] * ratio + shift) * alpha + back['rgb'] * (1 - alpha)
    rgb = rgb.round().clip(0, 255).astype(np.uint8)
    label = np.where(area, 2, back['label']).astype(np.uint8)

    low, wide = back['low'].copy(), back['wide'].copy()
    low[352:432, 352:432] = cv2.resize(rgb, (80, 80), interpolation=cv2.INTER_AREA)
    region = np.stack([label == 1, label == 2], -1).astype(np.float32)
    wide[44:54, 44:54] = cv2.resize(region, (10, 10), interpolation=cv2.INTER_AREA)
    return {**back, 'rgb': rgb, 'label': label, 'low': low, 'wide': wide}


class Steps(Dataset):
    """One item is one training step: 8 blocks of 5 x 5 windows."""

    def __init__(self, rows, seed):
        self.seed, self.groups = seed, {}
        for row in rows:
            for group in row['segment'].split('+'):
                self.groups.setdefault(group, {}).setdefault(row['patient'], []).append(row)
        self.sources = sorted({row['source'] for row in rows})
        self.shares, self.backgrounds = ({group: share for group, share in shares.items() if group in self.groups}
                                         for shares in (SHARES, BACKGROUNDS))

    def __len__(self):
        return STEPS

    def __getitem__(self, step):
        rng = random.Random(f'{self.seed} {step}')
        pair = self.pair(rng) if rng.random() < sum(self.backgrounds.values()) else []
        groups = rng.choices(list(self.shares), self.shares.values(), k=8 - len(pair))
        blocks = [self.block(rng, group) for group in groups] + pair
        batch = {name: np.stack([block[name] for block in blocks]) for name in blocks[0]}
        batch['windows'] = batch.pop('rgb').reshape(-1, 5, 320, 5, 320, 3).swapaxes(2, 3)[batch['here']]
        return {name: torch.from_numpy(x) for name, x in batch.items()}

    def draw(self, rng, group):
        """A random slide of a random patient."""
        row = rng.choice(rng.choice(list(self.groups[group].values())))
        return row, load(row['folder'], group.startswith(('free', 'background')))

    def block(self, rng, group):
        """A labeled block. The window chosen for its center may lie anywhere in the block."""
        row, slide = self.draw(rng, group)
        no_tumor, tumor = slide.share.mean((1, 2)).T
        spots = dict(border=(tumor > 0) & (tumor < 1), tumor=tumor >= 0.5, free=no_tumor == 1,
                     labeled=no_tumor + tumor > 0, any=tumor >= 0)
        centers = CENTERS[group.split()[0]]
        first = rng.choices(list(centers), centers.values())[0]
        found = next(x for x in (np.flatnonzero(spots[name]) for name in (first, *centers, 'any')) if len(x))
        r, c = (x + rng.randint(-2, 2) for x in slide.spots[found[rng.randrange(len(found))]])
        coarse = 'outline' in row['segment'] and 'bcss' not in row['segment']
        return dict(cut(slide, r, c), source=self.sources.index(row['source']), free=group.startswith('free'),
                    lymph=group.startswith('CAMELYON'), weight=np.float32(0.5 if coarse else 1))

    def pair(self, rng):
        """A tumor-free block with a pasted tumor, and the same block without it."""
        background = rng.choices(list(self.backgrounds), self.backgrounds.values())[0]
        row, slide = self.draw(rng, background)
        if background == 'free lymph node':
            group = 'CAMELYON16' if rng.random() < 0.65 else 'bcss'
        else:
            group = 'bcss' if row['organ'] == 'breast' and rng.random() < 0.75 else f"outline {row['organ']}"
        # the window in the center of the donor block has to show some tumor and some other tissue
        least = 0.047 if group == 'CAMELYON16' else 0.094
        most = 0.502 if background == 'free lymph node' else 0.753
        donors = [donor for patient in self.groups[group].values() for donor in patient]
        for donor in rng.sample(donors, len(donors)):
            tumor = load(donor['folder'], False)
            share = tumor.share[..., 1].mean((1, 2))
            found = np.flatnonzero((share >= least) & (share <= most))
            if len(found):
                break
        clean = dict(cut(slide, *slide.spots[rng.randrange(len(slide.spots))]),
                     source=self.sources.index(row['source']), free=True, lymph=False, weight=np.float32(1))
        mixed = paste(clean, cut(tumor, *tumor.spots[found[rng.randrange(len(found))]]))
        mixed.update(free=False, lymph=group == 'CAMELYON16',
                     weight=np.float32(0.5 if group.startswith('outline') else 1))
        return [mixed, clean]


@torch.no_grad()
def change(d):
    """Random changes of color -> windows (N, 3, 320, 320) and wide fields (B, 3, 784, 784), RGB from 0 to 1. A block
    and its field are changed in the same way."""
    n, device = len(d['here']), d['here'].device
    block = d['here'].nonzero()[:, 0]                                           # the block of every window
    stains = torch.tensor(STAINS, device=device)

    def rand(*size):
        return torch.rand(n, *size, device=device)

    def mean(x):
        """Mean over the windows of each block: (N, C) -> (B, C)."""
        return torch.zeros(n, x.shape[1], device=device).index_add_(0, block, x) / d['here'].sum((1, 2))[:, None]

    # stain: half of the blocks move a part of the way to a block from another source, with small random changes
    x = d['windows'].float() / 255
    y = -x[:, ::16, ::16].flatten(1, 2).clamp_min(0.01).log() @ stains.inverse()
    center = mean(y.mean(1))
    spread = (mean(y.square().mean(1)) - center.square()).clamp_min(9e-4).sqrt()
    other = rand(n).masked_fill(d['source'][:, None] == d['source'], -1)
    other = torch.where(other.amax(1) >= 0, other.argmax(1), torch.randperm(n, device=device))
    part = (0.08 + 0.32 * rand(1)) * (rand(1) < 0.5)
    gain = 1 + part * ((spread[other] / spread).clamp(0.55, 1.75) - 1 + 0.25 * (rand(3) - 0.5))
    shift = center + part * ((center[other] - center).clamp(-0.28, 0.28) + 0.1 * (rand(3) - 0.5)) - gain * center
    matrix, shift = stains.inverse() @ (gain[:, :, None] * stains), shift @ stains
    power, contrast = 1 + 0.3 * (rand(1, 1, 3) - 0.5), 1 + 0.4 * (rand(1, 1, 1) - 0.5)
    light, color = 0.16 * (rand(1, 1, 1) - 0.5), 1 + 0.6 * (rand(1, 1, 1) - 0.5)

    def stain(x, b):
        y = -x.flatten(1, 2).clamp_min(1 / 255).log() @ matrix[b] + shift[b, None]
        return (-y.clamp(0, 5.55)).exp().view_as(x) ** power[b]

    def tone(x, b):
        x = (x - gray[b]) * contrast[b] + gray[b] + light[b]
        y = (x @ x.new_tensor([0.299, 0.587, 0.114]))[..., None]
        return (y + (x - y) * color[b]).clamp(0, 1)

    x = stain(x, block)
    gray = mean(x.mean((1, 2, 3))[:, None])[:, None, None]
    every = torch.arange(n, device=device)
    field = tone(stain(d['low'].float() / 255, every), every)
    return tone(x, block).permute(0, 3, 1, 2), field.permute(0, 3, 1, 2)


class Heads(nn.Module):
    """Outputs that are used only in training."""

    def __init__(self):
        super().__init__()
        self.field, self.coarse = nn.Conv2d(96, 1, 1), nn.ModuleList([nn.Conv2d(256, 1, 1), nn.Conv2d(128, 1, 1)])
        for layer in self.field, *self.coarse:
            nn.init.constant_(layer.bias, -2)
        self.text = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 10))


def join(x, here):
    """Maps of the windows (N, C, s, s) -> maps of the blocks (B, C, 5s, 5s); windows without tissue are zero."""
    y = x.new_zeros(len(here), 5, 5, *x.shape[1:])
    y[here] = x
    return y.permute(0, 3, 1, 4, 2, 5).flatten(4, 5).flatten(2, 3)


def top_quarter(score, valid):
    """The quarter of the valid positions with the highest scores, for each block."""
    rank = score.detach().masked_fill(~valid, -torch.inf).flatten(2).argsort(2, descending=True).argsort(2)
    return (rank < (valid.flatten(2).sum(2, keepdim=True) + 3) // 4).view_as(valid)


def cross_entropy(z, p, n, weight, lymph=None, free=None):
    """Logits against the shares of tumor (p) and tumor-free tissue (n); positions without a label do not count."""
    z = z.float()
    if lymph is not None:       # CAMELYON: half of the tumor-free weight goes to the quarter with the highest scores
        top = n * top_quarter(z, n > 0)
        top = top * n.sum((2, 3), keepdim=True) / top.sum((2, 3), keepdim=True).clamp_min(1e-8)
        n = torch.where(lymph, (n + top) / 2, n)
    loss = F.binary_cross_entropy_with_logits(z, p / (p + n).clamp_min(1e-8), reduction='none')
    weight = weight * (p + n)
    if free is not None:        # tumor-free slides: only the quarter with the highest loss counts
        weight = weight * (~free | top_quarter(loss, weight > 0))
    return (loss * weight).sum() / weight.sum().clamp_min(1)


def dice_loss(z, p, n, weight):
    q = z.float().sigmoid()
    hit, size, mass = ((x * weight).sum() for x in (q * p, q * (p + n), p))
    return (1 - (2 * hit + 1) / (size + mass + 1)) * (mass > 0)


def segmentation_loss(z, coarse, field, d):
    weight, lymph, free = (d[name][:, None, None, None] for name in ('weight', 'lymph', 'free'))
    n, p = ((d['label'][:, None] == value).float() for value in (1, 2))
    loss = cross_entropy(z, p, n, weight, lymph, free) + 0.5 * dice_loss(z, p, n, weight)
    for x in coarse:
        f = z.shape[-1] // x.shape[-1]
        loss = loss + 0.2 * cross_entropy(x, F.avg_pool2d(p, f), F.avg_pool2d(n, f), weight, lymph)
    n, p = d['wide'].permute(0, 3, 1, 2).chunk(2, 1)
    return loss + 0.35 * (cross_entropy(field, p, n, weight) + 0.5 * dice_loss(field, p, n, weight))


def main(args):
    torch.manual_seed(args.seed)
    rows = [row for row in read_table(args.table, args.work) if row['segment']]
    loader = DataLoader(Steps(rows, args.seed), batch_size=None, num_workers=args.workers, pin_memory=True)
    prototypes = torch.load(f'{args.work}/prototypes.pt', weights_only=True).cuda()
    first = Student()                                           # gives the text targets
    first.load_state_dict(torch.load(f'{args.work}/stage1.pt', weights_only=True))
    first = first.cuda().eval().requires_grad_(False)
    model, heads = TumorSegmenter(), Heads().cuda()
    encoder = torch.load(f'{args.work}/stage2.pt', weights_only=True)
    model.encoder.load_state_dict({name[8:]: x for name, x in encoder.items() if name.startswith('encoder.')})
    model = model.cuda().to(memory_format=torch.channels_last).train()
    model.encoder.eval().requires_grad_(False)

    optimizer = torch.optim.AdamW(parameter_groups(model, heads), betas=(0.9, 0.999), fused=True)
    weights = [x for x in model.parameters() if x.requires_grad]
    average = [x.detach().clone() for x in weights]
    for step, d in enumerate(loader, 1):
        rate = step / 500 if step <= 500 else (1 + math.cos(math.pi * (step - 501) / (STEPS - 500))) / 2
        for group in optimizer.param_groups:
            group['lr'] = 3e-4 * rate
        d = {name: x.cuda(non_blocking=True) for name, x in d.items()}
        windows, field = change(d)
        with torch.autocast('cuda', torch.bfloat16):
            with torch.no_grad():
                goal = first.text(first.encoder(normalize(resize(windows, 256)))[4])
            maps = [join(x, d['here']) for x in model.encode(windows)]
            tumor, steps, whole = model.decode(maps, field, d['present'], details=True)
            coarse, whole = [head(x) for head, x in zip(heads.coarse, steps)], heads.field(whole)
            text = heads.text(F.avg_pool2d(steps[2], 64).permute(0, 2, 3, 1)[d['here']])
        goal = (F.normalize(goal.float(), dim=1) @ prototypes.T / 0.15).softmax(1)
        loss = segmentation_loss(tumor, coarse, whole, d)
        loss = loss + 0.05 * F.kl_div((text.float() / 0.15).log_softmax(1), goal, reduction='batchmean')
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([*weights, *heads.parameters()], 1)
        optimizer.step()
        with torch.no_grad():
            for a, b in zip(average, weights):
                a.lerp_(b, 1 - min(0.999, step / (step + 9)))
        if step % 50 == 0:
            print(f'step {step} of {STEPS}, loss {loss.item():.4f}', flush=True)

    with torch.no_grad():
        for a, b in zip(average, weights):
            b.copy_(a)
    save_file({name: x.cpu().contiguous() for name, x in model.state_dict().items()}, f'{args.work}/model.safetensors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table')
    parser.add_argument('work')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    main(parser.parse_args())
