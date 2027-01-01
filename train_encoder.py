"""Distill the three teachers into the encoder.

torchrun --nproc_per_node 6 train_encoder.py slides.csv work --stage 1
torchrun --nproc_per_node 6 train_encoder.py slides.csv work --stage 2
"""
import argparse
import bisect
import copy
import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from data import read_image, read_table
from model import Encoder, normalize, resize
from teachers import Teachers

BATCH = 576                                                     # windows per step on all GPUs together
# shares: parts of the groups of the column "distill"; a name also stands for all groups that begin with it
STAGES = {
    1: dict(steps=20838, rate=8e-4, warmup=1042, average=(0.996, 0.9995), shares={
        'breast paraffin': 2, 'breast frozen': 2, 'endometrium paraffin': 1, 'endometrium frozen': 1,
        'cervix paraffin': 1, 'cervix frozen': 1, 'ovary paraffin': 1, 'ovary frozen': 1, 'carcinosarcoma': 2,
        'lymph node': 2, 'own': 2}),
    2: dict(steps=24311, rate=2e-4, warmup=500, average=(0.999, 0.9997), shares={
        'lymph node': 30, 'breast paraffin': 28, 'endometrium': 15, 'breast frozen': 13, 'cervix': 12, 'ovary': 12,
        'GTEx': 11, 'biopsy': 11, 'own': 6, 'carcinosarcoma': 2})}
# optical density of hematoxylin, eosin, and a remainder in red, green, and blue
STAINS = (0.650, 0.704, 0.286), (0.072, 0.990, 0.105), (0.268, 0.570, 0.776)


def fill(room, total):
    """Equal numbers for all slides, as far as they have room."""
    level = bisect.bisect_right(range(room.max() + 1), total, key=lambda n: np.minimum(room, n).sum()) - 1
    quota = np.minimum(room, level)
    quota[np.flatnonzero(room > level)[:total - quota.sum()]] += 1
    return quota


def plan(rows, stage):
    """Slide and window for every place in a stage. Windows that have not been used yet come first."""
    size = np.array([len(np.load(f"{row['folder']}/index.npy", mmap_mode='r')) for row in rows])
    used, rng = np.zeros_like(size), np.random.default_rng(0)
    for now in range(1, stage + 1):
        total, places, times, before = STAGES[now]['steps'] * BATCH, [], [], used.copy()
        groups = [(np.array([i for i, row in enumerate(rows) if row['distill'].startswith(group)], int), share)
                  for group, share in STAGES[now]['shares'].items()]
        whole = sum(share for ids, share in groups if len(ids))
        for ids, share in groups:
            if not len(ids):
                continue
            count = math.ceil(total * share / whole)
            n, new = size[ids], np.maximum(size[ids] - before[ids], 0)
            if new.sum() >= count:
                quota = fill(new, count)
            else:                       # all new windows, then full passes and the same part of every slide once more
                passes, rest = divmod(count - new.sum(), n.sum())
                quota = new + passes * n + np.diff(rest * n.cumsum() // n.sum(), prepend=0)
            used[ids] += quota
            if now == stage:
                order = [np.random.default_rng([1, i]).permutation(size[i]) for i in ids]
                part = [np.take(o, np.arange(before[i], used[i]), mode='wrap') for i, o in zip(ids, order)]
                places.append(np.column_stack([np.repeat(ids, quota), np.concatenate(part)])[rng.permutation(count)])
                times.append((np.arange(count) + rng.random(count)) / count)    # every group evenly over the stage
    return np.concatenate(places)[np.argsort(np.concatenate(times))[:total]]


class Batches(Dataset):
    """One item is the part of a step that runs on one GPU."""

    def __init__(self, rows, places, batch):
        self.folders, self.places, self.batch = [row['folder'] for row in rows], places, batch

    def __len__(self):
        return len(self.places) // self.batch

    def __getitem__(self, step):
        places = self.places[step * self.batch:(step + 1) * self.batch]
        return torch.from_numpy(np.stack([read_image(self.folders[slide], number) for slide, number in places]))


def change(x):
    """What the student sees: windows of 256 x 256 pixels, 75% of them with random changes of stain, color, contrast,
    sharpness, and resolution."""
    def rand(c=1):
        return torch.rand(len(x), c, 1, 1, device=x.device)

    x = resize(x, 256)
    stains = torch.tensor(STAINS, device=x.device)
    y = torch.einsum('bihw,ij->bjhw', -x.clamp_min(1 / 255).log(), stains.inverse())
    mean, shift = y.mean((2, 3), keepdim=True), rand(3) - 0.5
    y = (y - mean) * (0.65 + 0.7 * rand(3)) + mean * (1 + 0.7 * shift) + 0.05 * shift
    y = torch.einsum('bihw,ij->bjhw', -y, stains).clamp(-7, 0.5).exp()
    gray = y.mean(1, keepdim=True)
    y = gray + (0.55 + 0.9 * rand()) * (y - gray)
    y = (y - 0.5) * (0.75 + 0.5 * rand()) + 0.5 + 0.18 * (rand() - 0.5)
    y = y.clamp(1e-4, 1) ** (0.78 + 0.44 * rand())
    line = x.new_tensor([0.25, 0.5, 0.25])
    soft = F.conv2d(F.pad(y, (1, 1, 1, 1), mode='replicate'), (line[:, None] * line).expand(3, 1, 3, 3), groups=3)
    y = y + (rand() < 0.45) * (1.35 * rand() - 0.8) * (y - soft)                # sharper or softer
    y = y + (rand() < 0.18) * (0.1 + 0.23 * rand()) * (1 - y)                   # paler
    changed, level = rand() < 0.75, rand()
    y = torch.where(changed, y.clamp(0, 1), x)
    for size, low in (64, 0), (128, 1 / 6):                                     # lower resolution
        y = torch.where(changed & (level >= low) & (level < low + 1 / 6), resize(F.avg_pool2d(y, 256 // size), 256), y)
    return normalize(y)


class Student(nn.Module):
    """The encoder with the heads that predict the features of the teachers."""

    def __init__(self):
        super().__init__()
        def head(width):
            return nn.Sequential(nn.Linear(768, 768), nn.LayerNorm(768), nn.GELU(), nn.Linear(768, width))

        self.encoder, self.text = Encoder(), head(768)
        self.token = nn.ModuleDict(dict(virchow2=head(2560), uni2h=head(1536)))
        self.patches = nn.ModuleDict(dict(virchow2=head(1280), uni2h=head(1536)))
        self.detail = nn.ModuleDict(dict(virchow2=nn.Linear(192, 1280), uni2h=nn.Linear(192, 1536)))

    def forward(self, x):
        _, fine, patches, _, token = self.encoder(x)
        fine, patches = (y.flatten(2).transpose(1, 2) for y in (F.avg_pool2d(fine, 2), patches))
        visual = {t: (self.token[t](token), self.patches[t](patches), self.detail[t](fine)) for t in self.token}
        return visual, self.text(token), token, patches


def scale(x):
    return F.layer_norm(x.float(), x.shape[-1:])


def align(a, b):
    return 0.9 * (1 - F.cosine_similarity(a, b, dim=-1).mean()) + 0.1 * F.smooth_l1_loss(a, b)


def detail(x):
    """The part of the patch features (N, 256, C) that changes faster than once in four patches."""
    fast = torch.fft.fftfreq(16)[:, None] ** 2 + torch.fft.rfftfreq(16) ** 2 > 0.25 ** 2
    x = torch.fft.rfft2(x.transpose(1, 2).unflatten(2, (16, 16))) * fast.to(x.device)
    return torch.fft.irfft2(x, s=(16, 16)).flatten(2).transpose(1, 2)


def divergence(a, b):
    """Kullback-Leibler divergence of the softmax of the last dimension, mean over the rows."""
    return F.kl_div(a.log_softmax(-1).flatten(0, -2), b.softmax(-1).flatten(0, -2), reduction='batchmean')


def crowding(x):
    """Density of the global features of all GPUs on the unit sphere; low if they are spread out."""
    x, world = F.normalize(x.float(), dim=-1), dist.get_world_size()
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.detach())
    parts[dist.get_rank()] = x
    x = torch.cat(parts)
    near = (5 * (x @ x.T - 1)).masked_fill(torch.eye(len(x), dtype=torch.bool, device=x.device), -torch.inf)
    value = near.logsumexp(1).mean() - math.log(len(x) - 1)
    return world * value - (world - 1) * value.detach()         # the gradients are averaged over the GPUs


def similarities(x):
    x = F.normalize(x.float(), dim=-1)
    return x @ x.transpose(1, 2)


def distillation_loss(student, teachers, prototypes, stage):
    (visual, text, token, patches), (goals, goal_text) = student, teachers
    loss = 0.05 * crowding(token)
    for name, goal in goals.items():
        (t, p, d), (goal_t, goal_p) = map(scale, visual[name]), map(scale, goal)
        channels = 16 * divergence(p.transpose(1, 2) / 4, goal_p.transpose(1, 2) / 4)   # where each channel is high
        loss = loss + align(t, goal_t) + align(p, goal_p) + 0.1 * channels + 0.075 * align(d, scale(detail(goal_p)))
        if stage == 2 and name == 'uni2h':
            loss = loss + 0.25 * align(p, goal_p)
    text = F.normalize(text[:len(goal_text)].float(), dim=-1)
    loss = loss + 0.5 * align(text * 768 ** 0.5, goal_text * 768 ** 0.5)
    loss = loss + 0.5 * divergence(10 * text @ prototypes.T, 10 * goal_text @ prototypes.T)
    if stage == 2:
        own, goal = similarities(patches), (similarities(goals['virchow2'][1]) + similarities(goals['uni2h'][1])) / 2
        loss = loss + 0.15 * (F.mse_loss(own, goal) + divergence(10 * own, 10 * goal))
    return loss


def parameter_groups(*modules):
    """Weight decay only for weight matrices."""
    groups = dict(params=[], weight_decay=0.05), dict(params=[], weight_decay=0)
    for module in modules:
        for name, p in module.named_parameters():
            if p.requires_grad:
                groups[p.ndim < 2 or name.endswith(('class_token', 'scale'))]['params'].append(p)
    return groups


def main(args):
    dist.init_process_group('nccl')
    rank, world, device = dist.get_rank(), dist.get_world_size(), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    torch.manual_seed(rank)
    setting, rows = STAGES[args.stage], [row for row in read_table(args.table, args.work) if row['distill']]
    steps, warmup, (first, last) = setting['steps'], setting['warmup'], setting['average']
    loader = DataLoader(Batches(rows, plan(rows, args.stage)[rank::world], BATCH // world), batch_size=None,
                        num_workers=args.workers, pin_memory=True)

    teachers = Teachers().cuda().eval().requires_grad_(False)
    prototypes = torch.load(f'{args.work}/prototypes.pt', weights_only=True).cuda()
    student = Student()
    if args.stage == 2:
        student.load_state_dict(torch.load(f'{args.work}/stage1.pt', weights_only=True))
    student = student.cuda().to(memory_format=torch.channels_last)
    average = copy.deepcopy(student).eval().requires_grad_(False)
    parallel = DistributedDataParallel(student, device_ids=[device], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(parameter_groups(student), betas=(0.9, 0.95), fused=True)

    for step, windows in enumerate(loader, 1):
        if step <= warmup:
            rate = setting['rate'] * step / warmup
        else:
            rate = 1e-5 + (setting['rate'] - 1e-5) * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))) / 2
        for group in optimizer.param_groups:
            group['lr'] = rate
        windows = windows.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255
        seen = change(windows)
        with torch.autocast('cuda', torch.bfloat16):
            with torch.no_grad():
                goals = teachers(windows)
            features = parallel(seen)
        loss = distillation_loss(features, goals, prototypes, args.stage)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1)
        optimizer.step()
        keep = first + (last - first) * (1 - math.cos(math.pi * (step - 1) / (steps - 1))) / 2
        with torch.no_grad():
            for a, b in zip(average.state_dict().values(), student.state_dict().values()):
                if a.is_floating_point():
                    a.lerp_(b, 1 - keep)
        if rank == 0 and step % 50 == 0:
            print(f'step {step} of {steps}, loss {loss.item():.4f}', flush=True)

    for x in average.buffers():                                 # batch normalization: mean over the GPUs
        if x.is_floating_point():
            dist.all_reduce(x)
            x /= world
    if rank == 0:
        torch.save({name: x.cpu() for name, x in average.state_dict().items()}, f'{args.work}/stage{args.stage}.pt')
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('table')
    parser.add_argument('work')
    parser.add_argument('--stage', type=int, choices=STAGES, required=True)
    parser.add_argument('--workers', type=int, default=8)
    main(parser.parse_args())
