"""Trains an IronRook NNUE on self-play data (PyTorch: MPS on Apple silicon, CUDA, or CPU).

    python train/train.py data/gen0.bin data/gen1.bin --out runs/net1 --hidden 256 --epochs 20

Positions are sampled from all the files together, each file in proportion
to its size times its weight (`file.bin:0.5` halves a file's share; default 1). Each epoch is one pass worth of samples;
after every epoch the net is exported to <out>/net-<epoch>.nnue (plus a
checknet file), and the last one also as <out>/final.nnue. The last --val
positions of the LAST file are held out for validation and never trained on.
"""

import argparse
import multiprocessing as mp
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ironrook  # noqa: E402


class _Grouped(torch.autograd.Function):
    """y[rows of bucket b] = x[rows] @ wt[b], rows sorted by bucket. The
    weight gradient is built in one piece (autograd through 16 slices would
    allocate the whole table 16 times per step). No gradient for x (data)."""

    @staticmethod
    def forward(ctx, xs, wt, counts):
        ctx.save_for_backward(xs)
        ctx.counts = counts
        out, s = [], 0
        for b, c in enumerate(counts):
            if c:
                out.append(xs[s : s + c] @ wt[b])
                s += c
        return torch.cat(out)

    @staticmethod
    def backward(ctx, dy):
        (xs,) = ctx.saved_tensors
        gw, s = [], 0
        for c in ctx.counts:
            gw.append(xs[s : s + c].t() @ dy[s : s + c] if c else dy.new_zeros(xs.shape[1], dy.shape[1]))
            s += c
        return None, torch.stack(gw), None


class Net(torch.nn.Module):
    """With king buckets, a shared "factor" weight set (one 768-input layer
    every bucket adds) lets the buckets learn from each other's positions;
    it is folded into each bucket's weights on export."""

    def __init__(self, hidden, buckets, inputs=ironrook.PLAIN, layered=False):
        super().__init__()
        self.inputs = inputs
        self.hidden, self.buckets, self.layered = hidden, buckets, layered
        self.ft = torch.nn.Linear(inputs.size, hidden)
        self.fact = None
        if inputs.k > 1:
            self.fact = torch.nn.Linear(ironrook.INPUTS, hidden, bias=False)
            with torch.no_grad():
                self.ft.weight.zero_()
        if layered:
            # Version 4: pairwise products (H/2 per side) -> L1 -> L2 -> 1, a
            # set of the three small layers per output bucket.
            self.l1 = torch.nn.Linear(hidden, ironrook.L1 * buckets)
            self.l2 = torch.nn.Linear(ironrook.L1, ironrook.L2 * buckets)
            self.l3 = torch.nn.Linear(ironrook.L2, buckets)
        else:
            self.out = torch.nn.Linear(2 * hidden, buckets)

    def transform(self, x):
        if isinstance(x, tuple):
            # King buckets (see to_device): 768 inputs per position and the
            # rows grouped by bucket, so each group multiplies only its own
            # bucket's weights - the cost of a plain net instead of 16x.
            x, perm, inv, counts = x
            w = self.ft.weight.view(self.hidden, self.inputs.k, ironrook.INPUTS)
            if self.fact is not None:
                w = w + self.fact.weight.unsqueeze(1)  # the factoriser, folded in
            return _Grouped.apply(x[perm], w.permute(1, 2, 0), counts)[inv] + self.ft.bias
        y = self.ft(x)
        if self.fact is not None:
            y = y + self.fact(x.view(x.shape[0], self.inputs.k, ironrook.INPUTS).sum(dim=1))
        return y

    def forward(self, x_us, x_them, bucket):
        if self.layered:
            h = self.hidden // 2
            a = torch.clamp(self.transform(x_us), 0.0, 1.0)
            b = torch.clamp(self.transform(x_them), 0.0, 1.0)
            x = torch.cat([a[:, :h] * a[:, h:], b[:, :h] * b[:, h:]], dim=1)
            self.pair = x  # for the sparsity penalty and statistics
            idx = torch.arange(x.shape[0], device=x.device)
            y = torch.clamp(self.l1(x).view(-1, self.buckets, ironrook.L1)[idx, bucket], 0.0, 1.0) ** 2
            y = torch.clamp(self.l2(y).view(-1, self.buckets, ironrook.L2)[idx, bucket], 0.0, 1.0) ** 2
            return self.l3(y).gather(1, bucket.unsqueeze(1)).squeeze(1)
        a = torch.clamp(self.transform(x_us), 0.0, 1.0) ** 2
        b = torch.clamp(self.transform(x_them), 0.0, 1.0) ** 2
        return self.out(torch.cat([a, b], dim=1)).gather(1, bucket.unsqueeze(1)).squeeze(1)

    def clip(self):
        with torch.no_grad():
            # Only the integer layers have limits (the layered net's L2 and
            # output are f32 in the engine).
            ps = [self.ft.weight, self.ft.bias, self.l1.weight] if self.layered else self.parameters()
            for p in ps:
                p.clamp_(-ironrook.CLIP, ironrook.CLIP)
            if self.fact is not None:
                # The folded weights (bucket + factor) must stay within CLIP too.
                f = self.fact.weight.unsqueeze(1)  # [H][1][768]
                w = self.ft.weight.view(-1, self.inputs.k, ironrook.INPUTS)
                w.copy_(torch.minimum(torch.maximum(w, -ironrook.CLIP - f), ironrook.CLIP - f))

    def export(self, path):
        w = self.float_weights()
        return ironrook.export_layered(path, *w, self.inputs) if self.layered else ironrook.export(path, *w, self.inputs)

    def float_weights(self):
        ft_w = self.ft.weight.detach().cpu().numpy().T  # [INPUTS][H]
        if self.fact is not None:
            ft_w = ft_w + np.tile(self.fact.weight.detach().cpu().numpy().T, (self.inputs.k, 1))
        ft_b = self.ft.bias.detach().cpu().numpy()
        if self.layered:
            g = lambda t, *shape: t.detach().cpu().numpy().reshape(*shape)
            B, H = self.buckets, self.hidden
            return (ft_w, ft_b, g(self.l1.weight, B, ironrook.L1, H), g(self.l1.bias, B, ironrook.L1),
                    g(self.l2.weight, B, ironrook.L2, ironrook.L1), g(self.l2.bias, B, ironrook.L2),
                    g(self.l3.weight, B, ironrook.L2), g(self.l3.bias, B))
        out_w = self.out.weight.detach().cpu().numpy()  # [buckets][2H]
        out_b = self.out.bias.detach().cpu().numpy()
        return ft_w, ft_b, out_w, out_b


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def prepare(batch, wdl, n_buckets, inputs):
    rows, f_us, f_them = ironrook.features(batch, inputs)
    return rows, f_us, f_them, ironrook.targets(batch, wdl), ironrook.buckets(batch, n_buckets), len(batch), inputs.size


def to_device(prepared, device, dense=False):
    """Dense 0/1 inputs on the device. With king buckets (unless `dense`),
    each side is (768 inputs, rows sorted by king bucket, the inverse order,
    rows per bucket) for Net.transform: every feature of one perspective has
    the same king, so a position uses one bucket's 768 weights."""
    rows, f_us, f_them, target, bucket, n, size = prepared
    r = torch.from_numpy(rows).to(device).long()
    k = size // ironrook.INPUTS

    def side(f):
        if k == 1 or dense:
            x = torch.zeros(n, size, device=device)
            x[r, torch.from_numpy(f).to(device).long()] = 1.0
            return x
        kb = np.zeros(n, np.int64)
        kb[rows] = f // ironrook.INPUTS
        x = torch.zeros(n, ironrook.INPUTS, device=device)
        x[r, torch.from_numpy(f % ironrook.INPUTS).to(device).long()] = 1.0
        perm = np.argsort(kb, kind="stable")
        inv = np.empty(n, np.int64)
        inv[perm] = np.arange(n)
        counts = np.bincount(kb, minlength=k).tolist()
        return x, torch.from_numpy(perm).to(device), torch.from_numpy(inv).to(device), counts

    return side(f_us), side(f_them), torch.from_numpy(target).to(device), torch.from_numpy(bucket).to(device).long()


class Pool:
    """Several data files sampled as one: the last `val` records of the last file are excluded."""

    def __init__(self, specs, val, limit):
        paths, weights = [], []
        for spec in specs:
            path, _, w = spec.partition(":")
            paths.append(path)
            weights.append(float(w) if w else 1.0)
        self.files = [ironrook.load(p) for p in paths]
        sizes = [len(f) for f in self.files]
        if limit:
            sizes = [min(s, limit) for s in sizes]
        self.val = np.array(self.files[-1][sizes[-1] - val : sizes[-1]])
        sizes[-1] -= val
        self.sizes = sizes
        self.n = int(sum(sizes))
        share = np.array([s * w for s, w in zip(sizes, weights)], dtype=np.float64)
        self.p = share / share.sum()

    BLOCK = 32  # positions read together (1 KB)

    def sample(self, rng, k):
        """k positions in blocks of BLOCK consecutive records from random
        places: with data larger than RAM, single random records cost one
        disk read each (a 16 KB page for 32 bytes) and starved the GPU
        (~30k reads/s on an Apple M4); blocks need 32x fewer reads, and a batch
        of 16384 still mixes 512 places across all the files."""
        b = self.BLOCK
        counts = rng.multinomial(max(1, k // b), self.p)
        parts = []
        for f, c in enumerate(counts):
            if c == 0:
                continue
            starts = np.sort(rng.integers(0, max(1, self.sizes[f] - b), c))
            idx = (starts[:, None] + np.arange(b)).ravel()
            parts.append(np.asarray(self.files[f][np.minimum(idx, self.sizes[f] - 1)]))
        return np.concatenate(parts) if len(parts) > 1 else parts[0]


def worker(specs, val, limit, batch_size, wdl, n_buckets, inputs_name, seed, out_q, stop):
    """A loader in its own process (`--workers`): threads share one core
    through Python's lock, processes use as many as there are. Batches are
    sent in compact types to keep the transfer cheap."""
    pool = Pool(specs, val, limit)
    inputs = ironrook.INPUT_SETS[inputs_name]
    rng = np.random.default_rng(seed)
    while not stop.is_set():
        rows, f_us, f_them, target, bucket, n, size = prepare(pool.sample(rng, batch_size), wdl, n_buckets, inputs)
        item = (rows.astype(np.int32), f_us.astype(np.int16), f_them.astype(np.int16), target, bucket.astype(np.int8), n, size)
        while not stop.is_set():
            try:
                out_q.put(item, timeout=0.5)
                break
            except queue.Full:
                pass


def loader(pool, batch_size, wdl, n_buckets, inputs, seed, out_q, stop):
    rng = np.random.default_rng(seed)
    while not stop.is_set():
        item = prepare(pool.sample(rng, batch_size), wdl, n_buckets, inputs)
        while not stop.is_set():
            try:
                out_q.put(item, timeout=0.5)
                break
            except queue.Full:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="datagen .bin files, each optionally file.bin:weight")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=256, choices=[256, 512, 768, 1024])
    ap.add_argument("--buckets", type=int, default=8, help="output buckets by piece count (1 = none)")
    ap.add_argument("--layered", action="store_true", help="pairwise -> 16 -> 32 -> 1 hidden layers (net version 4)")
    ap.add_argument("--inputs", default="plain", choices=sorted(ironrook.INPUT_SETS),
                    help="input layout: plain, mirror (left-right by own king), kb4 (mirror + 4 king buckets)")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epoch-positions", type=int, default=0, help="positions per epoch (default: the training set size)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--final-lr", type=float, default=1e-5)
    ap.add_argument("--wdl", type=float, default=0.25, help="share of the target taken from the game result")
    ap.add_argument("--val", type=int, default=200_000)
    ap.add_argument("--val-file", default="",
                    help="validation positions from this file (e.g. unpackall's val.bin: whole games, never in "
                         "training) instead of the tail of the last data file")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N positions of each file")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--loaders", type=int, default=2, help="loader threads (ignored with --workers)")
    ap.add_argument("--workers", type=int, default=0, help="loader processes instead of threads (0 = threads)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it is there (same data and options)")
    ap.add_argument("--init", default="", help="start from this run's weights (a last.pt), with a fresh optimizer and schedule")
    ap.add_argument("--sparsity", type=float, default=0.0,
                    help="layered nets: add this times the mean pairwise activation to the loss, so most of them become 0 "
                         "and the engine skips them (as in bullet/Viridithas; ~0.005)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    # With --val-file nothing is held back from the data files.
    tail_val = 0 if args.val_file else args.val
    pool = Pool(args.data, tail_val, args.limit)
    n_train = pool.n
    assert n_train > args.batch, f"only {n_train} training positions"
    val = np.array(ironrook.load(args.val_file)[: args.val]) if args.val_file else pool.val
    steps_per_epoch = max(1, (args.epoch_positions or n_train) // args.batch)
    total_steps = steps_per_epoch * args.epochs
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    print(f"{n_train} training positions from {len(pool.files)} file(s) {pool.sizes} (shares {np.round(pool.p, 3).tolist()}), "
          f"{len(val)} validation, hidden {args.hidden}, inputs {args.inputs}, "
          f"{args.epochs} epochs x {steps_per_epoch} steps of {args.batch}, device {device}", flush=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    inputs = ironrook.INPUT_SETS[args.inputs]
    model = Net(args.hidden, args.buckets, inputs, args.layered).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    decay = (args.final_lr / args.lr) ** (1.0 / max(1, total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: decay**s)

    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"weights from {args.init}", flush=True)
    start_epoch = 1
    last = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device)
        if "opt" not in ck:
            sys.exit(f"{last} has no optimizer state; it cannot be resumed")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        print(f"resumed from {last}: epoch {ck['epoch']} done", flush=True)

    # Validation is prepared batch by batch: dense inputs for all of it at once
    # would need 200,000 x 12,288 x 2 floats (18 GiB) with 16 king buckets.
    VAL_BATCH = 16384
    val_batches = lambda: (to_device(prepare(val[i : i + VAL_BATCH], args.wdl, args.buckets, inputs), device)
                           for i in range(0, len(val), VAL_BATCH))

    # A pairwise product is non-zero in the engine when (255a)(255b) >> 9 >= 1.
    nz_min = 512.0 / (255 * 255)
    sparsity_note = [""]

    def val_loss():
        model.eval()
        tot, cnt, nzb, nzi, blocks = 0.0, 0, 0.0, 0.0, 0
        with torch.no_grad():
            for x_us, x_them, t, bk in val_batches():
                p = torch.sigmoid(model(x_us, x_them, bk))
                tot += float(((p - t) ** 2).sum())
                cnt += len(t)
                if args.layered:
                    on = model.pair >= nz_min
                    nzi += float(on.float().sum())
                    nzb += float(on.view(len(t), -1, 4).any(dim=2).float().sum())
                    blocks += on.shape[1] // 4 * len(t)
        model.train()
        if blocks:
            sparsity_note[0] = f"  non-zero: {100 * nzi / (4 * blocks):.0f}% of inputs, {100 * nzb / blocks:.0f}% of 4-blocks"
        return tot / cnt

    if args.workers > 0:
        ctx = mp.get_context("spawn")
        q = ctx.Queue(maxsize=4 * args.workers)
        stop = ctx.Event()
        threads = [
            ctx.Process(target=worker, args=(args.data, tail_val, args.limit, args.batch, args.wdl, args.buckets, args.inputs,
                                             args.seed * 1000 + i, q, stop), daemon=True)
            for i in range(args.workers)
        ]
    else:
        q = queue.Queue(maxsize=16)
        stop = threading.Event()
        threads = [
            threading.Thread(target=loader, args=(pool, args.batch, args.wdl, args.buckets, inputs, args.seed * 1000 + i, q, stop), daemon=True)
            for i in range(args.loaders)
        ]
    for t in threads:
        t.start()

    print(f"epoch 0  val {val_loss():.6f}{sparsity_note[0]}", flush=True)
    step = 0
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            running = torch.zeros((), device=device)  # summed on the device: no wait for the GPU each step
            for _ in range(steps_per_epoch):
                x_us, x_them, t, bk = to_device(q.get(), device)
                p = torch.sigmoid(model(x_us, x_them, bk))
                loss = ((p - t) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                if args.sparsity and args.layered:
                    (loss + args.sparsity * model.pair.mean()).backward()
                else:
                    loss.backward()
                opt.step()
                sched.step()
                model.clip()
                running += loss.detach()
                step += 1
            running = float(running)
            dt = time.time() - t0
            vl = val_loss()
            path = os.path.join(args.out, f"net-{epoch:03d}.nnue")
            qnet = model.export(path)
            ironrook.write_check(path + ".check", qnet, val[:2000], inputs)
            # Written to a temporary name first: a machine stopping mid-write
            # must not leave a broken checkpoint.
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "args": vars(args), "epoch": epoch}, last + ".tmp")
            os.replace(last + ".tmp", last)
            print(f"epoch {epoch}  train {running / steps_per_epoch:.6f}  val {vl:.6f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {steps_per_epoch * args.batch / dt:,.0f} pos/s  -> {path}{sparsity_note[0]}", flush=True)
    finally:
        stop.set()
        if args.workers > 0:
            for t in threads:
                t.join(timeout=5)
                if t.is_alive():
                    t.terminate()
    final = os.path.join(args.out, "final.nnue")
    model.export(final)
    print(f"done: {final}", flush=True)


if __name__ == "__main__":
    main()
