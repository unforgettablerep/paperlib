"""Train and test CarryMamba on one benchmark.

    python -m carrymamba.train --data ETTm1 --pred_len 96 --data_dir /path/to/datasets
    python -m carrymamba.train --data ECL --pred_len 96 --stateful            # the state is carried through the series
    python -m carrymamba.train --data ETTm1 --pred_len 96 --set selector=\\'mamba\\' n_layers=2 --fit epochs=10

The configuration of every data set is in configs.py.  Runs on CPU or GPU (--device cuda).
"""
import argparse
import ast
import copy
import json
import math
import time

import numpy as np
import torch

from .configs import get_config
from .data import Series
from .model import CarryMamba


@torch.no_grad()
def evaluate(model, data, part, device, stride=1, batch_size=64):
    model.eval()
    square = absolute = count = 0
    for starts in np.array_split(data.starts[part][::stride], max(1, len(data.starts[part][::stride]) // batch_size)):
        x, y, t = data.batch(starts, device)
        e = model(x, t) - y
        square, absolute, count = square + e.square().sum().item(), absolute + e.abs().sum().item(), count + e.numel()
    model.train()
    return square / count, absolute / count


def fit(model, data, lr=1e-3, epochs=8, steps=400, batch_size=32, patience=4, val_stride=1, test_stride=1, seed=0,
        device="cpu", bf16=False, verbose=True):
    """Adam, cosine learning rate per epoch, L1 loss with weights 1 / sqrt(step) (as OLinear), early stopping on the
    validation MAE.  `steps`: updates per epoch (random windows)."""
    torch.manual_seed(seed + 7)
    rng, start = np.random.default_rng(seed), time.time()
    model.to(device)
    weight = torch.arange(1, data.pred_len + 1, device=device).float().rsqrt()[None, :, None]
    groups = {}
    for p in model.parameters():
        groups.setdefault(getattr(p, "lr_scale", 1.0), []).append(p)
    optimizer = torch.optim.Adam([{"params": p, "scale": s} for s, p in sorted(groups.items())], lr=lr)
    best, best_epoch, state = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr * group["scale"] * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / epochs))
        order = rng.permutation(data.starts["train"])[: steps * batch_size]
        for k in range(0, len(order), batch_size):
            x, y, t = data.batch(order[k: k + batch_size], device)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
                forecast = model(x, t)
            loss = ((forecast.float() - y).abs() * weight).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        mse, mae = evaluate(model, data, "val", device, val_stride)
        if verbose:
            print(f"epoch {epoch}: val mse {mse:.4f} mae {mae:.4f}  [{time.time() - start:.0f} s]", flush=True)
        if mae < best:
            best, best_epoch, state = mae, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    mse, mae = evaluate(model, data, "test", device, test_stride)
    return dict(mse=round(mse, 4), mae=round(mae, 4), val_mae=round(best, 4), epoch=best_epoch,
                params=sum(p.numel() for p in model.parameters()), seconds=round(time.time() - start))


def pairs(items):
    return {k: ast.literal_eval(v) for k, v in (item.split("=", 1) for item in items)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--data_dir", default="./dataset")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--stateful", action="store_true", help="carry the state through the series, never reset it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="key=value", help="override model settings")
    parser.add_argument("--fit", nargs="*", default=[], metavar="key=value", help="override training settings")
    parser.add_argument("--out", help="append the result to this .jsonl file")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    data = Series(args.data, args.data_dir, args.seq_len, args.pred_len)
    model_args, fit_args = get_config(args.data, args.pred_len, args.stateful)
    model_args.update(pairs(args.set))
    fit_args.update(pairs(args.fit))
    torch.manual_seed(args.seed)
    model = CarryMamba(args.seq_len, args.pred_len, data.n_vars, data.day_len, **model_args)
    model.identify(data.x, data.n_train, data.clock)
    if model.season is not None:
        model.season.track = [track.to(args.device) for track in model.season.track]
    result = fit(model, data, seed=args.seed, device=args.device, **fit_args)
    result = dict(data=args.data, pred_len=args.pred_len, stateful=args.stateful, seed=args.seed, **result)
    print(json.dumps(result), flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
