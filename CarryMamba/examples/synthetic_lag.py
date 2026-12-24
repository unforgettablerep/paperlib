"""How much of a lead-lag relation can the state exchange use?      python examples/synthetic_lag.py --seeds 0 1 2 3 4

Two leaders (autoregressive noise) and six followers that repeat one of them 4 to 40 steps later, with a random sign
and additive noise.  "fixed": the delays are constants, "drift": they make a random walk.  Everything is Gaussian, so
the best possible forecast is known: the conditional mean under the true process and the true delays.  Printed: the test
MSE over the next 48 steps of the followers.  About two and a half minutes per seed on one core.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from carrymamba import CarryMamba

L, H, ROOT, NOISE = 96, 48, 0.8, 0.3
HOST = dict(calendar=False, reversion=False, n_responses=0, correction=False)
VARIANTS = {"no exchange": dict(coupled=False),
            "shared exchange": dict(),
            "pairwise transfer functions": dict(n_states=5, pair_lr=1.0),
            "learned delays, not selected": dict(coupled=False, max_lag=48),
            "selected delays": dict(coupled=False, max_lag=48),
            "pairwise + selected delays": dict(n_states=5, pair_lr=1.0, max_lag=48),
            "selected delays, carried": dict(coupled=False, max_lag=48, stateful=True),
            "pairwise + selected delays, carried": dict(n_states=5, pair_lr=1.0, max_lag=48, stateful=True)}


def noise(rng, n):
    """autoregressive process of order 2 with a double root, unit variance"""
    e, z = rng.standard_normal(n + 300), np.zeros(n + 300)
    for t in range(2, n + 300):
        z[t] = 2 * ROOT * z[t - 1] - ROOT ** 2 * z[t - 2] + e[t]
    z = z[300:]
    return (z - z.mean()) / z.std()


def make(regime, seed, n=9000, leaders=2, followers=6, low=4, high=40, warm_up=200):
    """-> x [T, N] standardized with the training part, delay [T, N], leader of every column (-1: is a leader)"""
    rng, size = np.random.default_rng(1000 + seed), leaders + followers
    z = np.stack([noise(rng, n + warm_up) for _ in range(leaders)], 1)
    x, delay, leader = np.zeros((n, size)), np.zeros((n, size), int), -np.ones(size, int)
    x[:, :leaders] = z[warm_up:]
    for k in range(followers):
        now, column = int(rng.integers(low, high + 1)), leaders + k
        for t in range(n):
            if regime == "drift" and t % 30 == 0:
                now = int(np.clip(now + rng.integers(-1, 2), low, high))
            delay[t, column] = now
        leader[column] = k % leaders
        sign = 1 if rng.random() < 0.7 else -1
        x[:, column] = sign * z[warm_up + np.arange(n) - delay[:, column], k % leaders] + NOISE * noise(rng, n)
    n_train = int(0.7 * n)
    x = (x - x[:n_train].mean(0)) / x[:n_train].std(0)
    order = rng.permutation(size)                                        # hide which columns are leaders
    leader = np.array([np.argsort(order)[j] if j >= 0 else -1 for j in leader])[order]
    return x[:, order].astype("float32"), delay[:, order], leader


def optimum(x, delay, leader):
    """MSE of the conditional mean of the horizon given the window, the true process and the true delays (drift: the
    delays inside the window, and the last one of them for the horizon)"""
    n, train, start = len(x), int(0.7 * len(x)), int(0.8 * len(x)) - L
    steps, total, count = np.arange(L + H), 0.0, 0

    def correlation(k):
        k = np.abs(k)
        return (1 + k * (1 - ROOT ** 2) / (1 + ROOT ** 2)) * ROOT ** k

    for j in np.where(leader < 0)[0]:
        columns, gain, rest = [j, *np.where(leader == j)[0]], [1.0], [0.0]
        for c in columns[1:]:                                            # gain and noise level after standardization
            t = np.arange(60, train)
            u = x[t - delay[t, c], j]
            gain.append(u @ x[t, c] / (u @ u))
            rest.append(np.mean((x[t, c] - gain[-1] * u) ** 2))
        for i in range(start, n - L - H, 3):
            d = delay[i: i + L + H, columns].T.copy()
            d[:, L:] = d[:, L - 1: L]
            t, series = (steps - d).ravel(), np.repeat(np.arange(len(columns)), L + H)
            clock = np.tile(steps, len(columns))
            cov = np.outer(np.take(gain, series), np.take(gain, series)) * correlation(t[:, None] - t)
            cov += (series[:, None] == series) * np.take(rest, series) * correlation(clock[:, None] - clock)
            past, future = clock < L, (clock >= L) & (series > 0)
            weight = np.linalg.solve(cov[np.ix_(past, past)] + 1e-6 * np.eye(past.sum()), cov[np.ix_(past, future)]).T
            error = weight @ x[i: i + L, columns].T.ravel() - x[i + L: i + L + H, columns[1:]].T.ravel()
            total, count = total + np.sum(error ** 2), count + len(error)
    return total / count


def run(x, leader, name, seed, updates=900, batch_size=32, lr=2e-3):
    """Adam, one-cycle schedule, squared error; the best of six validations is tested.
    -> model, validation error, test error"""
    torch.manual_seed(seed)
    rng, x = np.random.default_rng(seed), torch.from_numpy(x)
    a, b, followers = int(0.7 * len(x)), int(0.8 * len(x)), np.where(leader >= 0)[0]
    model = CarryMamba(L, H, x.shape[1], 24, **{**HOST, **VARIANTS[name]}).identify(x, a)
    if name == "learned delays, not selected":                           # only the learned prior of the delays is left
        model.delayed.match = torch.nn.Parameter(torch.zeros_like(model.delayed.match), requires_grad=False)
    groups = {}
    for p in model.parameters():
        if p.requires_grad:
            groups.setdefault(getattr(p, "lr_scale", 1.0), []).append(p)
    optimizer = torch.optim.Adam([{"params": p} for p in groups.values()])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [lr * s for s in groups], total_steps=updates)

    def forecast(starts):
        w = torch.stack([x[i: i + L + H] for i in starts])
        return model(w[:, :L], torch.as_tensor(starts)) - w[:, L:]

    @torch.no_grad()
    def error(first, last, stride):
        starts = np.arange(first, last - L - H, stride)
        parts = [forecast(starts[k: k + 64])[:, :, followers].square().mean((1, 2)) for k in range(0, len(starts), 64)]
        return torch.cat(parts).mean().item()

    best, state = np.inf, None
    for k in range(updates):
        loss = forecast(rng.integers(0, a - L - H, batch_size)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (k + 1) % 150 == 0 and (now := error(a - L, b, 6)) < best:
            best, state = now, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, best, error(b - L, len(x), 3)


@torch.no_grad()
def track(model, x, delay, leader):
    """Does the model find the current delay?  For every follower: the true delay at the forecast origins of the test
    part, the delay with the largest weight there, and the delay that the learned prior alone would choose."""
    starts, module = np.arange(int(0.8 * len(x)) - L, len(x) - L - H, 10), model.delayed
    r = torch.stack([torch.from_numpy(x[i: i + L]) for i in starts])
    r = (r - r.mean(1, keepdim=True)).clamp(-5, 5)
    rho = module.correlation(module.seen(torch.from_numpy(starts + L)) if module.stateful else r)
    w = (module.prior + module.match[..., None] * rho).softmax(-1)
    return dict(origin=(starts + L).tolist(), followers=[dict(
        follower=int(n), true=delay[starts + L - 1, n].tolist(), selected=w[:, n, leader[n]].argmax(-1).tolist(),
        fixed=int(module.prior[n, leader[n]].argmax())) for n in np.where(leader >= 0)[0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", help="append the results to this .jsonl file")
    parser.add_argument("--track", help="write the true and the selected delays of the drifting series to this file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tracks = {}
    for regime in ("fixed", "drift"):
        results = {}
        for seed in args.seeds:
            x, delay, leader = make(regime, seed)
            for name in VARIANTS:
                model, _, error = run(x, leader, name, seed)
                results.setdefault(name, []).append(error)
                if regime == "drift" and name.startswith("selected delays"):
                    tracks.setdefault(name, {})[seed] = track(model, x, delay, leader)
            results.setdefault("best possible", []).append(optimum(x, delay, leader))
        for name, values in results.items():
            print(f"{regime:6s} {name:28s} MSE {np.mean(values):.3f}", flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    for seed, value in zip(args.seeds, values):
                        f.write(json.dumps(dict(variant=name, data=regime, seed=seed, mse=round(value, 4))) + "\n")
    if args.track:
        with open(args.track, "w") as f:
            json.dump(tracks, f)


if __name__ == "__main__":
    main()
