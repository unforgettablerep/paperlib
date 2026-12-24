"""What does the pairwise state exchange learn?  Hourly air pressure of ten stations from west to east (NOAA).

    python -m carrymamba.noaa --out dataset/noaa_pressure.npz
    python examples/lead_lag.py --data_dir dataset

The model of this data set is linear, so its forecast splits exactly into the contributions of the stations.  Printed: for
every station and horizon the share of its own history and the other station that contributes most.  Weather systems travel
eastwards: the further ahead the forecast, the further west the station that matters.  A second model without the exchange
shows how much every station gains from the others: the further east, the more stations are upstream, the larger the gain.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from carrymamba import CarryMamba
from carrymamba.configs import get_config
from carrymamba.data import Series
from carrymamba.noaa import STATIONS
from carrymamba.train import fit


def train(data, pred_len, **changes):
    model_args, fit_args = get_config("NOAA", pred_len, False)
    torch.manual_seed(0)
    model = CarryMamba(96, pred_len, data.n_vars, data.day_len, **{**model_args, **changes}).identify(data.x, data.n_train)
    return model, fit(model, data, verbose=False, **fit_args)


@torch.no_grad()
def errors(model, data):
    """MSE of every hour ahead and station over all test windows [H, N]"""
    total = 0
    for part in np.array_split(data.starts["test"], 20):
        x, y, t = data.batch(part)
        total = total + (model(x, t) - y).square().sum(0)
    return total / len(data.starts["test"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--pred_len", type=int, default=48)
    args = parser.parse_args()
    data = Series("NOAA", args.data_dir, 96, args.pred_len)
    model, result = train(data, args.pred_len)
    print(f"test MSE {result['mse']}, MAE {result['mae']}\n")

    x, _, t = data.batch(data.starts["test"][::29])
    response = torch.autograd.functional.jacobian(lambda w: model(w[None], t[:1])[0], x[0])          # [H, N, L, N]
    share = torch.einsum("hnlj,blj->bhnj", response, x).std(0)          # [H, N, N], with the levels: they are exchanged too
    names, hours = list(STATIONS), [h for h in (1, 3, 6, 12, 24, 36, 48, 72, 96) if h <= args.pred_len]
    print("own share / other station with the largest contribution, by forecast horizon")
    print(" " * 12 + "".join(f"{h:>4d} h{'':10s}" for h in hours))
    for n, name in enumerate(names):
        own = share[:, n, n] / share[:, n].sum(-1)
        other = share[:, n].index_fill(1, torch.tensor([n]), 0).argmax(-1)
        print(f"{name:12s}" + "".join(f"{100 * own[h - 1]:3.0f} % {names[other[h - 1]]:11s}" for h in hours))

    alone, result = train(data, args.pred_len, coupled=False)
    a, b = errors(model, data), errors(alone, data)
    print(f"\nwithout the exchange: test MSE {result['mse']}, MAE {result['mae']}\nreduction of the MSE by the exchange, from west to east")
    for n, name in enumerate(names):
        print(f"{name:12s}{100 * (1 - a[:, n].mean() / b[:, n].mean()):5.1f} %")
    gain = 1 - a.mean(1) / b.mean(1)
    print(f"mean of the stations: largest {int(gain.argmax()) + 1} hours ahead, {100 * gain.max():.0f} %")


if __name__ == "__main__":
    main()
