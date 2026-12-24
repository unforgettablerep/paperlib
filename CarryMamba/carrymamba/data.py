"""The usual long-term forecasting benchmarks as standardized float32 arrays [T, N] with their usual splits.

The only time information is the clock: the number of time steps since the first row.  Time of day and day of week follow
from it, so files without a date column work as well.  With a date column the clock follows the time stamps (weather.csv
repeats one row and then misses nine, so its row numbers are not a clock).
"""
import csv
import datetime
import gzip
import os

import numpy as np
import torch

# name: (accepted file names, steps per day)
FILES = {
    "ETTh1": (("ETTh1.csv",), 24),
    "ETTh2": (("ETTh2.csv",), 24),
    "ETTm1": (("ETTm1.csv",), 96),
    "ETTm2": (("ETTm2.csv",), 96),
    "Weather": (("weather.csv",), 144),
    "Exchange": (("exchange_rate.csv", "exchange_rate.txt", "exchange_rate.txt.gz"), 1),
    "ECL": (("electricity.csv", "electricity.txt", "electricity.txt.gz"), 24),
    "Traffic": (("traffic.csv", "traffic.txt", "traffic.txt.gz"), 24),
    "Solar": (("solar_AL.txt", "solar_AL.txt.gz", "solar_AL.csv"), 144),
    "PEMS03": (("PEMS03.npz", "pems03.npz"), 288),
    "PEMS04": (("PEMS04.npz", "pems04.npz"), 288),
    "PEMS07": (("PEMS07.npz", "pems07.npz"), 288),
    "PEMS08": (("PEMS08.npz", "pems08.npz"), 288),
    "NOAA": (("noaa_pressure.npz",), 24),                                # python -m carrymamba.noaa
}


def parse_date(text):
    for form in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.datetime.strptime(text, form)
        except ValueError:
            pass
    raise ValueError(f"unknown date format: {text}")


def read(path, day_len):
    """x [T, N] float64 and clock [T] from .npz (PEMS, NOAA), .csv with a header and a date column, or plain .txt"""
    if path.endswith(".npz"):
        x = np.load(path)["data"]
        return (x[:, :, 0] if x.ndim == 3 else x).astype("float64"), np.arange(len(x))
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="latin1") as f:
        rows = list(csv.reader(f))
    if ".txt" in path:
        x = np.array([[float(v) for v in row] for row in rows if row])
        return x, np.arange(len(x))
    dates = [parse_date(row[0]) for row in rows[1:]]
    clock = np.array([round((d - dates[0]).total_seconds() * day_len / 86400) for d in dates])
    if day_len == 1:                                                     # trading days: count rows, not calendar days
        clock = np.arange(len(dates))
    return np.array([[float(v or 0) for v in row[1:]] for row in rows[1:]]), clock


def splits(name, n):
    """end of train / validation / test, and whether the first validation (test) window may look back into the split
    before it"""
    if name.startswith("ETT"):
        month = 30 * FILES[name][1]
        return 12 * month, 16 * month, 20 * month, True
    if name.startswith("PEMS"):
        return int(0.6 * n), int(0.8 * n), n, False
    return int(0.7 * n), n - int(0.2 * n), n, True


class Series:
    def __init__(self, name, root, seq_len, pred_len):
        for folder, _, files in sorted(os.walk(root)):
            path = next((os.path.join(folder, f) for f in FILES[name][0] if f in files), None)
            if path:
                break
        else:
            raise FileNotFoundError(f"none of {FILES[name][0]} below {root}")
        x, clock = read(path, FILES[name][1])
        train, val, test, overlap = splits(name, len(x))
        x = x[:test]
        std = x[:train].std(0)
        x = (x - x[:train].mean(0)) / np.where(std == 0, 1, std)
        self.name, self.day_len, self.seq_len, self.pred_len = name, FILES[name][1], seq_len, pred_len
        self.x, self.n_train, self.n_vars = torch.from_numpy(x.astype("float32")), train, x.shape[1]
        back = seq_len if overlap else 0
        size = seq_len + pred_len
        self.starts = {part: np.arange(a, b - size + 1)
                       for part, a, b in (("train", 0, train), ("val", train - back, val), ("test", val - back, test))}
        self.windows = self.x.unfold(0, size, 1)                         # a view: no copies of the series are made
        self.clock = torch.from_numpy(clock[:test])

    def batch(self, starts, device="cpu"):
        """-> window [B, L, N], horizon [B, H, N], clock of the first step [B]"""
        starts = torch.as_tensor(starts)
        w = self.windows[starts].transpose(1, 2).to(device)
        return w[:, : self.seq_len], w[:, self.seq_len:], self.clock[starts].to(device)
