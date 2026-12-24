"""Can a state remember "the leader moved T steps ago"?      python examples/delay_memory.py

A lead-lag relation needs the impulse response of a delay, h(t) = delta(t - T) (smoothed over 1.5 steps).  A diagonal
state-space model can only produce sums of its modes: decays exp(-a t) in Mamba-1 / Mamba-2, decays with rotation
exp(-a t) cos(w t - p) in Mamba-3.  Printed: the share of the delay kernel (R^2) that K state numbers can represent; decays,
rotations and output weights are optimized for every delay.
"""
import math

import torch

LENGTH, DELAYS = 96, (0, 3, 8, 16, 32, 48)


def captured(delay, n_modes, rotating, steps=700):
    t = torch.arange(LENGTH).double()
    target = torch.exp(-0.5 * ((t - delay) / 1.5) ** 2)
    target = target / target.norm()
    log_decay = torch.nn.Parameter(torch.linspace(math.log(0.02), 0, n_modes).double())
    speed = torch.nn.Parameter((torch.arange(n_modes).double() + 0.5) / n_modes * 1.8)
    optimizer, best = torch.optim.Adam([log_decay, speed], 0.03), 0.0
    for _ in range(steps):
        basis = torch.exp(-log_decay.exp()[:, None] * t)
        if rotating:
            basis = torch.cat([basis * torch.cos(speed[:, None] * t), basis * torch.sin(speed[:, None] * t)])
        gram = basis @ basis.T + 1e-9 * torch.eye(len(basis)).double()
        loss = (target - torch.linalg.solve(gram, basis @ target) @ basis).square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        best = max(best, 1 - loss.item())
    return best


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("share of the delay kernel captured\n" + " " * 34 + "delay " + "".join(f"{d:7d}" for d in DELAYS))
    for rotating in (False, True):
        for size in (8, 16, 32):                                         # a complex mode counts as two state numbers
            row = [captured(d, size // 2 if rotating else size, rotating) for d in DELAYS]
            print(f"{'decay + rotation (Mamba-3)' if rotating else 'decay only (Mamba-1 / 2)':27s} K = {size:2d}      "
                  + "".join(f"{r:7.2f}" for r in row))
