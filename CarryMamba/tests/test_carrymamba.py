"""Self checks (about ten seconds on a CPU):  python tests/test_carrymamba.py"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from carrymamba import mamba3
from carrymamba.model import CarryMamba, SeasonalState, SelectiveDelay, pairwise_delay


def test_kernel():
    """The C++ scan and the closed form are the same function with the same gradients, in every mode."""
    if mamba3.KERNEL is None:
        print("no C++ kernel (g++ missing or switched off): the closed form is used everywhere")
        return
    for mode in ("full", "norot", "static"):
        torch.manual_seed(0)
        mixer = mamba3.Mamba3Mixer(32, d_state=8, expand=2, mode=mode)
        u = torch.randn(6, 12, 32)
        results = []
        for kernel in (mamba3.KERNEL, None):
            keep, mamba3.KERNEL = mamba3.KERNEL, kernel
            v = u.clone().requires_grad_()
            y = mixer(v)
            mixer.zero_grad()
            (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
            results.append([y.detach(), v.grad] + [p.grad.clone() for p in mixer.parameters() if p.grad is not None])
            mamba3.KERNEL = keep
        worst = max((a - b).abs().max().item() / (b.abs().max().item() + 1e-6) for a, b in zip(*results))
        assert worst < 1e-4, (mode, worst)


def test_seasonal_state():
    """The state read at an origin equals a plain recursion over everything before that origin."""
    d = torch.randn(400, 3)
    state = SeasonalState(3, 24, ((1, 3), (7, 2)), 2)
    state.scan(d)
    for origin in (0, 5, 100, 301):
        t = origin + torch.arange(60)
        read = state.read(t[None], torch.tensor([[origin]]))
        for j, (period, tau) in enumerate(((24, 3), (168, 2))):
            for k in (0, 7, 30, 59):
                e = torch.zeros(3)
                for s in range(int(t[k]) % period, origin, period):
                    e = e + (d[s] - e) / tau
                assert torch.allclose(read[j, 0, k], e, atol=1e-5)


def series(n=2000, n_vars=4):
    t = torch.arange(n)
    torch.manual_seed(0)
    return torch.sin(2 * math.pi * t[:, None] / 24 + torch.arange(n_vars)) + 0.3 * torch.randn(n, n_vars)


def test_causality():
    """Nothing after the forecast origin changes the forecast, also with the state that is never reset."""
    x = series()
    for selector in ("mlp", "mamba"):
        torch.manual_seed(0)
        model = CarryMamba(96, 48, 4, 24, stateful=True, selector=selector, correction=True, n_states=3, rank=2,
                           max_lag=9, lag_memory=30, n_clock=2, n_groups=4 if selector == "mamba" else 0).identify(x, 1400)
        with torch.no_grad():
            for p in model.parameters():
                p += 0.02 * torch.randn_like(p)
        start = torch.tensor([1500, 1700])
        window = torch.stack([x[s: s + 96] for s in start])
        first = model(window, start)
        changed = x.clone()
        changed[1700 + 96:] = 5
        model.observe(changed, torch.arange(len(x)))
        assert torch.equal(first, model(window, start))
        changed[1690] = 5                                                # the past does change it
        model.observe(changed, torch.arange(len(x)))
        assert not torch.equal(first[1], model(window, start)[1])


def test_selective_reset():
    """A series that changes its pattern after the training part is forecast from the similar days of the window; a
    series that keeps its pattern is not disturbed.  No training involved."""
    torch.manual_seed(0)
    hour, weekend = torch.arange(24 * 7 * 30) % 24, torch.arange(24 * 7 * 30) // 24 % 7 >= 5
    old = torch.where(weekend, (hour > 12).float(), ((hour > 6) & (hour < 18)).float() * 2)
    new = torch.where(weekend, (hour < 5).float(), ((hour > 1) & (hour < 7)).float() * 6)
    x = torch.stack([old, torch.cat([old[:3360], new[3360:]]), old], 1) + 0.2 * torch.randn(len(hour), 3)
    error = []
    for selective_reset in (False, True):
        model = CarryMamba(96, 24, 3, 24, n_responses=0, correction=False, selective_reset=selective_reset)
        model.identify(x, 3360)
        starts = torch.arange(3360, len(x) - 120, 7)
        window = torch.stack([x[s: s + 120] for s in starts])
        with torch.no_grad():
            error.append((model(window[:, :96], starts) - window[:, 96:]).square().mean((0, 1)))
    assert error[1][1] < 0.6 * error[0][1], error                        # the series with the new pattern
    assert error[1][0] < 1.1 * error[0][0], error                        # the series with the old pattern


def test_delay():
    """Known propagation delays are found."""
    torch.manual_seed(0)
    source = torch.randn(5000).cumsum(0)
    source = source - torch.nn.functional.avg_pool1d(source[None], 101, 1, 50)[0]
    x = torch.stack([source[20 - k: 4900 - k] for k in (0, 3, 9)], 1) + 0.1 * torch.randn(4880, 3)
    assert pairwise_delay(x, 24)[1:, 0].tolist() == [3, 9]


def test_correlation_state():
    """The state of the delays read at an origin equals a plain recursion over everything before that origin."""
    d = torch.randn(400, 3)
    module = SelectiveDelay(3, 7, memory=20, stateful=True)
    module.history = d
    for origin in (30, 300):
        c, power = torch.zeros(3, 3, 8), torch.zeros(3)
        for t in range(origin):
            delayed = torch.stack([d[t - k] if t >= k else torch.zeros(3) for k in range(8)], -1)
            c, power = math.exp(-1 / 20) * c + d[t][:, None, None] * delayed, math.exp(-1 / 20) * power + d[t] ** 2
        rho = c / (power[:, None] * power).sqrt()[..., None]
        assert torch.allclose(module.correlation(module.seen(torch.tensor([origin])))[0], rho, atol=0.01)


def test_selective_delay():
    """A delay that differs from window to window is read off the window: the last steps of the leader become the next
    steps of its follower."""
    torch.manual_seed(0)
    noise = torch.randn(64, 200)
    leader = torch.nn.functional.avg_pool1d(noise, 7, 1, 3) * 2.6
    delays = torch.randint(5, 21, (64,))
    follower = -torch.stack([v.roll(int(d)) for v, d in zip(leader, delays)])
    x = torch.stack([leader, follower], 2)[:, 40:]                       # [windows, 160, 2], the follower lags
    module = SelectiveDelay(2, 24)
    module.identify(x[:32, :96].reshape(-1, 2), 96, 32)
    assert module.match[1, 0] < 0                                        # the follower has the opposite sign
    with torch.no_grad():
        module.gain[1, 0], module.match[1, 0] = -1, -40
    forecast = module(x[32:, :96], torch.zeros(32, 48, 2), None)[:, 96:, 1]
    known = torch.arange(1, 49) <= delays[32:, None]
    assert (forecast - x[32:, 96:144, 1])[known].square().mean() < 0.1 * x[32:, 96:144, 1][known].square().mean()


def test_level():
    """With exchange_level the level of a leader reaches its followers, and levels that die out are known to do so before
    any training."""
    torch.manual_seed(0)
    x = torch.randn(4000, 3)
    for t in range(1, 4000):
        x[t] += torch.tensor([0.0, 0.9, 0.99]) * x[t - 1]
    x = x / x.std(0)
    window, start = x[None, 1000:1096], torch.tensor([1000])
    shifted = window + torch.tensor([0.0, 1.0, 0.0])
    host = dict(calendar=False, n_responses=0, correction=False, n_states=5)
    for exchange_level in (False, True):
        model = CarryMamba(96, 48, 3, 24, exchange_level=exchange_level, **host).identify(x, 3000)
        with torch.no_grad():
            model.exchange.output += 0.1
        assert torch.allclose(model(window, start)[..., 0], model(shifted, start)[..., 0], atol=1e-5) != exchange_level
    assert model.decay[0] > model.decay[1] > model.decay[2] > 0


def test_backends():
    """The whole model gives the same forecast with and without the C++ kernel."""
    if mamba3.KERNEL is None:
        return
    x = series()
    torch.manual_seed(0)
    model = CarryMamba(96, 96, 4, 24, selector="mamba", correction=True, d_model=32).identify(x, 1400)
    with torch.no_grad():
        for p in model.parameters():
            p += 0.02 * torch.randn_like(p)
    window, start = x[None, 1500:1596], torch.tensor([1500])
    first = model(window, start)
    keep, mamba3.KERNEL = mamba3.KERNEL, None
    second = model(window, start)
    mamba3.KERNEL = keep
    assert torch.allclose(first, second, atol=1e-4)


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("ok", name)
