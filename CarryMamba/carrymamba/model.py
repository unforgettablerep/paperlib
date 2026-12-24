"""CarryMamba: a lead-lag aware selective state-space forecaster.

Starting point: what can a Mamba state do that attention or a linear layer over the window cannot?

* It does not have to be reset.     CalendarState / SeasonalState: undamped rotating modes that are already running when
                                    the window starts; an observer gain (closed form) corrects them with the window.
* It keeps running after the last   Response: the innovation (window - carried state) continues as the response of a
  observation.                      state-space system, for every step of the horizon at once (FreeModes).
* It exchanges information at the   StateExchange: leaders write their state into the running states of their followers;
  forecast origin.                  every pair has its own transfer function = its own delay, sign and width.
                                    SelectiveDelay: the data select the delay, for relations that drift; the
                                    correlation that selects it is a state as well.
* It is selective.                  Selector: the data choose, per variate and per part of the horizon, between several
                                    responses.  The choice is made by a small Mamba-3 that scans (past | future) patches
                                    and couples the variates (each pair with its own delay), or by cheaper selectors
                                    ("mlp": looks at the window at once, "clock": looks at the time of day only).

All shapes: B batch, N variates, L = seq_len, H = pred_len.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba3 import Mamba3Mixer


def scaled_lr(parameter, factor):
    """Mark a parameter so that the trainer multiplies its learning rate by `factor`."""
    parameter.lr_scale = factor
    return parameter


# ------------------------------------------------------------------------------------------------------- carried states
class CalendarState(nn.Module):
    """x_n(t) = Re sum_k c_kn exp(i w_k t) with w_k = 2 pi k / week: undamped complex modes locked to the calendar."""

    def __init__(self, n_vars, week_len, n_harmonics=84):
        super().__init__()
        k = torch.arange(1, n_harmonics + 1)
        self.week_len = week_len
        self.register_buffer("speed", 2 * math.pi * k[k / week_len <= 0.5] / week_len)
        self.coef = nn.Parameter(torch.zeros(2 * len(self.speed), n_vars))

    def basis(self, t):
        angle = (t % self.week_len).float()[..., None] * self.speed
        return torch.cat([angle.cos(), angle.sin()], -1)

    def forward(self, t):
        return self.basis(t) @ self.coef

    @torch.no_grad()
    def identify(self, x, t, typical=False, ridge=1e-3):
        """Ridge regression of the training series x [T, N] on the modes.  typical: fit the median week instead of all
        weeks, so that rare events (jams) do not blur the calendar."""
        if typical:
            n = len(x) // self.week_len * self.week_len
            order = (t[:n] % self.week_len).argsort(stable=True)
            x = x[order].view(self.week_len, -1, x.shape[1]).median(1).values
            t, ridge = torch.arange(self.week_len), 1e-6
        b = torch.cat([self.basis(t), torch.ones(len(x), 1)], 1)
        gram = b.T @ b + ridge * len(x) * torch.eye(b.shape[1])
        self.coef.copy_(torch.linalg.solve(gram, b.T @ x)[:-1])


class SeasonalState(nn.Module):
    """The calendar state as a filter that is never reset: it keeps following the series with observer gain 1 / tau.

        e(t) = e(t - P) + (d(t) - e(t - P)) / tau        d = x - calendar,  P = `days` days,  one e per (days, tau)

    `reference` keeps the calendar as it was identified: training refines the calendar, but the filter always has to see
    the same input.

    One pass over the history, constant cost per new observation.  A window reads the state as it was just before the
    window (for its past part) and at the forecast origin (for the horizon), so nothing from the future is used.
    """

    def __init__(self, n_vars, day_len, seasons, n_coef):
        super().__init__()
        self.register_buffer("reference", torch.zeros(n_coef, n_vars))
        self.periods = [days * day_len for days, _ in seasons]
        self.taus = [tau for _, tau in seasons]
        self.gain = nn.Parameter(torch.zeros(len(seasons), n_vars))
        self.track = None

    @torch.no_grad()
    def scan(self, d):
        """d [T, N]: the whole history, one row per time step, nan = missing (steps after a forecast origin never
        influence the state read at that origin)."""
        self.track = []
        for period, tau in zip(self.periods, self.taus):
            state = [d.new_zeros(period, d.shape[1])]
            for block in d.split(period):
                new = state[-1].clone()
                new[: len(block)] += torch.nan_to_num((block - new[: len(block)]) / tau)
                state.append(new)
            self.track.append(torch.cat(state))                          # entry t + period: the state after step t

    def read(self, t, origin):
        """State for the steps t [B, S] as known just before `origin` [B, 1] -> [seasons, B, S, N]"""
        return torch.stack([
            track[t - period * torch.div(t - origin, period, rounding_mode="floor")]
            for track, period in zip(self.track, self.periods)])

    def forward(self, t, seq_len):
        past, future = t[:, :seq_len], t[:, seq_len:]
        state = torch.cat([self.read(past, past[:, :1]), self.read(future, future[:, :1])], 2)
        return (self.gain[:, None, None] * state).sum(0)

    @torch.no_grad()
    def identify(self, d, origins, pred_len, ridge=0.02):
        """Weights of the states by ridge regression of the horizon on the states at the forecast origins."""
        d = torch.nan_to_num(d)
        t = origins[:, None] + torch.linspace(0, pred_len - 1, 12).long()
        s, y = self.read(t, origins[:, None]).flatten(1, 2), d[t].flatten(0, 1)
        gram = torch.einsum("jtn,ktn->njk", s, s) / s.shape[1]
        load = torch.einsum("jtn,tn->nj", s, y) / s.shape[1]
        eye = torch.eye(len(s)) * (1 + gram.diagonal(dim1=1, dim2=2).mean(1))[:, None, None]
        self.gain.copy_(torch.linalg.solve(gram + ridge * eye, load[..., None])[..., 0].T)


class SelectiveReset(nn.Module):
    """The seasonal state as it would be if it started from the window alone, weighted by how wrong the carried state is.

    The days of the window that are of the same kind as the predicted day are averaged; two days are of the same kind if
    the carried state of all variates looks alike (working day, weekend).  The gain is a Kalman gain whose prior variance
    is read off the innovation: near 0 if the innovation is noise, near 1 if the series has left its old pattern.
    Without a similar day in the window the carried state is kept.
    """

    def __init__(self, n_vars, seq_len, pred_len, day_len):
        super().__init__()
        self.day, self.days = day_len, seq_len // day_len
        self.skip, self.ahead = seq_len % day_len, math.ceil(pred_len / day_len)
        self.gain = nn.Parameter(torch.ones(n_vars))
        self.log_width = nn.Parameter(torch.tensor(0.1).log())

    def by_day(self, v):                                                 # [B, days * day, N] -> [B, days, day, N]
        v = v.unflatten(1, (-1, self.day))
        return v - v.mean(2, keepdim=True)

    def forward(self, r, m):
        """innovation r [B, L, N], carried state m [B, L + H, N] -> correction of the state [B, L + H, N]"""
        size, days = m.shape[1], self.days
        with torch.autocast(r.device.type, enabled=False):
            with torch.no_grad():                                        # squared distance of every day to the window days
                c = m[:, self.skip:].float()
                missing = (days + self.ahead) * self.day - c.shape[1]
                c = self.by_day(F.pad(c, (0, 0, 0, missing), mode="replicate") if missing else c).flatten(2)
                power = c.square().sum(2)
                distance = power[:, :, None] + power[:, None, :days] - 2 * c @ c[:, :days].transpose(1, 2)
                distance = distance.clamp(min=0) / power.mean(1)[:, None, None]
            alike = torch.exp(-distance / self.log_width.exp())          # [B, days + ahead, days]
            count = alike.sum(2)[..., None]
            q = self.by_day(r[:, self.skip:].float())
            profile = (alike @ q.flatten(2)).view(len(q), -1, *q.shape[2:]) / (count[..., None] + 1e-6)

            others = alike[:, :days] * (1 - torch.eye(days, device=r.device))
            noise = sum(others[:, k, :, None] * (q - q[:, k: k + 1]).square().mean(2) for k in range(days)).sum(1) / 2
            noise = noise / (others.sum((1, 2))[:, None] + 1e-6)         # variance between similar days [B, N]
            prior = (q.square().mean((1, 2)) - noise).clamp(min=0)
            gain = count * prior[:, None] / (count * prior[:, None] + noise[:, None] + 1e-6)
            new = (self.gain * gain)[:, :, None] * profile
        return F.pad(new.flatten(1, 2)[:, : size - self.skip], (0, 0, self.skip, 0))


class FreeModes(nn.Module):
    """What a state does after the last observation: damped rotating modes exp(-h / tau_k) cos(w_k h - phase_k) for the
    steps h = 1 .. H -> [H, K].  Start values: decays without rotation, and the harmonics of the day with a short and a
    long life; tau and w are learned."""

    def __init__(self, pred_len, day_len, n_decay=6, n_day=4):
        super().__init__()
        harmonics = torch.arange(1, n_day + 1).repeat_interleave(4)
        speed = torch.cat([torch.zeros(n_decay), 2 * math.pi * harmonics / day_len])
        phase = torch.cat([torch.zeros(n_decay), torch.tensor([0.0, 0.5, 0.0, 0.5]).repeat(n_day) * math.pi])
        tau = torch.cat([torch.logspace(math.log10(2.0), math.log10(4.0 * pred_len), n_decay),
                         torch.tensor([0.5, 0.5, 8.0, 8.0]).repeat(n_day) * day_len])
        keep = speed <= math.pi
        self.log_tau, self.speed = nn.Parameter(tau[keep].log()), nn.Parameter(speed[keep])
        self.register_buffer("phase", phase[keep])
        self.register_buffer("steps", torch.arange(1, pred_len + 1).float()[:, None])

    def forward(self):
        return torch.exp(-self.steps * torch.exp(-self.log_tau)) * torch.cos(self.steps * self.speed - self.phase)


# ------------------------------------------------------------------------------------------------------------- lead-lag
class StateExchange(nn.Module):
    """Lead-lag through the state at the forecast origin.

    shared part    y_n(h) += s_n sum_j A_nj (g(h) . r_j)     A row-normalized, one response g: robust for many variates
    pairwise part  y_n(h) += sum_qk G_q(h) sum_j C_qknj s_jk   s_jk = level and tendencies (several scales) of leader j
                   at the origin, G_q = freely running damped rotating modes, C = full output matrix: every pair gets
                   its own transfer function, i.e. its own delay, sign and width.
    """

    SCALES = (1, 3, 6, 12, 24, 48)

    def __init__(self, n_vars, seq_len, pred_len, n_states=0, n_modes=4, pair_lr=0.2):
        super().__init__()
        self.n_states, self.n_modes = n_states, n_modes
        response = torch.randn(pred_len, seq_len) * 0.01
        response[:, -1] += 0.5
        self.response = scaled_lr(nn.Parameter(response), 4.0)
        self.weight = scaled_lr(nn.Parameter(torch.randn(n_vars, n_vars)), 4.0)
        self.scale = scaled_lr(nn.Parameter(torch.zeros(n_vars)), 4.0)
        if n_states:
            self.output = scaled_lr(nn.Parameter(torch.zeros(n_modes * n_states, n_vars, n_vars)), pair_lr)
            self.log_decay = nn.Parameter(torch.logspace(0, -2, n_modes).log())
            self.speed = nn.Parameter(torch.linspace(0, 1, n_modes) * math.pi / 12)
            self.register_buffer("steps", torch.arange(1, pred_len + 1).float())
            self.register_buffer("phase", torch.arange(n_modes)[:, None] % 2 * math.pi / 2)

    def forward(self, r):                                                # [B, L, N] -> [B, H, N]
        y = self.scale * ((self.response @ r) @ F.normalize(F.softplus(self.weight), p=1, dim=-1).T)
        if not self.n_states:
            return y
        last = r[:, -1]
        s = torch.stack([last] + [last - r[:, -1 - k] for k in self.SCALES[: self.n_states - 1]])
        modes = torch.exp(-self.log_decay.exp()[:, None] * self.steps) * torch.cos(
            self.speed[:, None] * self.steps - self.phase)
        c = self.output.unflatten(0, (self.n_modes, self.n_states)).transpose(2, 3)
        return y + torch.einsum("qkbn,qh->bhn", s[None] @ c, modes)


class SelectiveDelay(nn.Module):
    """Lead-lag whose delay is selected by the data, for relations whose delay drifts.

        led_n(t) = sum_j a_nj sum_tau w_nj(tau) z_j(t - tau),   w_nj = softmax(prior_nj(tau) + k_nj rho_nj(tau))

    z_j is the leader's innovation, continued after the forecast origin by its own free response.  A delay is a rotation
    of the leader's state: this is the input-dependent rotation angle of Mamba-3, one for every pair of variates.  rho is
    the normalized form of a correlation state with a forgetting time of `memory` steps,

        c_nj(tau; t) = exp(-1 / memory) c_nj(tau; t - 1) + d_n(t) d_j(t - tau),

    so that w_nj is the posterior of the delay.  The state starts from zero in every window or (stateful) is never reset.
    """

    def __init__(self, n_vars, max_lag, memory=48, stateful=False):
        super().__init__()
        self.max_lag, self.memory, self.history = max_lag, memory, None
        self.stateful = stateful
        self.gain = scaled_lr(nn.Parameter(torch.zeros(n_vars, n_vars)), 4.0)
        self.match = scaled_lr(nn.Parameter(torch.zeros(n_vars, n_vars)), 20.0)
        self.prior = scaled_lr(nn.Parameter(torch.zeros(n_vars, n_vars, max_lag + 1)), 20.0)
        self.register_buffer("others", 1 - torch.eye(n_vars))

    def correlation(self, d):                                            # [B, S, N] -> [B, follower, leader, lags]
        """The normalized state after the S steps d (evaluated in closed form)."""
        weight = torch.exp(torch.arange(1 - d.shape[1], 1, device=d.device) / self.memory)[:, None]
        power = (weight * d.square()).sum(1).sqrt() + 1e-4
        follower, leader = (torch.fft.rfft(v.transpose(1, 2), n=2 * d.shape[1]) for v in (weight * d, d))
        c = torch.fft.irfft(follower[:, :, None] * leader[:, None].conj(), n=2 * d.shape[1])[..., : self.max_lag + 1]
        return c / (power[:, :, None] * power[:, None])[..., None]

    def seen(self, origin):                                              # older steps have a weight below 1 %
        steps = origin[:, None] + torch.arange(-5 * self.memory - self.max_lag, 0, device=origin.device)
        return self.history[steps.clamp(min=0)] * (steps >= 0)[..., None]

    @torch.no_grad()
    def identify(self, d, seq_len, n_windows=512):
        """Sign of every relation and prior of its delay from the innovations d [T, N] of the training part."""
        origins = torch.linspace(seq_len, len(d), n_windows).long()
        rho = torch.cat([self.correlation(self.seen(t) if self.stateful else d[t[:, None] + torch.arange(-seq_len, 0)])
                         for t in origins.split(64)])
        mean = rho.mean(0)
        self.match.copy_(10 * mean.gather(-1, mean.abs().argmax(-1, keepdim=True))[..., 0].sign())
        self.prior.copy_((self.match[..., None] * rho).softmax(-1).mean(0).clamp(min=1e-4).log())

    def forward(self, r, future, origin):
        """innovation r [B, L, N], its free response future [B, H, N], origin [B]: first step after the window
        -> what the leaders explain [B, L + H, N]"""
        rho = self.correlation(self.seen(origin) if self.stateful else r)
        w = (self.prior + self.match[..., None] * rho).softmax(-1) * (self.gain * self.others)[..., None]
        z = F.pad(torch.cat([r, future], 1), (0, 0, self.max_lag, 0))    # nothing is known before the window
        z = z.unfold(1, self.max_lag + 1, 1).flip(-1)                    # [B, L + H, leader, lags]: z(t - lag)
        return torch.einsum("bhjt,bnjt->bhn", z, w)


class DelayCoupling(nn.Module):
    """The variates' tokens are exchanged through a row-normalized matrix.

    With n_groups > 0 every pair (n, j) also has a delay T_nj, the number of steps by which j leads n.  Channels are read
    as complex numbers in n_groups frequency bands and a delay is a rotation of the leader's state by exp(-i w T_nj).
    """

    def __init__(self, n_vars, d_model, dropout, n_groups=0):
        super().__init__()
        self.n_groups = n_groups
        self.weight = nn.Parameter(torch.eye(n_vars) + torch.randn(n_vars, n_vars))
        self.value, self.out = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        if n_groups:
            self.delay = scaled_lr(nn.Parameter(torch.zeros(n_vars, n_vars)), 10.0)
            self.register_buffer("freq", math.pi * (torch.arange(n_groups) + 0.5) / n_groups / 4)

    def forward(self, h):                                                # [B, N, T, D]
        b, n, t, d = h.shape
        a = self.dropout(F.normalize(F.softplus(self.weight), p=1, dim=-1))
        v = self.value(h)
        if not self.n_groups:
            return self.out((a @ v.reshape(b, n, t * d)).reshape(b, n, t, d))
        angle = self.freq[:, None, None] * self.delay
        c, s = (a * angle.cos())[:, None], (a * angle.sin())[:, None]    # [R, 1, N, N]
        v = v.float().unflatten(-1, (self.n_groups, 2, -1))              # [B, N, T, R, 2, D / 2R]
        re, im = v.permute(4, 3, 0, 1, 2, 5).flatten(4).unbind(0)        # [R, B, N, T * D / 2R]
        y = torch.stack([c @ re + s @ im, c @ im - s @ re])
        return self.out(y.unflatten(4, (t, -1)).permute(2, 3, 4, 1, 0, 5).reshape(b, n, t, d))


@torch.no_grad()
def pairwise_delay(x, day_len, max_lag=12):
    """delay[n, j] = steps by which j leads n: peak of the cross-correlation of the first differences without their
    daily profile."""
    z = x.diff(dim=0)
    n = len(z) // day_len * day_len
    z = z[:n].reshape(-1, day_len, x.shape[1])
    z = (z - z.mean(0)).reshape(n, -1)
    z = z / (z.std(0) + 1e-5)
    return torch.stack([z[k:].T @ z[: n - k] / n for k in range(max_lag + 1)], -1).argmax(-1).float()


# ------------------------------------------------------------------------------------------------------------ selection
class Block(nn.Module):
    """Variate coupling (who leads whom), then the Mamba-3 scan along time (how the state evolves)."""

    def __init__(self, n_vars, d_model, d_state, expand, dropout, n_groups, mode):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.couple = DelayCoupling(n_vars, d_model, dropout, n_groups)
        self.scan = Mamba3Mixer(d_model, d_state, expand, mode=mode)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        h = h + self.dropout(self.couple(self.norm1(h)))
        return h + self.dropout(self.scan(self.norm2(h).flatten(0, 1)).view_as(h))


class MambaTrunk(nn.Module):
    """Mamba-3 over [past patches | future segments] of every variate.  Only the states at the future segments are
    returned, so everything they know about the past has to travel through the Mamba state."""

    def __init__(self, n_vars, seq_len, pred_len, n_clock, calendar, d_model, d_state, expand, n_layers, patch_len,
                 n_future, dropout, n_groups, mode, summary):
        super().__init__()
        self.patch_len, self.n_past = patch_len, seq_len // patch_len
        self.embed_window = nn.Linear(seq_len * (1 + calendar), d_model) if summary else None
        self.seg_len = math.ceil(pred_len / n_future)
        self.n_seg = math.ceil(pred_len / self.seg_len)
        self.padding = self.n_seg * self.seg_len - pred_len
        self.embed_past = nn.Linear(patch_len * (1 + calendar), d_model)
        self.embed_future = nn.Linear(self.seg_len, d_model)
        self.embed_clock = nn.Linear(n_clock, d_model)
        self.position = nn.Parameter(torch.randn(self.n_past + self.n_seg, d_model) * 0.02)
        self.identity = nn.Parameter(torch.randn(n_vars, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            Block(n_vars, d_model, d_state, expand, dropout, n_groups, mode) for _ in range(n_layers))
        self.norm, self.dropout = nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, z, m, clock):
        """z [B, N, L] normalized window, m [B, N, L + H] normalized calendar or None, clock [B, C] -> [B, N, S, D]"""
        b, n, size = z.shape
        past = z.reshape(b, n, self.n_past, self.patch_len)
        future = z.new_zeros(b, n, self.n_seg, self.seg_len)
        if m is not None:
            past = torch.cat([past, m[..., :size].reshape(past.shape)], -1)
            future = F.pad(m[..., size:], (0, self.padding)).view_as(future)
        future = self.embed_future(future)
        if self.embed_window is not None:                                # the future starts from a summary of the window
            window = z if m is None else torch.cat([z, m[..., :size]], -1)
            future = future + self.embed_window(window)[:, :, None]
        h = torch.cat([self.embed_past(past), future], 2).float()
        h = h + self.position + self.identity + self.embed_clock(clock)[:, None, None]
        for block in self.blocks:
            h = block(h)
        return self.dropout(self.norm(h))[:, :, self.n_past:]


class MlpTrunk(nn.Module):
    """Cheap selector for many variates: looks at the whole window at once, one choice for the whole horizon."""

    n_seg = 1

    def __init__(self, n_vars, seq_len, pred_len, n_clock, calendar, d_model, dropout):
        super().__init__()
        self.seg_len = pred_len
        self.embed_past = nn.Linear(seq_len * (1 + calendar), d_model)
        self.embed_future = nn.Linear(pred_len, d_model) if calendar else None
        self.embed_clock = nn.Linear(n_clock, d_model)
        self.identity = nn.Parameter(torch.randn(n_vars, d_model) * 0.02)
        self.body = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.GELU())
        self.dropout = nn.Dropout(dropout)

    def forward(self, z, m, clock):
        size = z.shape[-1]
        h = self.embed_past(z if m is None else torch.cat([z, m[..., :size]], -1)) + self.identity
        h = h + self.embed_clock(clock)[:, None]
        if m is not None:
            h = h + self.embed_future(m[..., size:])
        return self.body(self.dropout(h))[:, :, None]


# ------------------------------------------------------------------------------------------------------------ the model
class CarryMamba(nn.Module):
    """x [B, L, N] (standardized window), t0 [B] (clock = number of time steps at its first row) -> [B, H, N]

    t0 only has to be right modulo one week, except with stateful=True: then it is the position in the history that was
    given to `identify` / `observe`.

    calendar      carried calendar state with observer gain
    stateful      the states (seasons, delays) keep following the series and are never reset (this uses observations
                  older than the window)
    selective_reset  the window may replace the seasonal state (needs a calendar and two days in the window)
    reversion     the level innovation decays towards the level of the carried state
    exchange_level  the level innovation is part of the state that leaders write into their followers, and its decay
                  starts from a closed-form estimate (for series whose levels are stationary; needs reversion)
    typical       the calendar state is the median week instead of the average week (series with rare large events)
    saturation    () or levels c: input gate, the responses also see the innovation cut at c times its mean size, so a
                  single spike has limited influence (a robust Kalman filter)
    max_scale     windows whose size exceeds this many training standard deviations are forecast in their own units
    n_responses   number of responses the selector chooses from (0: one fixed response)
    modal         the selected responses are free responses of damped rotating modes, only their input matrices differ
                  (for horizons of at least 48 steps, a shorter one has too few steps for that)
    level_input   the selected responses also act on the level innovation (off for series whose level drifts away)
    selector      "mamba" (Mamba-3 scan with variate coupling) or "mlp"
    correction    the selector's states are also decoded into an additive correction
    summary       "mamba" only: the future tokens start from a linear summary of the whole window
    n_clock       number of responses that are selected by the time of day / week alone
    n_states      > 0: pairwise lead-lag transfer functions between all variates (for data with real propagation),
                  n_modes decoder modes each, learned at pair_lr times the learning rate
    max_lag       > 0: every pair of variates also has a delay of up to max_lag steps that is selected by the data (for
                  relations whose delay drifts), with a forgetting time of lag_memory steps
    rank          > 0: low-rank deviation of every variate from the shared response
    n_groups      > 0: delay-aware coupling (delay = rotation) inside the Mamba-3 selector
    censored      variates that rest at their minimum (night, no rain, no traffic): forecast = max(minimum, state)
    """

    def __init__(self, seq_len, pred_len, n_vars, day_len, calendar=True, stateful=False,
                 seasons=((1, 3), (1, 10), (7, 3)), selective_reset=False, reversion=True, exchange_level=False,
                 typical=False, saturation=(), max_scale=None, min_var=1e-5, selector="mamba", n_responses=8,
                 modal=True, level_input=True, correction=True, summary=True, bounded=False, n_clock=0, coupled=True, n_states=0,
                 n_modes=4, pair_lr=0.2, max_lag=0, lag_memory=48, rank=0, censored=False, n_day=4, n_week=2,
                 n_harmonics=84, d_model=32, d_state=8, expand=1, n_layers=1, patch_len=12, n_future=4, dropout=0.0,
                 n_groups=0, mode="full"):
        super().__init__()
        self.seq_len, self.pred_len, self.day_len = seq_len, pred_len, day_len
        self.bounded, self.min_var, self.censored, self.rank = bounded, min_var, censored, rank
        self.typical, self.saturation, self.max_scale = typical, saturation, max_scale
        self.exchange_level = exchange_level and reversion
        self.calendar = CalendarState(n_vars, 7 * day_len, n_harmonics) if calendar else None
        self.season = None
        if calendar and stateful:
            self.season = SeasonalState(n_vars, day_len, seasons, len(self.calendar.coef))
        if calendar:
            self.prior_gain = nn.Parameter(torch.ones(n_vars))
            self.shrink = nn.Parameter(torch.zeros(n_vars))
        self.reset = SelectiveReset(n_vars, seq_len, pred_len, day_len) if selective_reset and calendar else None
        self.decay = nn.Parameter(torch.zeros(n_vars)) if reversion else None
        self.register_buffer("steps", torch.arange(1, pred_len + 1)[:, None] / seq_len)
        self.register_buffer("floor", torch.full((n_vars,), -1e6))

        self.response = scaled_lr(nn.Parameter(torch.zeros(pred_len, seq_len)), 4.0)
        if rank:
            self.own_u = nn.Parameter(torch.zeros(n_vars, rank))
            self.own_v = nn.Parameter(torch.randn(rank, pred_len, seq_len) * 0.02)
        if saturation:
            self.gated_response = scaled_lr(nn.Parameter(torch.zeros(pred_len, len(saturation) * seq_len)), 4.0)
        self.exchange = StateExchange(n_vars, seq_len, pred_len, n_states, n_modes, pair_lr) if coupled else None
        self.delayed = SelectiveDelay(n_vars, max_lag, lag_memory, stateful) if max_lag else None

        cycles = [k / day_len for k in range(1, n_day + 1)] + [k / (7 * day_len) for k in range(1, n_week + 1)]
        self.register_buffer("cycles", 2 * math.pi * torch.tensor(cycles))
        self.n_clock, self.n_responses = n_clock, n_responses
        self.level_input = level_input
        n_input = (1 + len(saturation)) * seq_len + level_input          # what the selected responses act on
        if n_clock:
            self.clock_responses = scaled_lr(nn.Parameter(torch.zeros(n_clock, pred_len, n_input)), 4.0)
            self.clock_choice = nn.Parameter(torch.randn(2 * len(cycles), n_clock) / math.sqrt(len(cycles)))
        self.trunk = None
        if n_responses or correction:
            args = n_vars, seq_len, pred_len, 2 * len(cycles), int(calendar), d_model
            self.trunk = MlpTrunk(*args, dropout) if selector == "mlp" else MambaTrunk(
                *args, d_state, expand, n_layers, patch_len, n_future, dropout, n_groups, mode, summary)
        if n_responses:
            self.modes = FreeModes(pred_len, day_len) if modal and pred_len >= 48 else None
            rows = len(self.modes.speed) if self.modes is not None else pred_len
            self.responses = nn.Parameter(torch.randn(n_responses, rows, n_input) * 0.01)
            self.choice = nn.Linear(d_model, n_responses)
            nn.init.zeros_(self.choice.weight)
            nn.init.zeros_(self.choice.bias)
        self.correct = nn.Linear(d_model, self.trunk.seg_len) if correction else None
        if correction:
            nn.init.zeros_(self.correct.weight)
            nn.init.zeros_(self.correct.bias)

    # ------------------------------------------------------------------------------------------------ identification
    @torch.no_grad()
    def identify(self, x, n_train, clock=None, max_lag=12, n_windows=2000):
        """Closed-form start values from the training part x[:n_train] of the series x [T, N]: calendar state, observer
        gain, resting level, decay of the level, and the delay of every pair of variates.
        clock [T]: time steps since the first row."""
        clock = torch.arange(len(x)) if clock is None else clock
        train, clock_train = x[:n_train], clock[:n_train]
        if self.censored:                                                # more than 2 % of the time at the minimum
            low = train.min(0).values
            self.floor.copy_(torch.where(((train - low).abs() < 1e-3).float().mean(0) > 0.02, low, self.floor))
        if self.calendar is not None:
            self.calendar.identify(train, clock_train, self.typical)
        if self.season is not None:
            self.season.reference.copy_(self.calendar.coef)
        self.observe(x, clock)
        if self.season is not None:
            origins = torch.linspace(0, n_train - self.seq_len - self.pred_len, 1500).long()
            self.season.identify(self._innovation(train, clock_train), clock[origins] + self.seq_len, self.pred_len)
        if self.calendar is not None:
            self.shrink.copy_(self._observer_gain(train, clock_train, n_windows))
        if self.exchange_level:
            self.decay.copy_(self._level_decay(train, clock_train, n_windows))
        if self.delayed is not None:
            self.delayed.identify(train if self.calendar is None else train - self.calendar(clock_train), self.seq_len)
        if isinstance(self.trunk, MambaTrunk) and self.trunk.blocks[0].couple.n_groups:
            delay = pairwise_delay(train, self.day_len, max_lag)
            for block in self.trunk.blocks:
                block.couple.delay.copy_(delay)
        return self

    def _innovation(self, x, clock):
        """x - calendar with one row per time step (nan where a step is missing)"""
        d = x.new_full((int(clock[-1]) + 1, x.shape[1]), float("nan"))
        for rows in torch.arange(len(x), device=x.device).split(4096):
            d[clock[rows]] = x[rows] if self.season is None else (
                x[rows] - self.calendar.basis(clock[rows]) @ self.season.reference)
        return d

    @torch.no_grad()
    def observe(self, x, clock):
        """stateful=True: run the carried states over the history x [T, N].  Causal: windows read them at their origin."""
        if self.season is not None:
            self.season.scan(self._innovation(x, clock))
        if self.delayed is not None and self.delayed.stateful:
            self.delayed.history = torch.nan_to_num(self._innovation(x, clock))

    def carried(self, t):
        """Carried state for the steps t [B, L + H]."""
        m = self.calendar(t)
        return m if self.season is None else m + self.season(t, self.seq_len)

    def _observer_gain(self, x, clock, n_windows):
        """Steady-state Kalman gain K = Cov(amplitude in the horizon, amplitude in the window) / Var(amplitude in the
        window), stored as the shrinkage lam with K = P / (P + lam)."""
        size, stats = self.seq_len + self.pred_len, []

        def center(v):
            return v - v.mean(1, keepdim=True)

        for start in torch.linspace(0, len(x) - size, n_windows).long().split(100):
            steps = torch.arange(size)
            v, m = x[start[:, None] + steps], self.carried(clock[start][:, None] + steps)
            for part in (slice(0, self.seq_len), slice(self.seq_len, None)):
                a, b = center(v[:, part]), center(m[:, part])
                stats.append(((a * b).mean(1), b.square().mean(1)))
        past, power, future, weight = (torch.cat(s) for s in (*zip(*stats[0::2]), *zip(*stats[1::2])))
        past, future = past / (power + 1e-6) - 1, future / (weight + 1e-6) - 1
        k = ((weight * future * past).sum(0) / ((weight * past.square()).sum(0) + 1e-6)).clamp(0.02, 0.98)
        lam = (power.mean(0) + 1e-6) * (1 - k) / k / 0.2
        return torch.where(lam > 20, lam, torch.log(torch.expm1(lam.clamp(1e-3, 20))))

    def _level_decay(self, x, clock, n_windows):
        """Rate of the decay exp(-rate h / L) that is closest to the regression of the innovation h steps after a window
        on its level in the window."""
        size, load, power = self.seq_len + self.pred_len, 0, 0
        for start in torch.linspace(0, len(x) - size, n_windows).long().split(100):
            steps = torch.arange(size)
            d = x[start[:, None] + steps]
            if self.calendar is not None:
                d = d - self.carried(clock[start][:, None] + steps)
            level = d[:, :self.seq_len].mean(1, keepdim=True)
            load, power = load + (level * d[:, self.seq_len:]).sum(0), power + level.square().sum((0, 1))
        rate = torch.cat([torch.zeros(1), torch.logspace(-2, 3, 501)])
        curves = torch.exp(-rate[:, None] * self.steps[:, 0])                                # [rates, H]
        return rate[(curves[:, :, None] - load / power).square().sum(1).argmin(0)]

    # ------------------------------------------------------------------------------------------------------- forecast
    def select(self, a, e):
        """sum_p a_p V_p e with the choice a [B, N, segments, P], the responses V_p and their input e [B, E, N].
        modal: V_p = (free modes) B_p, the choice is a choice of the input matrix B like in Mamba"""
        b, size, n = e.shape
        v = self.responses.flatten(0, 1) @ e.transpose(0, 1).reshape(size, b * n)
        v = v.view(len(self.responses), -1, b * n)
        if self.modes is not None:
            v = self.modes() @ v
        v = F.pad(v, (0, 0, 0, a.shape[2] * self.trunk.seg_len - self.pred_len))
        v = v.unflatten(1, (a.shape[2], -1)) * a.flatten(0, 1).permute(2, 1, 0)[:, :, None]
        return v.sum(0).flatten(0, 1)[: self.pred_len].view(-1, b, n).transpose(0, 1)

    def forward(self, x, t0):
        if self.max_scale is None:
            return self.forecast(x, t0)
        scale = (x.square().mean(1, keepdim=True).sqrt() / self.max_scale).clamp(min=1)
        return self.forecast(x / scale, t0, scale) * scale

    def forecast(self, x, t0, scale=None):
        size, pred = self.seq_len, self.pred_len
        mean = x.mean(1, keepdim=True)
        x = x - mean
        std = (x.square().mean(1, keepdim=True) + self.min_var).sqrt()
        r, y, level, m = x, mean, mean, None
        if self.calendar is not None:                                    # observer: how strong is the carried state now?
            m = self.carried(t0[:, None] + torch.arange(size + pred, device=x.device))
            if self.season is not None and scale is not None:
                m = m / scale
            base = m[:, :size].mean(1, keepdim=True)
            m, level, lam = m - base, mean - base, F.softplus(self.shrink) * 0.2
            m = m * ((x * m[:, :size]).mean(1, keepdim=True) + lam * self.prior_gain) / (
                m[:, :size].square().mean(1, keepdim=True) + lam)
            if self.reset is not None:
                m = m + self.reset(x - m[:, :size], m)
            r, y = x - m[:, :size], y + m[:, size:]
        z = r.clamp(-5, 5)                                               # what the variates exchange, and
        ahead = self.response @ z if self.delayed is not None else None  # its own free response
        if self.decay is not None:
            keep = torch.exp(-self.decay * self.steps)
            y = y + level * (keep - 1)
            if self.exchange_level:
                z = (r + level).clamp(-5, 5)
                ahead = ahead + level * keep if ahead is not None else None

        if self.exchange is not None:
            y = y + self.exchange(z)
        if self.delayed is not None:                                     # the own responses continue only what the
            led = self.delayed(z, ahead, t0 + size)                      # leaders do not explain
            y, r = y + led[:, size:], r - led[:, :size]
            if self.exchange_level:                                      # the rest has a level of its own
                rest = r.mean(1, keepdim=True)
                y, r, level = y + rest * keep, r - rest, level + rest
        y = y + self.response @ r
        gated = []
        if self.saturation:
            size_r = r.abs().mean(1, keepdim=True) + 1e-4
            gated = torch.cat([r.minimum(c * size_r).maximum(-c * size_r) for c in self.saturation], 1)
            y = y + self.gated_response @ gated
            gated = [gated.clamp(-5, 5)]
        r, level = r.clamp(-5, 5), level.clamp(-5, 5)
        if self.rank:
            y = y + torch.einsum("np,bphn->bhn", self.own_u, self.own_v @ r[:, None])

        e = torch.cat([r, *[level] * self.level_input, *gated], 1)       # what the selected responses act on
        angle = (t0[:, None] + size).float() % (7 * self.day_len) * self.cycles
        clock = torch.cat([angle.cos(), angle.sin()], -1)
        if self.n_clock:
            y = y + torch.einsum("bp,phl->bhl", clock @ self.clock_choice, self.clock_responses) @ e
        if self.trunk is not None:
            h = self.trunk((x / std).transpose(1, 2), None if m is None else (m / std).transpose(1, 2), clock)
            if self.n_responses:
                a = self.choice(h).float()                               # [B, N, segments, responses]
                y = y + self.select(torch.tanh(a) if self.bounded else a, e)
            if self.correct is not None:
                y = y + self.correct(h).float().flatten(2)[..., :pred].transpose(1, 2) * std
        if self.censored:                                                # the state may go below, the observation cannot
            leak = 0.05 * (y - self.floor) if self.training else torch.zeros_like(y)
            y = torch.where(y >= self.floor, y, self.floor + leak)
        return y
