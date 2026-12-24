"""CarryMamba inside the M2Patch framework: copy this file to src/model/ and the folder carrymamba/ next to src/.

Everything the framework offers a hook for is used: build_optimizer (learning-rate multipliers of the linear responses)
and compute_train_loss (L1 loss with weights 1 / sqrt(step)).  The calendar phase of a window is read from its marks.
"""
import torch
import torch.nn as nn

from carrymamba.configs import get_config
from carrymamba.data import FILES
from carrymamba.model import CarryMamba

NAMES = {"weather": "Weather", "electricity": "ECL", "traffic": "Traffic", "exchange": "Exchange", "solar": "Solar"}


def dataset_name(configs):
    """ETTh1, Weather, ECL, ... from --data and --data_path"""
    if configs.data in FILES:
        return configs.data
    path = configs.data_path.lower()
    return next((v for k, v in NAMES.items() if k in path), configs.data_path.split(".")[0].upper())


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        name = dataset_name(configs)
        self.day_len, self.freq = FILES[name][1], configs.freq
        self.time_features = configs.embed == "timeF"
        args, _ = get_config(name, configs.pred_len, stateful=False)
        for key in ("d_model", "d_state", "dropout", "selector", "n_layers", "n_states", "max_lag"):
            value = getattr(configs, f"carry_{key}", None)
            if value is not None:
                args[key] = value
        self.core = CarryMamba(configs.seq_len, configs.pred_len, configs.enc_in, self.day_len, **args)
        self.identify(configs)

    @torch.no_grad()
    def identify(self, configs):
        """Closed-form start values from the framework's own training split."""
        from src.data_provider.data_factory import data_provider

        data = data_provider(configs, "train")[0]
        x, clock, size = data.data_x.float(), None, self.day_len // 24
        if getattr(data, "data_stamp", None) is not None:                # phase in the week of every training row
            mark = data.data_stamp.float()
            clock = self.phase(torch.cat([mark, mark[-1:].expand(size, -1)]).unfold(0, size + 1, 1).transpose(1, 2))
        self.core.identify(x, len(x), clock)

    def phase(self, mark):
        """Row of the week in which a window starts, from its time marks [B, L, M]."""
        if mark.shape[-1] == 1:                                          # row number (Solar / PEMS with the patch below)
            return mark[:, 0, 0].round().long()
        if self.time_features:                                           # scaled to [-0.5, 0.5]; minutely data start with
            shift = int(self.freq.endswith(("t", "min")))                # the minute of the hour
            hour, day = (mark[..., shift] + 0.5) * 23, (mark[..., shift + 1] + 0.5) * 6
        else:                                                            # month, day, weekday, hour, ...
            day, hour = mark[..., 2], mark[..., 3]
        hour, day = hour.round().long(), day.round().long()
        rows = self.day_len // 24
        run = (hour == hour[:, :1]).long().cumprod(1).sum(1).clamp(max=rows)        # rows until the hour changes
        return (day[:, 0] * 24 + hour[:, 0]) * rows + rows - run

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if x_mark_enc is None:
            raise ValueError("CarryMamba needs the time marks; for Solar / PEMS see the patch in the README")
        return self.core(x_enc, self.phase(x_mark_enc))

    def compute_train_loss(self, x, y, x_mark, y_mark):
        weight = torch.arange(1, y.shape[1] + 1, device=y.device).float().rsqrt()[None, :, None]
        return ((self(x, x_mark) - y).abs() * weight).mean()

    def build_optimizer(self, lr, weight_decay=0.0, optim_type="Adam"):
        groups = {}
        for p in self.parameters():
            groups.setdefault(getattr(p, "lr_scale", 1.0), []).append(p)
        groups = [{"params": p, "lr": lr * scale} for scale, p in sorted(groups.items())]
        return getattr(torch.optim, optim_type)(groups, lr=lr, weight_decay=weight_decay)
