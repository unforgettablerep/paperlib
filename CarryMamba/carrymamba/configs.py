"""Settings per data set, chosen on the validation split.

reversion=False for all ETT sets and Exchange: their levels drift, an innovation of the level stays where it is.
(The validation split says so for ETTh2, ETTm1, ETTm2 and Exchange; ETTh1 follows its family.)"""

SMALL = dict(lr=1e-3, epochs=8, steps=400, batch_size=32, patience=4, val_stride=2)
LARGE = dict(lr=2e-3, epochs=5, steps=1000, batch_size=8, patience=5, val_stride=8)
HOURLY = dict(SMALL, lr=5e-4, epochs=6, steps=200, patience=3)

MODEL = {
    "ETTh1": dict(dropout=0.1, reversion=False, level_input=False, calendar=False),
    "ETTh2": dict(n_responses=0, correction=False, reversion=False, calendar=False),     # only the linear skeleton
    "ETTm1": dict(dropout=0.1, reversion=False),
    "ETTm2": dict(dropout=0.1, reversion=False, level_input=False),
    "Weather": dict(dropout=0.1, level_input=False, n_states=5, rank=4),
    "Exchange": dict(n_responses=0, correction=False, reversion=False, calendar=False, coupled=False),
    "ECL": dict(patch_len=24, selective_reset=True),                     # one token per day
    "Traffic": dict(patch_len=24, selective_reset=True, max_scale=2.0, saturation=(0.5, 1.5), typical=True),
    "Solar": dict(n_responses=0, correction=False, n_clock=16, n_day=8, n_week=0, censored=True),
    "PEMS": dict(bounded=True, min_var=0.01, patch_len=16, n_future=2),
    "NOAA": dict(n_responses=0, correction=False, calendar=False, exchange_level=True, n_states=5, pair_lr=1.0),
}
FIT = {
    "ETTh1": HOURLY, "ETTh2": HOURLY, "ETTm2": dict(SMALL, lr=3e-4), "Weather": dict(SMALL, batch_size=16),
    "ECL": LARGE, "Solar": LARGE, "PEMS": LARGE, "Traffic": dict(LARGE, batch_size=4, val_stride=16),
    "NOAA": dict(SMALL, lr=2e-3),
}


def get_config(name, pred_len, stateful):
    """-> (arguments of CarryMamba, arguments of train.fit)"""
    key = "PEMS" if name.startswith("PEMS") else name
    model, fit = dict(MODEL[key]), dict(FIT.get(key, SMALL))
    if key == "PEMS" and pred_len >= 48:                                 # segments of at most 24 steps
        model.update(n_future=4)
    if stateful:                                                         # the never-reset state follows the series itself
        model.update(stateful=True, calendar=True, selective_reset=False)
        if key == "Solar":                                               # validation prefers the Mamba-3 trunk here
            model.update(n_responses=8, correction=True, n_clock=0)
        if key == "ETTh2":                                               # ... and here
            model.update(n_responses=8, correction=True, dropout=0.1, level_input=False)
    return model, fit
