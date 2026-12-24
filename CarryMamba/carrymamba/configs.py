"""Settings per data set, chosen on the validation split (ETTh1 / ETTh2: seasonal cross-validation inside the training
split, because their official validation split is a single season with an unusual level drift)."""

SMALL = dict(lr=1e-3, epochs=8, steps=400, batch_size=32, patience=4, val_stride=2)
LARGE = dict(lr=2e-3, epochs=5, steps=1000, batch_size=8, patience=5, val_stride=8)
HOURLY = dict(SMALL, lr=5e-4, epochs=6, steps=200, patience=3)

MODEL = {
    "ETTh1": dict(dropout=0.1, calendar=False, level_input=False),
    "ETTh2": dict(n_responses=0, correction=False),                      # only the linear state-space skeleton
    "ETTm1": dict(dropout=0.1, reversion=False),
    "ETTm2": dict(dropout=0.1, reversion=False, level_input=False),
    "Weather": dict(dropout=0.1, level_input=False, n_states=5, rank=4),
    "Exchange": dict(n_responses=0, correction=False, calendar=False, coupled=False),
    "ECL": dict(patch_len=24),                                           # one token per day
    "Traffic": dict(patch_len=24, max_scale=2.0, saturation=(0.5, 1.5), typical=True),
    "Solar": dict(n_responses=0, correction=False, n_clock=16, n_day=8, n_week=0, censored=True),
    "PEMS": dict(bounded=True, min_var=0.01, patch_len=16, n_future=2),
    "NOAA": dict(n_responses=0, correction=False, calendar=False, n_states=5, pair_lr=1.0),
}
FIT = {"ETTh1": HOURLY, "ETTh2": HOURLY, "Weather": dict(SMALL, batch_size=16), "ECL": LARGE, "Solar": LARGE,
       "PEMS": LARGE, "NOAA": dict(SMALL, lr=2e-3), "Traffic": dict(LARGE, batch_size=4, val_stride=16)}


def get_config(name, pred_len, stateful):
    """-> (arguments of CarryMamba, arguments of train.fit)"""
    key = "PEMS" if name.startswith("PEMS") else name
    model, fit = dict(MODEL[key]), dict(FIT.get(key, SMALL))
    if key == "PEMS" and pred_len >= 48:                                 # segments of at most 24 steps
        model.update(n_future=4)
    if stateful:                                                         # the carried state follows the calendar state
        model.update(stateful=True, calendar=True)
        if key == "Solar":                                               # validation prefers the Mamba-3 trunk here
            model.update(n_responses=8, correction=True, n_clock=0)
    return model, fit
