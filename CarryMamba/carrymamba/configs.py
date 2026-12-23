"""Settings per data set (chosen on the validation split; ETTh1 / ETTh2: seasonal cross-validation inside the training
split, because their official validation split is a single season with an unusual level drift)."""

SMALL = dict(lr=1e-3, epochs=8, steps=400, batch_size=32, patience=4, val_stride=2)
LARGE = dict(lr=2e-3, epochs=5, steps=1000, batch_size=8, patience=5, val_stride=8)
SEASONS = ((1, 2), (1, 5), (1, 20), (7, 2), (7, 5))                      # (days, time constant in periods)

MODEL = {
    "ETTh1": dict(dropout=0.1),
    "ETTh2": dict(n_responses=0),
    "ETTm1": dict(dropout=0.1),
    "ETTm2": dict(dropout=0.1),
    "Weather": dict(dropout=0.1, n_states=5, rank=4),
    "Exchange": dict(calendar=False, coupled=False, n_responses=0),
    "ECL": dict(),
    "Traffic": dict(),
    "Solar": dict(n_clock=16, n_day=8, n_week=0, censored=True),
    "PEMS": dict(bounded=True, min_var=0.01),
}
FIT = {"Weather": dict(SMALL, batch_size=16), "ECL": LARGE, "Solar": LARGE, "PEMS": LARGE,
       "Traffic": dict(LARGE, batch_size=4, steps=1200, val_stride=16)}


def get_config(name, pred_len, stateful):
    key = "PEMS" if name.startswith("PEMS") else name
    model, fit = dict(MODEL[key]), dict(FIT.get(key, SMALL))
    if stateful and model.get("calendar", True):
        model.update(stateful=True, seasons=SEASONS)
    return model, fit
