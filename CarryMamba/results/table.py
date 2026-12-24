"""Markdown tables from the raw results in this folder:  python results/table.py"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange", "Solar", "ECL", "Traffic", "PEMS04", "PEMS08"]
# averages over the four horizons, Table 1 of the OLinear paper (figures/long_term_forecasting.png in its repository):
# OLinear, TimeMixer++, iTransformer; all with a window of 96 steps
PAPER = {"ETT": ((0.359, 0.376), (0.349, 0.377), (0.383, 0.399)),
         "Weather": ((0.237, 0.260), (0.226, 0.262), (0.258, 0.279)),
         "Exchange": ((0.355, 0.399), (0.357, 0.409), (0.360, 0.403)),
         "Solar": ((0.215, 0.217), (0.203, 0.258), (0.233, 0.262)),
         "ECL": ((0.159, 0.248), (0.165, 0.253), (0.178, 0.270)),
         "Traffic": ((0.451, 0.247), (0.416, 0.264), (0.428, 0.282)),
         "PEMS04": ((0.091, 0.190), (0.136, 0.251), (0.111, 0.221)),
         "PEMS08": ((0.113, 0.194), (0.200, 0.279), (0.150, 0.226))}


def load(name):
    """{variant: {(data, pred_len): (mse, mae, number of seeds)}}"""
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    path = os.path.join(HERE, name + ".jsonl")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            runs[r.get("variant", "")][r["data"], r["pred_len"]].append((r["mse"], r["mae"]))
    return {variant: {k: (*[sum(v[i] for v in part[k]) / len(part[k]) for i in (0, 1)], len(part[k])) for k in part}
            for variant, part in runs.items()}


def average(runs, names):
    """mean over the horizons (and data sets), None if something is missing"""
    out = []
    for name in names:
        horizons = (12, 24, 48, 96) if name.startswith("PEMS") else (96, 192, 336, 720)
        if any((name, h) not in runs for h in horizons):
            return None
        out += [runs[name, h][:2] for h in horizons]
    return [sum(v[i] for v in out) / len(out) for i in (0, 1)]


def cell(pair, bold=False):
    text = "–" if pair is None else f"{pair[0]:.3f} / {pair[1]:.3f}"
    return f"**{text}**" if bold and pair is not None else text


def averages(reset, stateful):
    lines = ["| | CarryMamba, L = 96 | OLinear | TimeMixer++ | iTransformer | CarryMamba, stateful |", "|---|---|---|---|---|---|"]
    for name, papers in PAPER.items():
        names = ORDER[:4] if name == "ETT" else [name]
        row = [average(reset, names), *papers]
        best = [min(round(v[i], 3) for v in row if v is not None) for i in (0, 1)]
        cells = []
        for v in row:
            parts = ["–"] if v is None else [f"**{v[i]:.3f}**" if round(v[i], 3) == best[i] else f"{v[i]:.3f}" for i in (0, 1)]
            cells.append(" / ".join(parts))
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {cell(average(stateful, names))} |")
    return "\n".join(lines)


def horizons(reset, stateful):
    lines = ["| 数据 | H | L = 96 | stateful | 种子数 |", "|---|---|---|---|---|"]
    for name in ORDER:
        for h in sorted({k[1] for k in (*reset, *stateful) if k[0] == name}):
            a, b = reset.get((name, h)), stateful.get((name, h))
            lines.append(f"| {name} | {h} | {cell(a)} | {cell(b)} | {' / '.join(str(v[2]) if v else '–' for v in (a, b))} |")
    return "\n".join(lines)


def variants(runs, label):
    """one row per variant, one column per (data, horizon)"""
    keys = sorted({k for part in runs.values() for k in part}, key=lambda k: (k[0], k[1]))
    lines = [f"| {label} | " + " | ".join(f"{d}-{h}" for d, h in keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for variant, part in runs.items():
        lines.append(f"| {variant} | " + " | ".join(cell(part.get(k)) for k in keys) + " |")
    return "\n".join(lines)


def exchange():
    """where the lead-lag information enters: MSE and recovered share of the attainable gain"""
    place, synth, noaa = load_mse("placement"), load_mse("synthetic"), load("noaa")
    other = {"逐对传递函数": "逐对传递函数（采用）"}                     # name of the same variant in noaa.jsonl
    start, best = place.get("不加时滞信息", {}), synth.get("最优预测（已知真实过程）", {})

    def row(name, part, pressure):
        cells = []
        for d in ("fixed", "drift"):
            v = part.get(d)
            share = f"（{100 * (start[d] - v) / (start[d] - best[d]):.0f} %）".replace("-", "−") if v and d in start and d in best else ""
            cells.append(f"{v:.3f}{share}" if v else "–")
        return f"| {name} | " + " | ".join(cells) + f" | {f'{pressure:.3f}' if pressure else '–'} |"

    lines = ["| MSE（回收） | 合成，固定时滞 | 合成，漂移时滞 | 气压 |", "|---|---|---|---|"]
    lines += [row("S-Mamba：" + name, part, part.get("noaa")) for name, part in place.items()]
    for name, part in synth.items():
        pressure = noaa.get(other.get(name, name), {}).get(("NOAA", 48))
        other_model = any(word in name for word in ("最优", "LIFT", "向量自回归"))
        lines.append(row(name if other_model else "**CarryMamba**：" + name, part, pressure and (pressure[2] >= 3 or "向量自回归" in name) and pressure[0]))
    return "\n".join(lines)


def load_mse(name):
    """{variant: {data: mean MSE over the seeds}}, without settings of which seeds are missing"""
    seeds = {"fixed": 5, "drift": 5, "noaa": 3}
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    path = os.path.join(HERE, name + ".jsonl")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            runs[r["variant"]][r["data"]].append(r["mse"])
    return {variant: {d: sum(v) / len(v) for d, v in part.items() if len(v) >= seeds[d]} for variant, part in runs.items()}


def main():
    reset, stateful = load("reset").get("", {}), load("stateful").get("", {})
    print("## averages over four horizons, MSE / MAE\n\n" + averages(reset, stateful))
    print("\n## all horizons\n\n" + horizons(reset, stateful))
    print("\n## where the lead-lag information enters\n\n" + exchange())
    for name in ("ablation", "control", "noaa"):
        print(f"\n## {name}\n\n" + variants(load(name), "MSE / MAE"))


if __name__ == "__main__":
    main()
