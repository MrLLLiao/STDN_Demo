"""比较 JiNan 同日三个时段的逐头注意力。"""

import argparse
import csv
import hashlib
import json

import numpy as np
from lesson_attention import (
    ROOT,
    RUNS,
    Forecaster,
    capture_attention,
    load_split,
    read_config,
    replay_clock,
    run_file,
    torch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    args = parser.parse_args()
    metrics = run_file(RUNS, "metrics.json", args.run)
    run = metrics.parent
    meta = json.loads(metrics.read_text(encoding="utf8"))
    with (run / "best.pt").open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != meta["checkpoint_sha256"]:
        raise ValueError("权重校验失败")
    config = read_config(run / "config.conf")
    archive = ROOT / config["Data"]["graph_signal_matrix_filename"]
    test = load_split(archive, config, "test")
    hours = [8, 13, 18]
    ids = [
        i for i in range(len(test)) if int(test[i][2][12, 1]) in [h * 12 for h in hours]
    ]
    times = replay_clock(archive.with_name("JiNan.npz"), test, ids, 12, 12, 5)
    days = {}
    for i in ids:
        stamp = times[i][12]
        days.setdefault(stamp[:10], {})[int(stamp[11:13])] = i
    paired = {d: [row[h] for h in hours] for d, row in days.items() if len(row) == 3}
    print(run.name, paired)
    if len(paired) < 2:
        raise ValueError("配对日期不足")
    model = Forecaster.from_run(
        run, torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    rows = []
    for group in paired.values():
        for i in group:
            past, _, calendar = test[i]
            weights, _ = capture_attention(model, past, calendar, slice(None), [])
            rows.append(
                (
                    past[..., 0].numpy().mean(0),
                    weights["Decoder.0.mab0"],
                    weights["Decoder.0.mab1"],
                )
            )
    flow, a, b = [np.stack(x).reshape(len(paired), 3, *x[0].shape) for x in zip(*rows)]
    assert a.shape[2:] == (8, 406, 3, 12) and b.shape[2:] == (8, 406, 12, 3)
    out = run / "heads"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / "paired.npz",
        dates=list(paired),
        windows=list(paired.values()),
        hours=hours,
        flow=flow,
        mab0=a,
        mab1=b,
        sha256=digest,
    )
    summarize(out, hours, flow, a, b)


def summarize(out, hours, flow, a, b):
    print("flow", flow.mean((0, 2)), flow.mean(0)[:, [0, 100, 200]])
    for x in (a, b):
        tv = abs(x.astype(float) - 1 / x.shape[-1]).sum(-1) / 2
        print("mean TV from uniform", tv.mean((0, 1, 3, 4)))
    # 先对12个查询位置求均值，再按日确定首选参考向量。并列不算稳定。
    p = b.astype(float).mean(-2)
    winner = p.argmax(-1)
    gap = np.diff(np.sort(p, axis=-1)[..., -2:], axis=-1)[..., 0].min(0)
    stable = (np.ptp(winner, axis=0) == 0) & (gap > 0)
    print("stable", stable.mean((0, 2)))
    print("stable with margin >= .05", (stable & (gap >= 0.05)).mean((0, 2)))
    fixed = stable.all(0)
    print(
        "stable all periods",
        fixed.sum(),
        "different choices",
        (fixed & (np.ptp(winner[0], axis=0) > 0)).sum(),
    )
    means = p.mean(0)
    traffic = flow.mean(0)
    with (out / "slots.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "hour",
                "head",
                "node",
                "past_mean",
                "I1",
                "I2",
                "I3",
                "stable_slot",
                "min_gap",
            ]
        )
        for t, h, n in np.ndindex(stable.shape):
            slot = winner[0, t, h, n] + 1 if stable[t, h, n] else ""
            writer.writerow(
                [hours[t], h + 1, n, traffic[t, n], *means[t, h, n], slot, gap[t, h, n]]
            )
            if h == 7 and n in (0, 100, 200):
                print(hours[t], n, means[t, h, n].round(3), slot)


if __name__ == "__main__":
    main()
