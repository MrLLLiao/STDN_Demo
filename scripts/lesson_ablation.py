"""在上一课的配对窗口上逐个删除解码器参考向量。"""

import hashlib
import json
import sys
import numpy as np
import pandas as pd
from lesson_attention import ROOT, RUNS, Forecaster, load_split, read_config, torch


def main(run):
    pair = np.load(run / "heads/paired.npz")
    with (run / "best.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        digest != pair["sha256"].item()
        or digest
        != json.loads((run / "metrics.json").read_text(encoding="utf8"))[
            "checkpoint_sha256"
        ]
    ):
        raise ValueError("权重与上一课不匹配")
    config = read_config(run / "config.conf")
    test = load_split(
        ROOT / config["Data"]["graph_signal_matrix_filename"], config, "test"
    )
    model = Forecaster.from_run(run, torch.device("cuda:0"))
    layer = model.network.Decoder[0].mab1
    rows = []
    for (d, t), index in np.ndenumerate(pair["windows"]):
        past, target, cal = test[int(index)]
        np.testing.assert_allclose(past[..., 0].numpy().mean(0), pair["flow"][d, t])

        def predict():
            return (
                model.predict(past[None], cal[None])[0, ..., 0]
                .cpu()
                .numpy()
                .astype(float)
            )

        base = predict()
        for slot in range(3):

            def remove(module, args):
                q, h, b = args
                assert h.size(1) == 3
                return q, h[:, [j for j in range(3) if j != slot]], b

            handle = layer.register_forward_pre_hook(remove)
            try:
                pred = predict()
            finally:
                handle.remove()
            y = target[..., 0].numpy()
            assert y.shape == pred.shape == (12, 406)
            rows.append(
                pd.DataFrame(
                    dict(
                        date=pair["dates"][d],
                        hour=pair["hours"][t],
                        window=index,
                        removed=slot + 1,
                        node=np.tile(np.arange(406), 12),
                        step=np.repeat(np.arange(1, 13), 406),
                        actual=y.flatten(),
                        baseline=base.flatten(),
                        ablated=pred.flatten(),
                    )
                )
            )
        np.testing.assert_allclose(predict(), base, atol=1e-4, rtol=1e-5)
    df = pd.concat(rows, ignore_index=True)
    df["shift"] = df.ablated - df.baseline
    df["magnitude"] = df["shift"].abs()
    df["mae0"] = (df.baseline - df.actual).abs()
    df["mae1"] = (df.ablated - df.actual).abs()
    df["delta"] = df.mae1 - df.mae0
    out = run / "ablation"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "steps.csv.gz", index=False)
    cols = [
        "actual",
        "baseline",
        "ablated",
        "shift",
        "magnitude",
        "mae0",
        "mae1",
        "delta",
    ]
    for name, data in [
        ("period", df),
        ("overall", df.assign(hour=-1)),
        ("peak", df[df.hour != 13].assign(hour=0)),
    ]:
        keys = ["hour", "removed"]
        nodes = data.groupby(keys + ["node"])[cols].mean().reset_index()
        nodes.to_csv(out / f"{name}_nodes.csv", index=False)
        stats = nodes.groupby(keys)[cols].mean()
        for label, mask in [
            ("worse", nodes.delta > 1e-6),
            ("better", nodes.delta < -1e-6),
        ]:
            stats[label] = mask.groupby([nodes.hour, nodes.removed]).sum()
        stats["same"] = 406 - stats.worse - stats.better
        stats.to_csv(out / f"{name}.csv")
        if name != "peak":
            print(stats[["mae0", "delta", "worse", "better"]].round(4))
        if name == "period":
            print(nodes[nodes.node == 397].round(3).to_string(index=False))
    print(pair["dates"], digest)


if __name__ == "__main__":
    main(RUNS / sys.argv[1])
