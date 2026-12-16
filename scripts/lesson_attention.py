"""从一次导出的权重中读取单窗口解码器注意力。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stdn_demo import ROOT, RUNS, run_file
from stdn_demo.data import load_split, read_config, replay_clock
from stdn_demo.upstream import Forecaster


def capture_attention(model, history, calendar, node, trace):
    network = model.network
    decoder = network.Decoder[0]
    attention_code = decoder.mab0.forward.__code__
    names = {module: name for name, module in network.named_modules()}
    arrays = {}

    def capture(frame, event, value):
        if event != "return" or frame.f_code is not attention_code:
            return
        fields = frame.f_locals
        name = names[fields["self"]]
        weights = fields["attention"]
        trace.append(f"{name} Q={tuple(fields['query'].shape)} K={tuple(fields['key'].shape)} "
                     f"A={tuple(weights.shape)}")
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        assert (weights >= 0).all()
        arrays[name] = weights[:, node].cpu().numpy()

    def record(module, args, result):
        if module is network.GCN:
            trace.append(f"graph {tuple(args[1][0].shape)}")
        for tensor in result if isinstance(result, tuple) else (result,):
            assert tensor.isfinite().all()
            trace.append(f"{names[module]} {tuple(tensor.shape)}")

    handles = []
    for module, name in names.items():
        if (name and "." not in name and name != "Decoder") or isinstance(module, (type(decoder), type(decoder.mab0))):
            handles.append(module.register_forward_hook(record))
    prior = sys.getprofile()
    try:
        sys.setprofile(capture)
        prediction = model.predict(history[None], calendar[None])
    finally:
        sys.setprofile(prior)
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(prediction, model.predict(history[None], calendar[None]))
    return arrays, prediction[0]


def plot_heads(arrays, steps, title, output, trace):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for index in range(2):
        heads = arrays[f"Decoder.0.mab{index}"]
        matrix = heads.mean(0)
        trace.append(str(matrix))
        slots = [f"I{slot + 1}" for slot in range(matrix.shape[index])]
        figure, axes = plt.subplots(figsize=(6, 7) if index else (12, 3.6), layout="constrained")
        image = axes.imshow(matrix, cmap="viridis", aspect="auto")
        axes.set_xticks(range(matrix.shape[1]), slots if index else steps)
        axes.set_yticks(range(matrix.shape[0]), steps if index else slots)
        axes.set(xlabel="Key  /  " + ("updated slots" if index else "decoder positions"), ylabel="Query",
                 title=f"{title}\nDecoder[0].mab{index} | mean of {len(heads)} heads | uniform = {1/matrix.shape[1]:.4f}")
        for (row, column), weight in np.ndenumerate(matrix):
            axes.text(column, row, f"{weight:.5f}", ha="center", va="center",
                      color="black" if image.norm(weight) > 0.55 else "white")
        figure.colorbar(image, ax=axes)
        figure.savefig(output / f"mab{index}.png", dpi=160)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="默认选择最近完成评估的实验")
    parser.add_argument("--window", type=int, default=143)
    parser.add_argument("--node", type=int, default=0)
    args = parser.parse_args()
    try:
        metrics = run_file(RUNS, "metrics.json", args.run)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    run = metrics.parent
    manifest = json.loads(metrics.read_text(encoding="utf-8"))
    config = read_config(run / "config.conf")
    archive = ROOT / config["Data"]["graph_signal_matrix_filename"]
    test = load_split(archive, config, "test")
    if not 0 <= args.window < len(test) or not 0 <= args.node < manifest["node_count"]:
        parser.error("窗口或节点编号越界。")
    with (run / "best.pt").open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != manifest["checkpoint_sha256"]:
        parser.error("权重与运行记录不匹配。")
    history, horizon, minutes = (manifest[key] for key in ("history", "horizon", "minutes"))
    times = replay_clock(archive.with_name("JiNan.npz"), test, [args.window], history, horizon, minutes)
    labels = [stamp[11:16] for stamp in times.get(args.window, [])[history:]]
    if not labels:
        labels = [f"+{(step + 1) * minutes}m" for step in range(horizon)]
    past, truth, calendar = test[args.window]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Forecaster.from_run(run, device)
    trace = [run.name, digest, f"{device} epoch={manifest['best_epoch']} mean={model.mean} std={model.std}",
             str(times.get(args.window)), str(calendar.tolist())]
    arrays, forecast = capture_attention(model, past, calendar, args.node, trace)
    for label, tensor in zip(("history", "truth", "forecast"), (past, truth, forecast)):
        arrays[label] = tensor[:, args.node, 0].cpu().numpy()
        trace.append(f"{label} {arrays[label].round(2)}")
    output = run / "lesson"
    output.mkdir(exist_ok=True)
    np.savez(output / "weights.npz", **arrays)
    mode = "preview" if manifest["preview"] else "full"
    title = f"JiNan   /   test {args.window}   /   node {args.node}   /   {mode}"
    plot_heads(arrays, labels, title, output, trace)
    (output / "trace.txt").write_text("\n".join(trace), encoding="utf-8")
    print("\n".join(trace))
    print(output)


if __name__ == "__main__":
    main()
