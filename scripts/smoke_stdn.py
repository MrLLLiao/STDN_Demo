"""用 JiNan 每个时间划分的两个窗口验证上游单卡训练入口。"""

import configparser
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    upstream = root / "third_party" / "STDN"
    data_root = root / "artifacts" / "data" / "JiNan"
    samples = data_root / "samples_12_12_5.npz"
    edges = data_root / "JiNan.csv"
    if not samples.is_file() or not edges.is_file():
        raise SystemExit("缺少 JiNan 样本或路网，请先按 AGENTS.md 准备数据。")

    smoke_root = root / "artifacts" / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="jinan-", dir=smoke_root))
    sample_subset = run_dir / "samples.npz"
    keys = [f"{split}{suffix}" for split in ("train", "val", "test") for suffix in ("_x", "TE", "_target")]
    with np.load(samples, allow_pickle=False) as archive:
        subset = {key: archive[key][:2].copy() for key in keys}
    if any(array.shape[0] != 2 or not np.isfinite(array).all() for array in subset.values()):
        raise SystemExit("JiNan 小样本数量不足，或含有非有限值。")
    np.savez_compressed(sample_subset, **subset)

    config = configparser.ConfigParser(interpolation=None)
    with (upstream / "conf" / "JiNan_1dim_12.conf").open(encoding="utf-8") as source:
        config.read_file(source)
    config["Data"].update(
        graph_signal_matrix_filename=str(sample_subset), distance_csv_path=str(edges)
    )
    config["Training"].update(gpu="1", ctx="0", batch_size="2", epochs="1", patience="1")
    config_path = run_dir / "smoke.conf"
    with config_path.open("w", encoding="utf-8") as destination:
        config.write(destination)

    log_path = run_dir / "train.log"
    print(f"冒烟测试日志 {log_path}", flush=True)
    with log_path.open("wb") as log:
        result = subprocess.run(
            [sys.executable, "-B", str(upstream / "train.py"), "--config", str(config_path)],
            cwd=run_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    output = log_path.read_bytes()
    status_lines = b"\n".join(
        line for line in output.splitlines() if line.startswith((b"train loss:", b"average:"))
    )
    if (
        result.returncode
        or b"CUDA: True 0" not in output
        or b"train loss:" not in status_lines
        or b"average:" not in status_lines
        or re.search(rb"\b(?:nan|inf)\b", status_lines, re.IGNORECASE)
    ):
        raise SystemExit(f"JiNan 单卡冒烟测试失败，请查看 {log_path}")
    print("JiNan 单卡冒烟测试通过。")


if __name__ == "__main__":
    main()
