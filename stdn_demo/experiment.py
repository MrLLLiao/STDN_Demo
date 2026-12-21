"""协调单次实验、运行记录与回放导出。"""

import hashlib
import os
import random
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from . import ROOT, RUNS, UPSTREAM
from .data import load_split, read_config, replay_clock, training_stats
from .evaluation import evaluate
from .export import export_replay, write_json
from .replay import SCHEMA_VERSION
from .training import fit, preview_subset
from .upstream import Forecaster, load_graph

SEED = 42


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def provenance():
    def git(directory, *args):
        return subprocess.check_output(["git", *args], cwd=directory, text=True, encoding="utf-8").strip()

    try:
        project_commit = git(ROOT, "rev-parse", "--verify", "--quiet", "HEAD")
    except subprocess.CalledProcessError as error:
        if error.returncode != 1:
            raise
        project_commit = None
    packages = ("torch", "torch-geometric", "numpy", "scipy", "scikit-learn", "pandas", "networkx")
    return {
        "project_commit": project_commit,
        "project_status": git(ROOT, "status", "--short"),
        "upstream_commit": git(UPSTREAM, "rev-parse", "HEAD"),
        "upstream_status": git(UPSTREAM, "status", "--porcelain"),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "dependencies": {package: version(package) for package in packages},
        "command": sys.orig_argv,
    }


def run(config_path, device_name, preview, windows):
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    rank = torch.distributed.get_rank() if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if distributed else device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA 不可用，请检查 llm313 或指定 --device cpu。")
        torch.cuda.set_device(device)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    config = read_config(config_path)
    data, settings = config["Data"], config["Training"]
    settings.update(gpu=str(int(device.type == "cuda")), ctx="0")
    if preview:
        settings["epochs"] = str(min(settings.getint("epochs"), 3))
    archive, edges = (ROOT / data[key] for key in ("graph_signal_matrix_filename", "distance_csv_path"))
    raw = archive.with_name("JiNan.npz")
    history, horizon = settings.getint("num_his"), settings.getint("num_pred")
    minutes = data.getint("time_slice_size")
    if rank == 0:
        print(f"JiNan | {device} | torch {torch.__version__} | DDP={distributed} | world={torch.distributed.get_world_size() if distributed else 1} | preview={preview}", flush=True)
    train = load_split(archive, config, "train")
    validation = load_split(archive, config, "val")
    mean, std = training_stats(train)
    if preview:
        train = preview_subset(train, 512)
        validation = preview_subset(validation, 128)
    adjacency, positions = load_graph(config, device)
    model = Forecaster(config, positions, mean, std)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"jinan-{'preview' if preview else 'full'}-{stamp}-{uuid.uuid4().hex[:6]}" if rank == 0 else ""
    if distributed:
        payload = [run_id]
        torch.distributed.broadcast_object_list(payload, src=0)
        run_id = payload[0]
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        with (run_dir / "config.conf").open("w", encoding="utf-8") as destination:
            config.write(destination)
    if distributed:
        torch.distributed.barrier()
    sources = [
        archive, edges, run_dir / "config.conf", ROOT / "scripts/export_demo.py",
        *sorted(Path(__file__).parent.glob("*.py")),
        *(UPSTREAM / name for name in ("model.py", "utils.py", "metrics.py")),
    ]
    if raw.is_file():
        sources.append(raw)
    manifest = {
        **provenance(),
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "dataset": data["dataset_name"], "preview": preview,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "seed": SEED, "history": history, "horizon": horizon, "minutes": minutes,
        "node_count": data.getint("num_of_vertices"), "unit": "raw dataset flow values",
        "train_windows_used": len(train), "val_windows_used": len(validation),
        "normalization": {"mean": mean, "std": std, "source": "train_x"},
        "source_hashes": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): sha(path)
                          for path in sources},
    }
    if rank == 0:
        write_json(run_dir / "run.json", manifest)

    def log(message):
        if rank != 0:
            return
        print(message, flush=True)
        with (run_dir / "train.log").open("a", encoding="utf-8") as output:
            output.write(message + "\n")

    log(f"Run: {run_id}")
    checkpoint = run_dir / "best.pt"
    best_epoch, best = fit(model, train, validation, settings, checkpoint, SEED, log)
    del model, train, validation
    if distributed:
        torch.distributed.barrier()
    if rank != 0:
        torch.distributed.destroy_process_group()
        return None
    predictor = Forecaster.from_run(run_dir, device)
    test = load_split(archive, config, "test")
    indices = np.linspace(0, len(test) - 1, min(windows, len(test)), dtype=int).tolist()
    times = replay_clock(raw, test, indices, history, horizon, minutes)
    results, selected = evaluate(predictor.predict, test, settings.getint("batch_size"), indices)
    manifest.update(
        checkpoint_sha256=sha(checkpoint), best_epoch=best_epoch, best_val_mae=best,
        test_windows=len(test), metrics=results,
        clock="verified raw dataset clock; timezone unverified" if times else "relative only",
    )
    write_json(run_dir / "metrics.json", manifest)
    destination = export_replay(manifest, adjacency, selected, times)
    log(f"Test STDN MAE {results['STDN']['mae']:.4f} | persistence MAE {results['Persistence']['mae']:.4f}")
    log(f"Replay: {destination}")
    if distributed:
        torch.distributed.destroy_process_group()
    return destination
