"""组装离线回放，模型与界面只通过版本化数据交换。"""

import json

import networkx as nx
import numpy as np

from . import REPLAYS
from .replay import validate_replay


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                         encoding="utf-8")
    temporary.replace(path)


def draw_layout(adjacency, seed):
    graph = nx.from_numpy_array(np.maximum(adjacency, adjacency.T))
    groups = sorted(nx.connected_components(graph), key=lambda nodes: (-len(nodes), min(nodes)))
    sizes = [int(np.sqrt(len(group))) + 2 for group in groups]
    width = 2 * int(np.ceil(np.sqrt(sum(side ** 2 for side in sizes))))
    grid = np.zeros((width, width), dtype=bool)
    coordinates = np.zeros((len(adjacency), 2))
    for component, side in zip(groups, sizes):
        free = next(((row, col) for row in range(width - side + 1) for col in range(width - side + 1)
                     if not grid[row:row + side, col:col + side].any()), None)
        if free is None:
            raise RuntimeError("拓扑图布局空间不足。")
        row, col = free
        grid[row:row + side, col:col + side] = True
        local = nx.spring_layout(graph.subgraph(sorted(component)), seed=seed, iterations=100)
        for node, point in local.items():
            coordinates[node] = np.array([col + side / 2, row + side / 2]) + point * (side / 2 - 0.38)
    return coordinates.round(4).tolist()


def export_replay(manifest, adjacency, selected, clock):
    local_fields = {"command", "project_status", "upstream_status", "source_hashes"}
    manifest = {key: value for key, value in manifest.items() if key not in local_fields}
    windows = []
    for index, series in selected.items():
        values = {key: tensor.numpy().round(3).tolist() for key, tensor in series.items()}
        windows.append({"index": index, "times": clock.get(index), **values})
    bundle = {
        "manifest": manifest,
        "node_ids": list(range(manifest["node_count"])),
        "positions": draw_layout(adjacency, manifest["seed"]),
        "edges": np.argwhere(np.triu(np.maximum(adjacency, adjacency.T), 1) > 0).tolist(),
        "windows": windows,
    }
    validate_replay(bundle, manifest["run_id"])
    destination = REPLAYS / manifest["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "manifest.json", manifest)
    write_json(destination / "replay.json", bundle)
    return destination
