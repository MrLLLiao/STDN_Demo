"""离线回放的文件接口，仅依赖 Python 标准库。"""

import json
import math

from . import REPLAYS, run_file

SCHEMA_VERSION = 1


def replay_path(run_id=None):
    return run_file(REPLAYS, "replay.json", run_id)


def validate_replay(bundle, run_id):
    manifest = bundle["manifest"]
    if manifest["schema_version"] != SCHEMA_VERSION or manifest["run_id"] != run_id:
        raise ValueError("回放版本或运行编号不匹配。")
    nodes, history, horizon = (manifest[key] for key in ("node_count", "history", "horizon"))
    if min(nodes, history, horizon, manifest["minutes"]) < 1 or not bundle["windows"]:
        raise ValueError("回放为空或维度无效。")
    if bundle["node_ids"] != list(range(nodes)) or len(bundle["positions"]) != nodes:
        raise ValueError("节点顺序或布局不匹配。")
    for point in bundle["positions"]:
        if len(point) != 2 or not all(map(math.isfinite, point)):
            raise ValueError("无效的节点坐标。")
    for source, target in bundle["edges"]:
        if not all(type(node) is int and 0 <= node < nodes for node in (source, target)):
            raise ValueError("路网引用了无效节点。")
    for name in ("STDN", "Persistence"):
        if len(manifest["metrics"][name]["by_horizon"]) != horizon:
            raise ValueError(f"{name} 逐步指标不完整。")
    for window in bundle["windows"]:
        if not 0 <= window["index"] < manifest["test_windows"]:
            raise ValueError("测试窗口编号越界。")
        if window["times"] is not None and len(window["times"]) != history + horizon:
            raise ValueError("时间轴长度不匹配。")
        for key in ("history", "actual", "stdn", "persistence"):
            rows = window[key]
            if len(rows) != (history if key == "history" else horizon) or any(
                len(row) != nodes or not all(map(math.isfinite, row)) for row in rows
            ):
                raise ValueError(f"窗口 {window['index']} 中的 {key} 形状或数值无效。")
        if any(row != window["history"][-1] for row in window["persistence"]):
            raise ValueError("持平基线与最后一条观测不一致。")


def load_replay(path):
    bundle = json.loads(path.read_text(encoding="utf-8"))
    try:
        validate_replay(bundle, path.parent.name)
    except (TypeError, KeyError) as error:
        raise ValueError(f"回放字段无效 {error}") from error
    return bundle
