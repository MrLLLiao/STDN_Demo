"""STDN 演示工程。读取回放无需安装训练依赖。"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "STDN"
RUNS = ROOT / "artifacts" / "runs"
REPLAYS = ROOT / "artifacts" / "demo"


def run_file(directory, filename, run_id=None):
    """选择指定运行或最近完成指定文件的运行，跳过未写完的目录。"""
    if run_id is not None:
        if not re.fullmatch(r"jinan-(preview|full)-\d{8}T\d{6}Z-[0-9a-f]{6}", run_id):
            raise ValueError("运行编号格式无效。")
        path = directory / run_id / filename
        if not path.is_file():
            raise FileNotFoundError(f"找不到运行文件 {path}")
        return path
    paths = directory.glob(f"jinan-*/{filename}")
    latest = max(paths, key=lambda path: path.stat().st_mtime_ns, default=None)
    if latest is None:
        raise FileNotFoundError(f"尚无 {filename}，请先运行 python -B scripts/export_demo.py --preview")
    return latest
