"""训练官方 STDN 并导出 JiNan 离线回放。"""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stdn_demo import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/JiNan_train.conf")
    parser.add_argument("--device", default="cuda:0", choices=["cuda:0", "cpu"])
    parser.add_argument("--preview", action="store_true", help="最多三轮子集训练，仅验证演示流程")
    parser.add_argument("--windows", type=int, default=15, help="均匀抽取的测试回放窗口数")
    args = parser.parse_args()
    if not 1 <= args.windows <= 96:
        parser.error("--windows 必须在 1 到 96 之间。")
    try:
        from stdn_demo.experiment import run
        run(args.config, args.device, args.preview, args.windows)
    except (ImportError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
