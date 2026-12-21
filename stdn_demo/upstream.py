"""隔离官方 STDN 的脚本式导入和模块级设备状态。"""

import sys
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import torch

from . import ROOT, UPSTREAM
from .data import read_config

DYNAMIC_PARAMETERS = ("nodevec_p1", "nodevec_p2", "nodevec_p3", "nodevec_pk")

if not all((UPSTREAM / name).is_file() for name in ("metrics.py", "model.py", "utils.py")):
    raise ImportError("缺少官方 STDN 源码，请执行 git submodule update --init --recursive")


def _graph_utils():
    """仅在导入 utils 时满足上游的 from metrics import ...。"""
    from third_party.STDN import metrics

    missing = object()
    previous = sys.modules.get("metrics", missing)
    sys.modules["metrics"] = metrics
    try:
        from third_party.STDN import utils
        return utils
    finally:
        if previous is missing:
            del sys.modules["metrics"]
        else:
            sys.modules["metrics"] = previous


def load_graph(config, device):
    data = config["Data"]
    nodes = data.getint("num_of_vertices")
    utils = _graph_utils()
    adjacency, distances = utils.get_adj_from_csv(str(ROOT / data["distance_csv_path"]), nodes)
    if not np.isfinite(distances).all() or not adjacency.any():
        raise ValueError("JiNan 路网为空或距离无效。")
    with np.errstate(divide="ignore"):
        encoding = utils.cal_lape(adjacency.copy())
    positions = torch.as_tensor(encoding, dtype=torch.float32, device=device)
    if positions.shape != (nodes, 32) or not positions.isfinite().all():
        raise ValueError("拉普拉斯位置编码无效。")
    return adjacency, positions


def make_model(config, device):
    """每个实例独立加载 model.py，避免不同设备共享上游全局变量 device。"""
    spec = spec_from_file_location("third_party.STDN.model", UPSTREAM / "model.py")
    author = module_from_spec(spec)
    spec.loader.exec_module(author)
    author.device = torch.device("cpu")
    network = author.make_model(config, bn_decay=0.1).to(device)
    author.device = torch.device(device)
    if not set(DYNAMIC_PARAMETERS) <= dict(network.named_parameters()).keys():
        raise RuntimeError("STDN 动态图参数未完整注册。")
    return network


class Forecaster:
    """接收原始历史流量和日历，返回原量纲的批量预测。"""

    def __init__(self, config, positions, mean, std):
        self.network = make_model(config, positions.device)
        self.positions = positions
        self.mean = mean
        self.std = std
        self.mode = config["Training"]["mode"]

    def forward(self, history, calendar):
        inputs = (history.to(self.positions.device) - self.mean) / self.std
        mask = None if self.network.training else "test"
        output = self.network(inputs, calendar.cpu(), self.positions, self.mode, mask)
        network = self.network.module if isinstance(self.network, torch.nn.parallel.DistributedDataParallel) else self.network
        expected = (len(history), network.num_pred, network.num_of_vertices, 1)
        if output.shape != expected:
            raise ValueError(f"预测形状 {output.shape} 与预期 {expected} 不符。")
        return output * self.std + self.mean

    @torch.inference_mode()
    def predict(self, history, calendar):
        self.network.eval()
        prediction = self.forward(history, calendar)
        if not prediction.isfinite().all():
            raise FloatingPointError("预测包含非有限值。")
        return prediction

    @classmethod
    def from_run(cls, run_dir, device="cpu"):
        config = read_config(run_dir / "config.conf")
        checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        positions = checkpoint.get("positions")
        if positions is None:
            _, positions = load_graph(config, device)
        instance = cls(config, positions.to(device), checkpoint["mean"], checkpoint["std"])
        instance.network.load_state_dict(checkpoint["state_dict"])
        instance.network.eval()
        return instance
