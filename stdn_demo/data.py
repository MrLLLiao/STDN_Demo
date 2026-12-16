"""JiNan 配置、时间划分与回放时钟。"""

from configparser import ConfigParser

import numpy as np
import torch
from torch.utils.data import TensorDataset


def read_config(path):
    config = ConfigParser(interpolation=None)
    with path.open(encoding="utf-8-sig") as source:
        config.read_file(source)
    data, train = config["Data"], config["Training"]
    if (data["dataset_name"] != "JiNan" or train.getint("num_his") != train.getint("num_pred")
            or train.getint("in_channels") != 1 or train.getint("out_channels") != 1):
        raise ValueError("仅支持历史与预测等长的 JiNan 单通道配置。")
    minutes = data.getint("time_slice_size")
    if minutes < 1 or 1440 % minutes or data.getint("num_of_vertices") < 1:
        raise ValueError("请检查节点数和采样间隔。")
    for key in ("num_his", "batch_size", "epochs", "patience", "decay_epoch"):
        if train.getint(key) < 1:
            raise ValueError(f"{key} 必须为正整数。")
    return config


def load_split(archive, config, split):
    data, train = config["Data"], config["Training"]
    nodes = data.getint("num_of_vertices")
    slots = 1440 // data.getint("time_slice_size")
    history, horizon = train.getint("num_his"), train.getint("num_pred")
    with np.load(archive, allow_pickle=False) as arrays:
        past, target, calendar = (arrays[split + key] for key in ("_x", "_target", "TE"))
    count = len(past)
    if not (
        count > 0
        and past.shape == (count, history, nodes, 1)
        and target.shape == (count, horizon, nodes, 1)
        and calendar.shape == (count, history + horizon, 2)
        and all(np.isfinite(array).all() for array in (past, target, calendar))
        and np.issubdtype(calendar.dtype, np.integer)
        and np.all((0 <= calendar[..., 0]) & (calendar[..., 0] < 7))
        and np.all((0 <= calendar[..., 1]) & (calendar[..., 1] < slots))
    ):
        raise ValueError(f"{split} 数据异常，请检查形状、有限值和日历索引。")
    return TensorDataset(
        torch.as_tensor(past, dtype=torch.float32),
        torch.as_tensor(target, dtype=torch.float32),
        torch.as_tensor(calendar, dtype=torch.long),
    )


def training_stats(train):
    history = train.tensors[0]
    mean, std = history.mean().item(), history.std().item()
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("训练集标准化参数无效。")
    return mean, std


def replay_clock(path, test, indices, history, horizon, minutes):
    """原始流量、日历和步长均匹配时才提供绝对时间。"""
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        raw = data["data"]
    start = int(0.6 * len(raw)) + int(0.2 * len(raw))
    if len(raw) - start - history - horizon + 1 != len(test):
        return {}
    times = {}
    for index in indices:
        past, target, calendar = (tensor.numpy() for tensor in test[index])
        rows = raw[start + index:start + index + history + horizon]
        epoch = rows[:, 0, -1]
        if not (
            np.array_equal(past[..., 0], rows[:history, :, 0].astype(past.dtype))
            and np.array_equal(target[..., 0], rows[history:, :, 0].astype(target.dtype))
            and np.all(np.isfinite(epoch))
            and np.all(np.diff(epoch) == minutes * 60)
            and np.all(epoch == np.rint(epoch))
        ):
            return {}
        slots = epoch.astype(np.int64) // (minutes * 60)
        per_day = 1440 // minutes
        if not np.array_equal(calendar, np.stack([(slots // per_day + 3) % 7, slots % per_day], axis=1)):
            return {}
        times[index] = [str(np.datetime64(int(stamp), "s")).replace("T", " ") for stamp in epoch]
    return times
