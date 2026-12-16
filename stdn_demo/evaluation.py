"""全测试集评估。仅保留指定窗口的原量纲序列供回放。"""

import numpy as np
import torch
from torch.utils.data import DataLoader


def metrics(total, count, nonzero):
    absolute, squared, percentage = total

    def row(abs_sum, square_sum, pct_sum, size, valid):
        return {
            "mae": float(abs_sum / size),
            "rmse": float(np.sqrt(square_sum / size)),
            "mape_pct": float(100 * pct_sum / valid) if valid else None,
        }

    steps = [row(absolute[index], squared[index], percentage[index], count, valid)
             for index, valid in enumerate(nonzero)]
    result = row(absolute.sum(), squared.sum(), percentage.sum(), count * len(steps), nonzero.sum())
    result["mean_horizon_rmse"] = float(np.mean([step["rmse"] for step in steps]))
    result["by_horizon"] = steps
    return result


@torch.inference_mode()
def evaluate(predict, test, batch_size, indices):
    horizon, nodes = test[0][1].shape[:2]
    wanted = set(indices)
    selected = {}
    offset = 0
    for history, target, calendar in DataLoader(test, batch_size=batch_size):
        forecast = predict(history, calendar)
        device = forecast.device
        if offset == 0:
            sums = torch.zeros((2, 3, horizon), dtype=torch.float64, device=device)
            nonzero = torch.zeros(horizon, dtype=torch.int64, device=device)
        truth = target.to(device)
        baseline = history[:, -1:].expand_as(target)
        mask = truth != 0
        denominator = torch.where(mask, truth.abs(), 1)
        nonzero += mask.sum((0, 2, 3))
        for totals, prediction in zip(sums, (forecast, baseline.to(device))):
            error = (prediction - truth).double()
            totals[0] += error.abs().sum((0, 2, 3))
            totals[1] += error.square().sum((0, 2, 3))
            totals[2] += torch.where(mask, error.abs() / denominator, 0).sum((0, 2, 3))
        for local in range(len(history)):
            index = offset + local
            if index in wanted:
                selected[index] = {
                    "history": history[local, ..., 0].clone(),
                    "actual": target[local, ..., 0].clone(),
                    "stdn": forecast[local, ..., 0].cpu().clone(),
                    "persistence": baseline[local, ..., 0].clone(),
                }
        offset += len(history)
    if offset != len(test) or list(selected) != indices:
        raise ValueError("测试集或回放窗口不完整。")
    results = {name: metrics(total, offset * nodes, nonzero.cpu().numpy())
               for name, total in zip(("STDN", "Persistence"), sums.cpu().numpy())}
    return results, selected
