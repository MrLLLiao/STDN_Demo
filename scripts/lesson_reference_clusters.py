"""按三个解码器参考向量的消融响应聚类 406 个节点，并与注意力对照。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stdn_demo import RUNS, run_file

SLOTS = [1, 2, 3]
NAMES = {1: "I1-dominant", 2: "I2-dominant", 3: "I3-dominant"}


def verify(run):
    """确认权重、配对窗口与运行记录出自同一次评估。"""
    with (run / "best.pt").open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    paired = np.load(run / "heads/paired.npz")
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    if digest != paired["sha256"].item() or digest != metrics["checkpoint_sha256"]:
        raise ValueError("权重与上一课不匹配")
    return paired, digest


def load(run, paired):
    """返回消融响应、注意力份额与节点背景量。"""
    nodes = pd.read_csv(run / "ablation/overall_nodes.csv")
    delta = nodes.pivot(index="node", columns="removed", values="delta")[SLOTS]
    magnitude = nodes.pivot(index="node", columns="removed", values="magnitude")[SLOTS]
    mae0 = nodes[nodes.removed == 1].set_index("node").mae0
    share = magnitude.div(magnitude.sum(axis=1), axis=0)
    relative = delta.div(mae0, axis=0)

    slots = pd.read_csv(run / "heads/slots.csv")
    attention = slots.groupby("node")[["I1", "I2", "I3"]].mean()
    attention.columns = SLOTS
    attention = attention.div(attention.sum(axis=1), axis=0)
    flow = slots.groupby("node").past_mean.mean()
    if not (share.index.equals(attention.index) and share.index.equals(relative.index)):
        raise ValueError("节点索引不一致")
    if len(paired["windows"].ravel()) != len(paired["dates"]) * len(paired["hours"]):
        raise ValueError("消融窗口与注意力窗口不一致")
    return share, relative, mae0, magnitude, attention, flow


def compositional(values):
    """中心化对数比，去掉单纯形约束后再做标准化。"""
    logged = np.log(np.clip(np.asarray(values, float), 1e-9, None))
    centered = logged - logged.mean(axis=1, keepdims=True)
    return StandardScaler().fit_transform(centered)


def select_k(features):
    """并列报告轮廓系数、GMM 的 BIC 与自助重采样的标签一致性。"""
    rows = []
    rng = np.random.default_rng(0)
    for k in range(2, 8):
        labels = KMeans(k, n_init=50, random_state=0).fit_predict(features)
        scores = []
        for seed in range(20):
            index = rng.integers(0, len(features), len(features))
            again = KMeans(k, n_init=20, random_state=seed).fit_predict(features[index])
            scores.append(adjusted_rand_score(labels[index], again))
        rows.append(
            dict(
                k=k,
                silhouette=silhouette_score(features, labels),
                bootstrap_ari=float(np.mean(scores)),
                smallest=int(np.bincount(labels).min()),
            )
        )
    bics = []
    for k in range(1, 7):
        model = GaussianMixture(k, covariance_type="full", n_init=10, random_state=0)
        bics.append(dict(k=k, bic=float(model.fit(features).bic(features))))
    return pd.DataFrame(rows), pd.DataFrame(bics)


def cluster(features, share, k=3):
    """聚类后按平均主导槽位重编号，保证标签含义与图例一致。"""
    raw = KMeans(k, n_init=50, random_state=0).fit_predict(features)
    dominant = {c: int(share[raw == c].mean().idxmax()) for c in range(k)}
    order = sorted(range(k), key=lambda c: dominant[c])
    mapping = {c: i for i, c in enumerate(order)}
    labels = np.array([mapping[c] for c in raw])
    names = {i: NAMES[dominant[c]] for c, i in mapping.items()}
    return labels, names


def associations(share, attention, relative):
    """逐槽相关、整体 RV 与主导槽一致率，附置换检验。"""
    left, right = compositional(attention), compositional(share)
    slots = []
    for slot in SLOTS:
        slots.append(
            dict(
                slot=f"I{slot}",
                spearman=spearmanr(attention[slot], share[slot]).statistic,
                pearson=pearsonr(attention[slot], share[slot])[0],
                clr_spearman=spearmanr(left[:, slot - 1], right[:, slot - 1]).statistic,
                clr_pearson=pearsonr(left[:, slot - 1], right[:, slot - 1])[0],
                spearman_vs_delta=spearmanr(share[slot], relative[slot]).statistic,
            )
        )
    rv = _rv(left, right)
    agreement = float((attention.values.argmax(1) == share.values.argmax(1)).mean())
    rng = np.random.default_rng(1)
    null_rv, null_agree = [], []
    for _ in range(5000):
        shuffled = rng.permutation(len(share))
        null_rv.append(_rv(left, right[shuffled]))
        null_agree.append(
            float(
                (attention.values.argmax(1) == share.values[shuffled].argmax(1)).mean()
            )
        )
    return (
        pd.DataFrame(slots),
        dict(
            rv=rv,
            rv_pvalue=float((np.array(null_rv) >= rv).mean()),
            dominant_agreement=agreement,
            dominant_pvalue=float((np.array(null_agree) >= agreement).mean()),
            chance=1 / 3,
        ),
    )


def _rv(left, right):
    left = left - left.mean(0)
    right = right - right.mean(0)
    xx, yy = left.T @ left, right.T @ right
    xy = left.T @ right
    return float(
        np.trace(xy.T @ xy) / np.sqrt(np.trace(xx.T @ xx) * np.trace(yy.T @ yy))
    )


def heads(run, share):
    """逐头检查，避免 8 头平均掩盖方向相反的读出。"""
    slots = pd.read_csv(run / "heads/slots.csv")
    rows = []
    for head in sorted(slots["head"].unique()):
        block = slots[slots["head"] == head].groupby("node")[["I1", "I2", "I3"]].mean()
        block = block.div(block.sum(axis=1), axis=0)
        row = {"head": int(head)}
        for slot in SLOTS:
            row[f"I{slot}"] = spearmanr(block[f"I{slot}"], share[slot]).statistic
        rows.append(row)
    return pd.DataFrame(rows)


def ranking(share, attention, relative):
    """在同一节点内部比较三个槽位的排序，排除节点整体敏感度的干扰。"""
    attention = attention.copy()
    attention.columns = SLOTS
    rank_attention = attention.rank(axis=1)
    rank_share = share.rank(axis=1)
    per_slot = [
        spearmanr(rank_attention[slot], rank_share[slot]).statistic for slot in SLOTS
    ]
    return dict(
        within_node_spearman=per_slot,
        within_node_spearman_mean=float(np.mean(per_slot)),
        dominant_match=float(
            (rank_attention.values.argmax(1) == rank_share.values.argmax(1)).mean()
        ),
        least_match=float(
            (rank_attention.values.argmin(1) == rank_share.values.argmin(1)).mean()
        ),
        dominant_vs_harm=float(
            (rank_attention.values.argmax(1) == relative.values.argmax(1)).mean()
        ),
        least_vs_relief=float(
            (rank_attention.values.argmin(1) == relative.values.argmin(1)).mean()
        ),
        chance=1 / 3,
    )


def position_profile(paired):
    """三个参考向量在 12 个解码位置上的注意力剖面，检验是否按位置分工。"""
    per_node = paired["mab0"].mean(axis=(0, 1, 2))
    weights = per_node.mean(axis=0)
    peak = per_node[:, :, -1]
    peak_share = (peak / peak.sum(axis=1, keepdims=True)).mean(axis=0)
    cosine = []
    for node in range(per_node.shape[0]):
        unit = per_node[node] / np.linalg.norm(per_node[node], axis=1, keepdims=True)
        cosine.append(
            [float(unit[0] @ unit[1]), float(unit[0] @ unit[2]), float(unit[1] @ unit[2])]
        )
    cosine = np.array(cosine).mean(axis=0)
    return (
        pd.DataFrame(
            weights,
            index=[f"I{slot}" for slot in SLOTS],
            columns=[f"pos{step + 1}" for step in range(weights.shape[-1])],
        ),
        dict(
            peak_position=(weights.argmax(axis=1) + 1).tolist(),
            peak_mass=weights.max(axis=1).tolist(),
            peak_share={
                f"I{slot}": float(peak_share[slot - 1]) for slot in SLOTS
            },
            profile_cosine={
                "I1-I2": float(cosine[0]),
                "I1-I3": float(cosine[1]),
                "I2-I3": float(cosine[2]),
            },
        ),
    )


def node_profile(node, run, share, relative, mae0, attention, flow, labels, names):
    """单个节点的份额、排名、邻域与逐窗口稳定性。"""
    steps = pd.read_csv(run / "ablation/steps.csv.gz")
    own = steps[steps.node == node]
    per_window = own.groupby(["window", "removed"]).magnitude.sum().unstack()[SLOTS]
    per_window = per_window.div(per_window.sum(axis=1), axis=0)
    per_day = own.groupby(["date", "removed"]).magnitude.mean().unstack()[SLOTS]
    per_day = per_day.div(per_day.sum(axis=1), axis=0)
    rng = np.random.default_rng(2)
    draws = []
    for _ in range(2000):
        pick = rng.integers(0, len(per_window), len(per_window))
        draws.append(per_window.values[pick].mean(0))
    draws = np.array(draws)
    profile = dict(
        node=int(node),
        cluster=int(labels[node]),
        cluster_name=names[int(labels[node])],
        ablation_share={f"I{s}": float(share.loc[node, s]) for s in SLOTS},
        ablation_share_ci={
            f"I{s}": [float(np.percentile(draws[:, i], 2.5)),
                      float(np.percentile(draws[:, i], 97.5))]
            for i, s in enumerate(SLOTS)
        },
        attention_share={f"I{s}": float(attention.loc[node, s]) for s in SLOTS},
        relative_delta={f"I{s}": float(relative.loc[node, s]) for s in SLOTS},
        mae0=float(mae0[node]),
        past_mean=float(flow[node]),
        rank_i2_low=int((share[2] < share.loc[node, 2]).sum()) + 1,
        rank_i3_high=int((share[3] > share.loc[node, 3]).sum()) + 1,
        rank_attention_margin=int(
            (np.ptp(attention.values, axis=1) > np.ptp(attention.loc[node].values)).sum()
        ) + 1,
        attention_margin=float(np.ptp(attention.loc[node].values)),
        per_day_dominant=per_day.idxmax(axis=1).to_dict(),
    )
    return profile, per_window, per_day


def neighbors(node, features, share, labels, names, count=5):
    distance = np.linalg.norm(features - features[node], axis=1)
    nearest = np.argsort(distance)[1 : count + 1]
    return [
        dict(
            node=int(i),
            distance=float(distance[i]),
            cluster=int(labels[i]),
            cluster_name=names[int(labels[i])],
            share={f"I{s}": float(share.loc[i, s]) for s in SLOTS},
        )
        for i in nearest
    ]


def robustness(node, features, share):
    """检查聚类数变化与节点重采样下该节点的主导槽位是否稳定。"""
    rows = []
    for k in range(2, 8):
        labels = KMeans(k, n_init=50, random_state=0).fit_predict(features)
        means = {c: share[labels == c].mean() for c in range(k)}
        own = means[labels[node]]
        rows.append(
            dict(
                k=k,
                node_cluster_size=int((labels == labels[node]).sum()),
                dominant_slot=int(own.idxmax()),
                cluster_mean=own.round(3).tolist(),
            )
        )
    rng = np.random.default_rng(3)
    draws = []
    for seed in range(400):
        index = rng.integers(0, len(share), len(share))
        if node not in index:
            continue
        labels = KMeans(3, n_init=20, random_state=seed).fit_predict(features[index])
        sampled = share.iloc[index]
        means = {c: sampled[labels == c].mean() for c in range(3)}
        position = int(np.where(index == node)[0][0])
        draws.append(int(means[labels[position]].idxmax()))
    counts = pd.Series(draws).value_counts(normalize=True).sort_index()
    return pd.DataFrame(rows), {
        f"I{slot}": float(counts.get(slot, 0.0)) for slot in SLOTS
    }, len(draws)


def plot(output, features, labels, names, share, attention, node, profile):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    projected = PCA(2, random_state=0).fit_transform(features)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for value in sorted(names):
        mask = labels == value
        axes[0].scatter(
            projected[mask, 0], projected[mask, 1], s=14, alpha=0.75,
            label=f"{names[value]} (n={mask.sum()})",
        )
    axes[0].scatter(*projected[node], s=170, marker="*", color="crimson",
                    edgecolor="black", linewidth=0.6, zorder=5, label=f"node {node}")
    axes[0].annotate(str(node), projected[node], textcoords="offset points",
                     xytext=(6, 6), color="crimson", fontsize=9)
    axes[0].set(xlabel="CLR PC1", ylabel="CLR PC2",
                title="Clusters from three-slot ablation share")
    axes[0].legend(fontsize=7, frameon=False)
    axes[0].grid(alpha=0.2)

    index = np.arange(3)
    width = 0.27
    cluster_mean = share[labels == labels[node]].mean()
    axes[1].bar(index - width, share.loc[node], width, label=f"node {node} ablation",
                color="#c44e52")
    axes[1].bar(index, cluster_mean, width, label="cluster mean ablation",
                color="#c44e52", alpha=0.4)
    axes[1].bar(index + width, attention.loc[node], width, label=f"node {node} attention",
                color="#4c72b0")
    axes[1].axhline(1 / 3, color="black", linestyle="--", linewidth=0.9,
                    label="uniform 1/3")
    axes[1].set(xticks=index, xlabel="reference slot", ylabel="share",
                ylim=(0, 0.62), title=f"node {node}: {profile['cluster_name']}")
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].grid(axis="y", alpha=0.2)
    figure.savefig(output / "clusters.png", dpi=160)
    plt.close(figure)
    return projected


def main(run):
    paired, digest = verify(run)
    share, relative, mae0, magnitude, attention, flow = load(run, paired)
    features = compositional(share)
    selection, bics = select_k(features)
    labels, names = cluster(features, share)
    slots, association = associations(share, attention, relative)
    per_head = heads(run, share)
    order = ranking(share, attention, relative)
    profile_table, position = position_profile(paired)
    profile, per_window, per_day = node_profile(
        397, run, share, relative, mae0, attention, flow, labels, names
    )
    nearest = neighbors(397, features, share, labels, names)
    sensitivity, bootstrap, draws = robustness(397, features, share)

    output = run / "lesson/clusters"
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        {
            "cluster": labels,
            "cluster_name": [names[c] for c in labels],
            **{f"share_i{s}": share[s] for s in SLOTS},
            **{f"delta_i{s}": relative[s] for s in SLOTS},
            **{f"att_i{s}": attention[s] for s in SLOTS},
            "total_magnitude": magnitude.sum(axis=1),
            "mae0": mae0,
            "past_mean": flow,
        }
    )
    table.index.name = "node"
    table.to_csv(output / "nodes.csv")
    summary = table.groupby(["cluster", "cluster_name"]).agg(
        nodes=("cluster", "size"),
        share_i1=("share_i1", "mean"),
        share_i2=("share_i2", "mean"),
        share_i3=("share_i3", "mean"),
        delta_i1=("delta_i1", "mean"),
        delta_i2=("delta_i2", "mean"),
        delta_i3=("delta_i3", "mean"),
        attention_i1=("att_i1", "mean"),
        attention_i2=("att_i2", "mean"),
        attention_i3=("att_i3", "mean"),
        total_magnitude=("total_magnitude", "mean"),
        mae0=("mae0", "mean"),
        past_mean=("past_mean", "mean"),
    )
    summary["silhouette"] = [
        float(silhouette_samples(features, labels)[labels == c].mean())
        for c in summary.index.get_level_values(0)
    ]
    summary.to_csv(output / "clusters.csv")
    selection.to_csv(output / "k_selection.csv", index=False)
    bics.to_csv(output / "bic.csv", index=False)
    slots.to_csv(output / "association.csv", index=False)
    per_head.to_csv(output / "association_by_head.csv", index=False)
    profile_table.round(4).to_csv(output / "position_profile.csv")
    sensitivity.to_csv(output / "cluster_count_sensitivity.csv", index=False)
    per_window.to_csv(output / "node397_windows.csv")
    per_day.to_csv(output / "node397_days.csv")
    projected = plot(output, features, labels, names, share, attention, 397, profile)
    report = dict(
        run=run.name,
        checkpoint_sha256=digest,
        windows=int(paired["windows"].size),
        dates=list(paired["dates"]),
        association=association,
        ranking=order,
        position=position,
        node397_cluster_bootstrap=bootstrap,
        node397_bootstrap_draws=draws,
        node397=profile,
        node397_neighbors=nearest,
        pca_explained=PCA(2, random_state=0).fit(features).explained_variance_ratio_.tolist(),
    )
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf8"
    )

    print(summary.round(3).to_string())
    print(selection.round(3).to_string(index=False))
    print(bics.round(1).to_string(index=False))
    print(slots.round(3).to_string(index=False))
    print(per_head.round(3).to_string(index=False))
    print("within-node ranking:", json.dumps(order, indent=2))
    print(profile_table.round(3).to_string())
    print("position:", json.dumps(position, indent=2))
    print(sensitivity.to_string(index=False))
    print("node 397 dominant slot under node bootstrap:", bootstrap)
    print(json.dumps(association, indent=2))
    print(json.dumps(profile, indent=2, default=str))
    print(json.dumps(nearest, indent=2))
    print(projected[397].round(3))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    args = parser.parse_args()
    try:
        path = run_file(RUNS, "heads/slots.csv", args.run)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    main(path.parents[1])
