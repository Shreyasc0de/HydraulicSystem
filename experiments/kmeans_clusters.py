"""K-means: do the natural clusters in the sensor data line up with the fault levels?"""
NAME = "K-means clustering (unsupervised)"
DESCRIPTION = ("Groups the cycles by similarity without looking at the labels, then checks which "
               "fault's levels the clusters line up with (adjusted Rand index: 0 = no match, 1 = perfect).")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler


def run(ctx):
    df, feats = ctx["df"], ctx["features"]
    X = StandardScaler().fit_transform(df[feats])
    names = {"cooler_condition": "Cooler", "valve_condition": "Valve",
             "pump_leakage": "Pump leakage", "accumulator_pressure": "Accumulator"}
    rows = []
    for fault in ctx["labels"]:
        k = df[fault].nunique()
        clusters = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        rows.append({"fault": names[fault], "levels": k,
                     "adjusted_rand_index": round(adjusted_rand_score(df[fault], clusters), 3)})
    table = pd.DataFrame(rows).sort_values("adjusted_rand_index", ascending=False)

    clusters3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)
    pcs = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, colour_by, title in [(axes[0], clusters3, "K-means clusters (k = 3)"),
                                 (axes[1], df["cooler_condition"], "True cooler condition (%)")]:
        sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=colour_by, s=6, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("Principal component 1")
        ax.legend(*sc.legend_elements(), fontsize=8, loc="best")
    axes[0].set_ylabel("Principal component 2")
    fig.suptitle("Unsupervised clusters line up with the cooler, not the other faults")
    top = table.iloc[0]
    return {"summary": (f"Without labels, k-means clusters line up best with {top['fault']} "
                        f"(adjusted Rand index {top['adjusted_rand_index']:.2f}); the other faults score "
                        + ", ".join(f"{r.fault} {r.adjusted_rand_index:.2f}" for r in table.iloc[1:].itertuples())
                        + ". The cooler state dominates the sensor data, which is why it masks the accumulator."),
            "table": table, "figure": fig}
