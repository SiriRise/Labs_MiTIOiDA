import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


class WaveClustering:
    def __init__(
        self, n_clusters=2, max_iter=300, damping=0.5, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.damping = damping
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.speeds = None
        self.inertia = None

    def fit(self, X):
        np.random.seed(self.random_state)
        random_indices = np.random.choice(len(X), size=self.n_clusters, replace=False)
        self.centroids = X[random_indices].astype(float)
        self.speeds = np.ones(self.n_clusters)

        for _ in range(self.max_iter):
            arrival_times = []
            for k, c in enumerate(self.centroids):
                dists = np.linalg.norm(X - c, axis=1)
                t = dists / self.speeds[k]
                arrival_times.append(t)
            arrival_times = np.array(arrival_times)

            new_labels = np.argmin(arrival_times, axis=0)
            new_centroids = np.zeros_like(self.centroids)
            new_counts = np.zeros(self.n_clusters)

            for k in range(self.n_clusters):
                pts = X[new_labels == k]
                new_counts[k] = len(pts)
                new_centroids[k] = (pts.mean(axis=0) if len(pts) > 0 else self.centroids[k])

            mean_count = len(X) / self.n_clusters
            for k in range(self.n_clusters):
                self.speeds[k] = (mean_count / (new_counts[k] + 1)) ** self.damping
            self.speeds = np.clip(self.speeds, 0.5, 3.0)

            shift = np.linalg.norm(self.centroids - new_centroids)
            self.centroids = new_centroids
            self.labels = new_labels

            if shift < 1e-4:
                break

        self.inertia = np.sum((X - self.centroids[self.labels]) ** 2)
        return self


def find_k(method_type, data, max_k=20, threshold_pct=5.0, show=False):
    k_range = list(range(1, max_k + 1))
    wcss = []
    models = []
    result_time = []

    if method_type == "kmeans":
        print("Расчет WCSS для kmeans:")
        for k in k_range:
            start = time.perf_counter()
            km = KMeans(n_clusters=k, init="random", n_init=1, random_state=42)
            km.fit(data)
            end = time.perf_counter() - start
            result_time.append(end)
            models.append(km)
            wcss.append(km.inertia_)
    elif method_type == "wave":
        print("Расчет WCSS для волнового метода:")
        for k in k_range:
            start = time.perf_counter()
            wm = WaveClustering(n_clusters=k, random_state=42)
            wm.fit(data)
            end = time.perf_counter() - start
            result_time.append(end)
            models.append(wm)
            wcss.append(wm.inertia)

    total_drop = wcss[0] - wcss[-1]
    optimal_k = 1
    optimal_model = models[0]
    optimal_time = result_time[0]

    for i in range(1, len(wcss)):
        k = k_range[i]
        drop = wcss[i - 1] - wcss[i]
        gain_pct = (drop / total_drop) * 100
        print(f"Метод: {method_type} | k = {k:2d} | Выигрыш: {gain_pct:.4f}%")
        if gain_pct >= threshold_pct:
            optimal_k = k
            optimal_model = models[i]
            optimal_time = result_time[i]
        else:
            break

    if show:
        plt.figure(figsize=(9, 5))
        plt.plot(k_range, wcss, marker="o", color="royalblue")
        opt_idx = k_range.index(optimal_k)
        plt.plot(
            optimal_k,
            wcss[opt_idx],
            marker="o",
            color="red",
            markersize=10,
            label=f"Точка излома (k={optimal_k})",
        )
        plt.title("Метод локтя: точка сглаживания ошибки", fontsize=11)
        plt.xlabel("Число кластеров k")
        plt.ylabel("Ошибка (WCSS)")
        plt.xticks(k_range)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.show()

    return optimal_k, optimal_model, optimal_time


def kmeans_method(coords):
    k, kmeans, result_time = find_k("kmeans", coords, 20, 4.0, False)
    print(f"Методом kmeans затрачено: {result_time:.4f} секунд")

    df["cluster"] = kmeans.labels_
    ax = df.plot.scatter(
        x="geo_lon",
        y="geo_lat",
        c="cluster",
        colormap="viridis",
        s=15,
        figsize=(11, 5),
    )

    centers = kmeans.cluster_centers_
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c="red",
        marker="X",
        s=180,
        edgecolors="black",
        zorder=5,
    )

    for i, (cx, cy) in enumerate(centers):
        count = np.sum(kmeans.labels_ == i)
        ax.text(
            cx,
            cy + 1.8,
            f"{count}",
            fontsize=10,
            fontweight="bold",
            ha="center",
            zorder=6,
        )

    ax.set_title(
        f"Кластеризация K-Means",
        fontsize=12,
    )
    ax.set_xlim(15, 185)
    ax.set_ylim(40, 75)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()


def wave_method(coords):
    k, model, result_time = find_k("wave", coords, 20, 4.0, False)
    print(f"Методом wave затрачено: {result_time:.4f} секунд")

    df["cluster"] = model.labels

    ax = df.plot.scatter(
        x="geo_lon",
        y="geo_lat",
        c="cluster",
        colormap="viridis",
        s=15,
        figsize=(11, 5),
    )

    centers = model.centroids
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c="red",
        marker="X",
        s=180,
        edgecolors="black",
        zorder=5,
    )

    for i, (cx, cy) in enumerate(centers):
        count = np.sum(model.labels == i)
        ax.text(
            cx,
            cy + 1.8,
            f"{count}",
            fontsize=10,
            fontweight="bold",
            ha="center",
            zorder=6,
        )

    ax.set_title(
        f"Кластеризация Wave Clustering",
        fontsize=12,
    )
    ax.set_xlim(15, 185)
    ax.set_ylim(40, 75)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()

if __name__ == "__main__":
    file_path = "city.csv"
    df = pd.read_csv(file_path)
    df = df.dropna(subset=["geo_lat", "geo_lon"]).copy()
    df["geo_lat"] = pd.to_numeric(df["geo_lat"], errors="coerce")
    df["geo_lon"] = pd.to_numeric(df["geo_lon"], errors="coerce")
    df = df.dropna(subset=["geo_lat", "geo_lon"])
    coords_city = df[["geo_lon", "geo_lat"]].to_numpy()

    kmeans_method(coords_city)
    wave_method(coords_city)
    plt.show()