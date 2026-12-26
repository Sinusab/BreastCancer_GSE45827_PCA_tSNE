"""PCA / t-SNE plots with silhouette scores."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from data import RESULTS, load

def main():
    X, y = load()
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scores = []
    for scaled, M in [("unscaled", X.values), ("scaled", StandardScaler().fit_transform(X))]:
        reduced = PCA(n_components=0.95).fit_transform(M)
        runs = {"pca": PCA(2).fit_transform(M)}
        for p in (10, 30, 50):
            p_used = min(p, (len(y) - 1) // 3)
            runs[f"tsne_p{p}"] = TSNE(perplexity=p_used, random_state=42).fit_transform(reduced)
        for name, Z in runs.items():
            scores.append((scaled, name, silhouette_score(Z, y)))
            plt.figure(figsize=(7, 5))
            sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=y.values, palette="Set1")
            plt.title(f"{name} ({scaled})")
            plt.tight_layout()
            plt.savefig(fig_dir / f"{name}_{scaled}.png", dpi=200)
            plt.close()
    pd.DataFrame(scores, columns=["data", "method", "silhouette_2d"]).to_csv(
        RESULTS / "silhouette.csv", index=False)

if __name__ == "__main__":
    main()
