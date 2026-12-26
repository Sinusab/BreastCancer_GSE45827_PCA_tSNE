"""One-subtype-vs-rest differential expression, plots and GO/KEGG enrichment."""
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from data import RESULTS, TUMOURS, gene_matrix, load

MARKERS = ["ESR1", "ERBB2", "FOXA1", "MKI67", "KRT5"]

def gene_sets(tries=4):
    """Download GO/KEGG gene sets from Enrichr, retrying on truncated responses."""
    import gseapy
    libraries = []
    for name in ["GO_Biological_Process_2023", "KEGG_2021_Human"]:
        for attempt in range(tries):
            try:
                lib = gseapy.get_library(name, organism="Human")
                libraries.append({f"{name}: {term}": genes for term, genes in lib.items()})
                break
            except Exception as e:
                print(f"{name}, attempt {attempt + 1} failed: {e}")
                time.sleep(5)
    return libraries

def main():
    X, y = load()
    G = gene_matrix(X)
    keep = y.isin(TUMOURS)
    G, y = G[keep], y[keep]
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    top = []
    libraries = gene_sets()
    for group in TUMOURS:
        a, b = G[y == group], G[y != group]
        p = np.nan_to_num(stats.ttest_ind(a, b, equal_var=False).pvalue, nan=1.0)
        res = pd.DataFrame({"gene": G.columns, "log2FC": a.mean().values - b.mean().values,
                            "p": p, "fdr": stats.false_discovery_control(p)}).sort_values("fdr")
        res.to_csv(RESULTS / f"de_{group}.csv", index=False)
        sig = (res.fdr < 0.05) & (res.log2FC.abs() > 1)
        plt.figure(figsize=(6, 5))
        plt.scatter(res.log2FC, -np.log10(res.fdr.clip(lower=1e-300)), s=4,
                    c=np.where(sig, "crimson", "grey"))
        plt.xlabel("log2 fold change")
        plt.ylabel("-log10 FDR")
        plt.title(f"{group} vs other subtypes")
        plt.tight_layout()
        plt.savefig(fig_dir / f"volcano_{group}.png", dpi=200)
        plt.close()
        up = res[sig & (res.log2FC > 0)].gene.tolist()
        top += up[:15]
        if up and libraries:
            try:  # computed locally, only the gene sets are downloaded
                import gseapy
                found = gseapy.enrich(up[:300], libraries, background=list(G.columns), outdir=None).results
                if len(found):  # an empty list means no overlapping gene sets
                    found.sort_values("Adjusted P-value").to_csv(RESULTS / f"enrichment_{group}.csv", index=False)
                else:
                    print(f"No enriched terms for {group}")
            except Exception as e:
                print(f"Enrichment skipped for {group}: {e}")
    if top:
        order = y.sort_values().index
        sns.clustermap(G.loc[order, list(dict.fromkeys(top))].T, z_score=0, col_cluster=False,
                       cmap="vlag", center=0, xticklabels=False, yticklabels=True, figsize=(10, 12),
                       col_colors=y.loc[order].map(dict(zip(TUMOURS, sns.color_palette("Set1", 4)))))
        plt.savefig(fig_dir / "heatmap_top_genes.png", dpi=200)
        plt.close()
    found = [m for m in MARKERS if m in G.columns]
    if found:
        long = G[found].assign(group=y.values).melt("group", var_name="gene", value_name="log2 expression")
        sns.catplot(long, x="group", y="log2 expression", col="gene", kind="box", col_wrap=3,
                    order=TUMOURS, sharey=False)
        plt.savefig(fig_dir / "markers.png", dpi=200)
        plt.close()

if __name__ == "__main__":
    main()
