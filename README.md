# Breast Cancer Subtypes from Gene Expression (GSE45827)

Can gene expression profiles separate breast cancer subtypes? This project explores microarray data (29,873 probes in the GEO series matrix) with PCA, t-SNE, cross-validated classifiers and differential expression.

![t-SNE](results/figures/tsne_p10_unscaled.png)

**Data:** 155 samples from GEO: 130 tumours (41 basal, 30 HER2, 30 luminal B, 29 luminal A), 14 cell lines and 11 normal tissues.

## Results: subtype classification
Nested 5-fold cross-validation on the four tumour subtypes (mean ± std over folds):

| Model | Macro-F1 | Balanced accuracy |
|---|---|---|
| SVM | 0.962 ± 0.028 | 0.963 ± 0.026 |
| Logistic regression | 0.952 ± 0.045 | 0.955 ± 0.041 |
| PCA + logistic regression | 0.936 ± 0.046 | 0.938 ± 0.043 |
| Random forest | 0.936 ± 0.047 | 0.938 ± 0.043 |

All models perform similarly; the differences are within fold-to-fold variation. These are internal estimates, not validated on an independent cohort.

## Results: biology
Top one-subtype-vs-rest differential genes agree with known breast cancer biology:

| Subtype | Higher | Lower | Interpretation |
|---|---|---|---|
| Basal | CDCA7, B3GNT5, DEK | FOXA1, AR, INPP4B | Loss of the luminal/hormone receptor programme |
| HER2 | ERBB2, GRB7, MIEN1, STARD3, PGAP3 | FGFR2 | Co-expression of the 17q12 (ERBB2) amplicon genes |
| Luminal A | BCL2, IL6ST | CENPE, CDC45, MND1 | Lower expression of cell-cycle genes |
| Luminal B | ESR1, AGR3, AGR2, CA12 | RGMA | Oestrogen receptor signature |

![Heatmap](results/figures/heatmap_top_genes.png)
*Heatmap column colours: blue = HER2, red = basal, green = luminal A, purple = luminal B.*

![Markers](results/figures/markers.png)

The heatmap and genes are descriptive; they were computed on all tumour samples.

### Pathway enrichment (up-regulated genes, adjusted P < 0.05)
| Subtype | Main terms |
|---|---|
| Basal | Very strong cell-cycle signal: KEGG Cell cycle (28/119 genes, adj. P = 3e-19), mitotic sister chromatid segregation |
| HER2 | Weaker signal: ERK1/ERK2 cascade regulation (adj. P = 0.003), IL-17 signalling, icosanoid and lipid transport |
| Luminal A | Only circadian entrainment (adj. P = 0.013); treat with caution |
| Luminal B | No significant terms |

## Results: separation in 2D
Silhouette scores (higher is better, maximum 1): t-SNE on unscaled data (perplexity 10) was highest at 0.45, compared with 0.34 for PCA on unscaled data and 0.35 for the best scaled setting. Scores on 2D embeddings are a rough guide only.

## Data
The code downloads the [GEO GSE45827](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE45827) series matrix and GPL570 annotation automatically. If `data/Breast_GSE45827.csv` (CuMiDa, 151 samples) exists, it is used instead. The two versions differ in sample count and preprocessing, so results may differ.

## Methods
- PCA and t-SNE (several perplexities) with silhouette scores
- Nested stratified cross-validation on four tumour subtypes; feature selection inside the pipeline
- Welch t-test with Benjamini-Hochberg FDR, volcano plots, heatmap, marker genes
- GO/KEGG enrichment (Enrichr)

## Run
```bash
git clone https://github.com/Sinusab/BreastCancer_GSE45827_PCA_tSNE.git
cd BreastCancer_GSE45827_PCA_tSNE
pip install -r requirements.txt
python run_all.py
```
Outputs are written to `results/`. See [wet-lab validation plan](docs/wet_lab_validation.md).

## Limitations
- Small dataset, no independent validation cohort.
- The t-test is a simple alternative to moderated statistics such as limma.
