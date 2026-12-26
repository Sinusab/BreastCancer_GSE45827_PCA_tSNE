"""Load GSE45827: local CuMiDa CSV if present, otherwise download from NCBI GEO."""
import csv, gzip, io, re, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
BASE = "https://ftp.ncbi.nlm.nih.gov/geo"
MATRIX_URL = f"{BASE}/series/GSE45nnn/GSE45827/matrix/GSE45827_series_matrix.txt.gz"
ANNOT_URL = f"{BASE}/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz"
TUMOURS = ["basal", "HER", "luminal_A", "luminal_B"]
# order matters: cell lines often mention a subtype too
LABELS = [("cell_line", r"cell[ _-]?line"), ("normal", r"\bnormal\b"), ("basal", r"basal"),
          ("HER", r"\bher-?2?\b"), ("luminal_A", r"luminal[ _-]?a\b"), ("luminal_B", r"luminal[ _-]?b\b")]

def fetch(url):
    DATA.mkdir(exist_ok=True)
    path = DATA / url.rsplit("/", 1)[1]
    if not path.exists():
        print("Downloading", url)
        tmp = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path

def label_of(text):
    for name, pattern in LABELS:
        if re.search(pattern, text, re.I):
            return name
    raise ValueError(f"Cannot assign a group to sample: {text}")

def load_geo():
    meta, table, inside = {}, [], False
    with gzip.open(fetch(MATRIX_URL), "rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                inside = True
            elif line.startswith("!series_matrix_table_end"):
                break
            elif inside:
                table.append(line)
            elif line.startswith(("!Sample_geo_accession", "!Sample_title",
                                  "!Sample_source_name", "!Sample_characteristics")):
                row = next(csv.reader([line], delimiter="\t"))
                meta.setdefault(row[0], []).append(row[1:])
    expr = pd.read_csv(io.StringIO("".join(table)), sep="\t", index_col=0).T
    if np.nanmax(expr.values) > 100:  # not yet log-transformed
        expr = np.log2(expr + 1)
    rows = [r for key, rs in meta.items() if key != "!Sample_geo_accession" for r in rs]
    ids = meta["!Sample_geo_accession"][0]
    labels = pd.Series([label_of(" | ".join(r[i] for r in rows)) for i in range(len(ids))], index=ids)
    return expr.dropna(axis=1), labels.loc[expr.index]

def load():
    """Return (samples x probes, group labels)."""
    local = DATA / "Breast_GSE45827.csv"
    if local.exists():
        df = pd.read_csv(local)
        return df.drop(columns=["samples", "type"]), df["type"]
    return load_geo()

def probe_to_gene():
    with gzip.open(fetch(ANNOT_URL), "rt", errors="replace") as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
    end = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
    ann = pd.read_csv(io.StringIO("".join(lines[start:end])), sep="\t",
                      usecols=["ID", "Gene symbol"], quoting=csv.QUOTE_NONE).dropna()
    return ann[~ann["Gene symbol"].str.contains("///")].set_index("ID")["Gene symbol"]

def gene_matrix(expr):
    """One column per gene: keep the probe with the highest mean expression."""
    genes = probe_to_gene()
    probes = expr.mean()[expr.columns.intersection(genes.index)].sort_values(ascending=False).index
    probes = probes[~genes.loc[probes].duplicated().values]
    return expr[probes].rename(columns=genes.to_dict())
