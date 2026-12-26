"""Nested cross-validation on the four tumour subtypes."""
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data import RESULTS, TUMOURS, load

MODELS = {
    "logistic_regression": (LogisticRegression(max_iter=5000), {"clf__C": [0.01, 0.1, 1]}),
    "svm": (SVC(), {"clf__C": [0.1, 1, 10], "clf__kernel": ["linear", "rbf"]}),
    "random_forest": (RandomForestClassifier(random_state=42), {"clf__n_estimators": [300]}),
    "pca_logistic": (LogisticRegression(max_iter=5000), {"clf__C": [0.1, 1], "reduce": [PCA(20, random_state=42)]}),
}

def main():
    X, y = load()
    keep = y.isin(TUMOURS)
    X, y = X[keep].values, y[keep].values
    outer = StratifiedKFold(5, shuffle=True, random_state=42)
    inner = StratifiedKFold(3, shuffle=True, random_state=0)
    rows = []
    for name, (clf, grid) in MODELS.items():
        pipe = Pipeline([("variance", VarianceThreshold()),
                         ("select", SelectKBest(f_classif, k=min(1000, X.shape[1]))),
                         ("scale", StandardScaler()), ("reduce", "passthrough"), ("clf", clf)])
        for fold, (tr, te) in enumerate(outer.split(X, y)):
            pred = GridSearchCV(pipe, grid, cv=inner, scoring="f1_macro", n_jobs=-1).fit(X[tr], y[tr]).predict(X[te])
            rows.append((name, fold, f1_score(y[te], pred, average="macro"),
                         balanced_accuracy_score(y[te], pred)))
    res = pd.DataFrame(rows, columns=["model", "fold", "macro_f1", "balanced_accuracy"])
    RESULTS.mkdir(exist_ok=True)
    summary = res.groupby("model")[["macro_f1", "balanced_accuracy"]].agg(["mean", "std"]).round(3)
    summary.to_csv(RESULTS / "cv_summary.csv")
    print(summary)

if __name__ == "__main__":
    main()
