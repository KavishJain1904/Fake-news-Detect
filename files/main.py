import argparse, os, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, BaggingClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

# ---------- I/O helpers ----------
def read_table(path: str) -> pd.DataFrame:
    path = str(path)
    if path.lower().endswith(".xlsx"):
        return pd.read_excel(path)
    return pd.read_csv(path)

def best_text(df: pd.DataFrame) -> pd.Series:
    # Prefer title + text
    if {"title","text"}.issubset(df.columns):
        return (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    # Else a common text column
    for c in ["text","content","body","article","headline"]:
        if c in df.columns:
            return df[c].astype(str)
    # Else join all object columns
    obj = df.select_dtypes(include="object")
    if not obj.empty:
        return obj.astype(str).agg(" ".join, axis=1)
    # Fallback
    return df.astype(str).agg(" ".join, axis=1)

def auto_label_series(series: pd.Series) -> pd.Series:
    lab = series.astype(str).str.lower().str.strip()
    mapping = {"fake":0,"false":0,"0":0,"real":1,"true":1,"1":1}
    y = lab.map(mapping)
    if y.isna().any():
        uniq = lab.dropna().unique().tolist()
        if len(uniq)==2:
            y = lab.map({uniq[0]:0, uniq[1]:1}).astype(int)
        else:
            raise ValueError(f"Ambiguous labels: {uniq}")
    return y.astype(int)

def build_df_from_isot_excels(real_path: str, fake_path: str) -> pd.DataFrame:
    dfr = read_table(real_path)
    dff = read_table(fake_path)
    Xr = best_text(dfr)
    Xf = best_text(dff)
    return pd.concat([
        pd.DataFrame({"text": Xr, "label": 1}),
        pd.DataFrame({"text": Xf, "label": 0})
    ], ignore_index=True)

def build_df_from_kaggle_excel(data_path: str, label_hint: str = "") -> pd.DataFrame:
    df = read_table(data_path)
    text = best_text(df)
    # pick label column
    if label_hint and label_hint in df.columns:
        y = auto_label_series(df[label_hint])
    else:
        candidates = [c for c in df.columns if c.lower() in ["label","target","is_fake","fake","class","category"]]
        if candidates:
            y = auto_label_series(df[candidates[0]])
        else:
            # try infer
            picked = None
            for c in df.columns:
                vals = set(str(v).lower() for v in df[c].dropna().unique()[:10])
                if vals.issubset({"0","1","true","false","fake","real"}):
                    picked = c; break
            if picked is None:
                raise ValueError("Could not infer label column in Kaggle data; pass --kaggle_label_col")
            y = auto_label_series(df[picked])
    return pd.DataFrame({"text": text.astype(str), "label": y.astype(int)})

# ---------- features ----------
class StyleFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        out = []
        for s in X:
            s = s if isinstance(s, str) else str(s)
            tokens = re.findall(r"[A-Za-z']+", s.lower())
            n = len(tokens) or 1
            avg_len = sum(len(t) for t in tokens)/n
            exclam = s.count("!")/max(len(s),1)
            ques   = s.count("?")/max(len(s),1)
            commas = s.count(",")/max(len(s),1)
            digits = sum(ch.isdigit() for ch in s)/max(len(s),1)
            upper_ratio = sum(ch.isupper() for ch in s)/max(len(s),1)
            out.append([n, avg_len, exclam, ques, commas, digits, upper_ratio])
        return np.array(out, dtype=float)

def build_models():
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=0.9, sublinear_tf=True)
    feats = FeatureUnion([("tfidf", tfidf), ("style", StyleFeatures())])
    models = {
        "logreg": LogisticRegression(max_iter=2000),
        "linsvc": LinearSVC(),
        "rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample"),
        "ada": AdaBoostClassifier(n_estimators=200, learning_rate=0.5),
        "gboost": GradientBoostingClassifier(),
        "bag_dt": BaggingClassifier(DecisionTreeClassifier(), n_estimators=150, n_jobs=-1),
    }
    voters = [("logreg", models["logreg"]), ("linsvc", models["linsvc"]), ("rf", models["rf"])]
    models["voting"] = VotingClassifier(estimators=voters, voting="hard")
    return feats, models

def train_eval(df: pd.DataFrame, outdir: Path, cv: int = 0):
    outdir.mkdir(parents=True, exist_ok=True)
    X = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    y = df["label"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    feats, models = build_models()
    rows = []
    for name, clf in models.items():
        pipe = Pipeline([("feats", feats), ("clf", clf)])
        cv_f1 = None
        if cv and len(ytr.unique())==2:
            scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1")
            cv_f1 = float(scores.mean())
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        acc = accuracy_score(yte, pred)
        p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
        cm = confusion_matrix(yte, pred)
        joblib.dump(pipe, outdir / f"{name}.joblib")
        (outdir / f"{name}_report.txt").write_text(classification_report(yte, pred, digits=4))
        np.savetxt(outdir / f"{name}_cm.csv", cm, fmt="%d", delimiter=",")
        rows.append({"model":name,"acc":acc,"precision":p,"recall":r,"f1":f1,"cv_f1":cv_f1})
    pd.DataFrame(rows).to_csv(outdir / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isot_real", type=str, required=True, help="Excel/CSV with REAL news (ISOT real)")
    ap.add_argument("--isot_fake", type=str, required=True, help="Excel/CSV with FAKE news (ISOT fake)")
    ap.add_argument("--kaggle", type=str, required=True, help="Excel/CSV with Kaggle data (single file)")
    ap.add_argument("--kaggle_label_col", type=str, default="", help="Optional: specify Kaggle label column name")
    ap.add_argument("--out", type=str, default="runs")
    ap.add_argument("--cv", type=int, default=0)
    args = ap.parse_args()

    # Build dataframes
    isot = build_df_from_isot_excels(args.isot_real, args.isot_fake)
    kag  = build_df_from_kaggle_excel(args.kaggle, label_hint=args.kaggle_label_col)
    comb = pd.concat([isot, kag], ignore_index=True).sample(frac=1.0, random_state=123)

    base = Path(args.out)
    print(f"ISOT: {len(isot)} rows | pos={int(isot['label'].sum())} neg={len(isot)-int(isot['label'].sum())}")
    train_eval(isot, base / "isot_from_excel", cv=args.cv)

    print(f"\nKaggle: {len(kag)} rows | pos={int(kag['label'].sum())} neg={len(kag)-int(kag['label'].sum())}")
    train_eval(kag, base / "kaggle_from_excel", cv=args.cv)

    print(f"\nCombined: {len(comb)} rows | pos={int(comb['label'].sum())} neg={len(comb)-int(comb['label'].sum())}")
    train_eval(comb, base / "combined_from_excel", cv=args.cv)

if __name__ == "__main__":
    main()