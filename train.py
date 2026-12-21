"""Reproduce the notebook's final (tuned) Random Forest and export it for the browser.

Usage: python3 train.py data.csv
Writes model-1.json and model-2.json (100 trees each) next to this script.
The settings below are the best ones found by 5-fold cross-validation in Step 10 of the notebook.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score

df = pd.read_csv(sys.argv[1], sep=";")
df.columns = df.columns.str.strip().str.replace("\ufeff", "")
X = df.drop(columns=["Target"]); y = df["Target"].map({"Dropout":0,"Enrolled":1,"Graduate":2})
cat_cols = ["Marital status","Application mode","Course","Previous qualification","Nacionality",
            "Mother's qualification","Father's qualification","Mother's occupation","Father's occupation"]
raw_cols = list(X.columns)
X = pd.get_dummies(X, columns=cat_cols, dtype=int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# Tuned settings from Step 10 (GridSearchCV, 5-fold CV on the training set only)
rf = RandomForestClassifier(n_estimators=200, max_depth=20, max_features="sqrt", min_samples_leaf=1,
                            random_state=42, n_jobs=-1, oob_score=True).fit(X_train, y_train)
pred = rf.predict(X_test)
print("shape", X.shape, "oob", rf.oob_score_, "test", accuracy_score(y_test, pred),
      "dropout recall", recall_score(y_test, pred, average=None)[0], "macroF1", f1_score(y_test,pred,average="macro"))

# ---- export trees compactly ----
# sklearn stores trees depth-first, so a node's LEFT child is always node+1.
# f = feature index (-1 = leaf), r = right child, t = threshold, or for a leaf the class
# index (pure leaf) or -(k+1) pointing into this tree's list p of probability rows.
trees = []
for est in rf.estimators_:
    t = est.tree_
    assert all(t.children_left[i] in (-1, i + 1) for i in range(t.node_count))
    v = t.value[:, 0, :]; v = v / v.sum(axis=1, keepdims=True)
    f, th, r, p = [], [], [], []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            f.append(-1); r.append(0)
            row = v[i]
            if row.max() == 1.0: th.append(int(row.argmax()))
            else: p.append([round(float(a), 4) for a in row]); th.append(-len(p))
        else:
            f.append(int(t.feature[i])); r.append(int(t.children_right[i])); th.append(float(t.threshold[i]))  # exact float64 threshold
    trees.append({"f": f, "t": th, "r": r, "p": p})
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)

# real test students for the "load a student" feature (raw values, before one-hot)
raw_test = df.loc[X_test.index, raw_cols]
probs = rf.predict_proba(X_test)
students = [{"raw": [float(v) for v in raw_test.iloc[i].tolist()], "actual": int(y_test.iloc[i]),
             "p": [round(float(p), 3) for p in probs[i]]} for i in range(len(X_test))]

train_raw = df.loc[X_train.index, raw_cols]
typical = [float(train_raw[c].mode()[0]) if (c in cat_cols or train_raw[c].nunique() <= 2) else float(train_raw[c].median()) for c in raw_cols]
cats = {c: sorted(df[c].unique().tolist()) for c in cat_cols}
model = {"columns": list(X.columns), "raw_columns": raw_cols, "cat_cols": cat_cols, "cats": cats,
         "trees": trees, "importance": [[k, round(float(v), 4)] for k, v in imp.items()],
         "students": students, "typical": typical,
         "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in raw_cols if c not in cat_cols}}
# Split into two files (each under 2 MB) so GitHub's web uploader accepts them; the app joins them again
half = len(trees) // 2
part_one = dict(model, trees=trees[:half])
part_two = {"trees": trees[half:]}
json.dump(part_one, open("model-1.json", "w"), separators=(",", ":"))
json.dump(part_two, open("model-2.json", "w"), separators=(",", ":"))

# sanity: our own JS-style traversal in Python matches sklearn exactly
def tree_prob(tr, x):
    n = 0
    while tr["f"][n] != -1:
        n = n + 1 if x[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
    leaf = tr["t"][n]
    if leaf >= 0: out = np.zeros(3); out[int(leaf)] = 1; return out
    return np.array(tr["p"][-int(leaf) - 1])
Xa = X_test.values.astype(np.float32).astype(float)  # sklearn compares in float32, the app does the same with Math.fround
mine = np.array([np.mean([tree_prob(tr, Xa[i]) for tr in trees], axis=0) for i in range(len(Xa))])
print("export agrees with sklearn on", (mine.argmax(1) == pred).mean() * 100, "% of test students; max prob diff", np.abs(mine - probs).max())

