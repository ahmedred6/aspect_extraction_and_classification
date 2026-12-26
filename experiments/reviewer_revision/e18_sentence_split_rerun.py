"""Aspect results with SENTENCE-level splits, replacing the aspect-level split of the paper (protocol D39, fixed first).

  1. 5 outer folds, StratifiedGroupKFold (shuffle, seed 42); all aspects of a sentence (identical texts merged) stay
     in one fold. Every aspect is tested exactly once; headline scores = pooled out-of-fold predictions, with the
     std over folds.
  2. Models, features, SMOTE and grids as in e10. Decision Tree and Linear SVM are tuned inside each outer training
     part by grouped 5-fold CV (macro-F1). Stacking keeps the paper's fixed configuration.
  3. Stacking vs each baseline, and SMOTE vs no SMOTE: exact McNemar on the pooled predictions, and a bootstrap over
     SENTENCES (2,000 resamples, seed 42) for the accuracy difference, because aspects of a sentence are not independent.
  4. Arabic extraction, with vs without orthographic normalization: grouped 5-fold, vectorizer fitted on training folds.
  Whatever comes out is reported.

    python e18_sentence_split_rerun.py arabic | english | ablation     (independent, can run in parallel)
"""
import os, sys
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.svm import LinearSVC
from _common import RESULTS_DIR, load_original, save_results
from e10_table8_fair_baselines import GRIDS, RS, mcnemar, pipeline
from e17_sentiment_split_leakage import arabic, english

JOBS = int(os.environ.get("E18_JOBS", "4"))


def sentiment(lang):
    o, rows = {"arabic": arabic, "english": english}[lang]()
    X = np.array([o.clean_text(o.char_to_token_window(t, a, b, o.WINDOW_SIZE)) for t, a, b, _ in rows], dtype=object)
    y = np.array([r[3] for r in rows])
    g = np.unique([r[0].strip().lower() for r in rows], return_inverse=True)[1]
    names = ["Decision Tree", "Linear SVM", "Stacking Ensemble", "Stacking without SMOTE"]
    oof, chosen = {n: np.empty(len(y), dtype=object) for n in names}, {n: [] for n in GRIDS}
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=RS).split(X, y, g))
    for k, (a, b) in enumerate(folds, 1):
        assert not set(g[a]) & set(g[b])
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=RS).split(X[a], y[a], g[a]))
        for n in GRIDS:
            gs = GridSearchCV(pipeline(o, n), GRIDS[n], cv=inner, scoring="f1_macro", n_jobs=JOBS).fit(X[a], y[a])
            chosen[n].append({p.replace("clf__", ""): v for p, v in gs.best_params_.items()})
            oof[n][b] = gs.predict(X[b])
        full = pipeline(o, "Stacking Ensemble")
        plain = ImbPipeline([s for s in full.steps if s[0] != "smote"])
        oof["Stacking Ensemble"][b] = full.fit(X[a], y[a]).predict(X[b])
        oof["Stacking without SMOTE"][b] = plain.fit(X[a], y[a]).predict(X[b])
        print(lang, "fold", k, {n: round(accuracy_score(y[b], oof[n][b]), 4) for n in names}, flush=True)

    labels, res = ["negative", "positive"], {}
    for n in names:
        p = oof[n]
        res[n] = {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro")),
                  "accuracy_fold_std": float(np.std([accuracy_score(y[b], p[b]) for _, b in folds])),
                  "macro_f1_fold_std": float(np.std([f1_score(y[b], p[b], average="macro") for _, b in folds])),
                  "recall": dict(zip(labels, map(float, recall_score(y, p, labels=labels, average=None)))),
                  "confusion_rows_true_neg_pos": confusion_matrix(y, p, labels=labels).tolist()}
        print(lang, n, res[n], flush=True)
    rng, tests = np.random.RandomState(RS), {}
    size = np.bincount(g)
    draws = [rng.randint(0, len(size), len(size)) for _ in range(2000)]
    for n in names:
        if n == "Stacking Ensemble":
            continue
        A, B = oof[n] == y, oof["Stacking Ensemble"] == y
        d = np.bincount(g, B.astype(float) - A.astype(float))
        ci = np.percentile([d[s].sum() / size[s].sum() for s in draws], [2.5, 97.5])
        tests[n] = {**mcnemar(A, B), "stacking_minus_other_accuracy": float(B.mean() - A.mean()),
                    "ci95_sentence_bootstrap": ci.tolist()}
        print(lang, "stacking vs", n, tests[n], flush=True)
    np.savez_compressed(os.path.join(RESULTS_DIR, f"e18_oof_{lang}.npz"), y=y.astype(str), group=g,
                        **{n.replace(" ", "_"): v.astype(str) for n, v in oof.items()})
    return {"n_aspects": len(y), "n_sentences": len(size), "class_counts": {c: int((y == c).sum()) for c in labels},
            "rows": res, "stacking_vs": tests, "chosen_per_fold": chosen}


def ablation():
    import r04_arabic_aspect_extraction as r04
    bt = load_original("src/3_aspect_extraction/arabic/prepare_bio_dataset.py", "biotagger")
    feat = load_original("src/3_aspect_extraction/arabic/features.py", "features").token_features
    from e09_ate_span_metrics import span_metrics, token_metrics
    raw, out = r04.xml_to_jsonl(True), {}
    g = np.unique([bt.normalize_arabic(r["sentence"]) for r in raw], return_inverse=True)[1]
    for norm in (True, False):
        S = [([], []) for _ in raw]
        for s in r04.bio_tag(raw, norm, bt):
            S[s["sid"]][0].append(s["token"]); S[s["sid"]][1].append(s["label"])
        F = [[feat(t, i) for i in range(len(t))] for t, _ in S]
        runs = []
        for a, b in GroupKFold(5).split(raw, groups=g):
            b = [k for k in b if F[k]]
            v = DictVectorizer()
            m = LinearSVC(class_weight="balanced", max_iter=5000).fit(
                v.fit_transform([f for k in a for f in F[k]]), [l for k in a for l in S[k][1]])
            P = [m.predict(v.transform(F[k])) for k in b]
            gold = [S[k][1] for k in b]
            t = token_metrics(np.concatenate([np.array(x) for x in gold]), np.concatenate(P))
            runs.append([t["macro_BIO"]["f1"], t["per_tag"]["B-ASP"]["f1"], t["per_tag"]["I-ASP"]["f1"], t["accuracy"],
                         span_metrics(gold, P)["f1"]])
        keys = ["macro_f1", "B-ASP_f1", "I-ASP_f1", "accuracy", "exact_span_f1"]
        out["with_normalization" if norm else "without_normalization"] = {
            k: {"mean": float(x.mean()), "std": float(x.std()), "folds": x.tolist()} for k, x in zip(keys, np.array(runs).T)}
        print(norm, dict(zip(keys, np.array(runs).mean(0).round(4))), flush=True)
    return out


if __name__ == "__main__":
    task = sys.argv[1]
    save_results(f"e18_sentence_split_{task}", ablation() if task == "ablation" else sentiment(task))
