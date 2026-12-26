"""Per-tag precision/recall/F1 and accuracy for the sentence-level 5-fold CV of e09 (same loaders, settings and folds;
e09 stored only the F1 values). Means and std over folds."""
import numpy as np
from sklearn.model_selection import GroupKFold
import e09_ate_span_metrics as e09
from _common import load_original, save_results


def run(name, sents, groups, feat, params):
    m = [e09.score_sentences(*e09.fit_predict(sents, a, b, feat, params)[:2])
         for a, b in GroupKFold(5).split(np.arange(len(sents)), groups=groups)]
    ms = lambda f: {"mean": float(np.mean([f(r) for r in m])), "std": float(np.std([f(r) for r in m]))}
    out = {"accuracy": ms(lambda r: r["accuracy"])}
    for k in ("precision", "recall", "f1"):
        out["macro_BIO_" + k] = ms(lambda r: r["macro_BIO"][k])
        out["exact_span_" + k] = ms(lambda r: r["exact_span"][k])
        for t in e09.TAGS:
            out[f"{t}_{k}"] = ms(lambda r: r["per_tag"][t][k])
    out["n_sentences"], out["n_tokens"] = len(sents), sum(len(t) for t, _ in sents)
    print(name, out["n_sentences"], out["n_tokens"], {k: (round(v["mean"], 4), round(v["std"], 4)) for k, v in out.items() if isinstance(v, dict)})
    return out


ev = load_original("src/3_aspect_extraction/arabic/evaluate_svm_split.py", "evaluate_svm_split")
ev.FEATURES_FILE = e09.AR_FEATS
ar = [(d["tokens"], d["labels"]) for d in ev.load_dataset()]
af = load_original("src/3_aspect_extraction/arabic/features.py", "features").token_features
en = e09.build_english(None)
texts = [" ".join(t) for t, _ in en]
look = {s: k for k, s in enumerate(dict.fromkeys(texts))}
save_results("e19_extraction_cv_per_tag", {
    "arabic": run("arabic", ar, np.arange(len(ar)), af, {"class_weight": "balanced"}),
    "english": run("english", en, np.array([look[s] for s in texts]), e09.en_feat, {"C": 1, "loss": "hinge", "max_iter": 3000})})
