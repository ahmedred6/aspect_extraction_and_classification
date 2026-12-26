"""D6: does the aspect-level split inflate aspect sentiment accuracy?

The paper splits ASPECTS 80/20, so two aspects of one sentence can fall in train and test, with overlapping context
windows. Same models and settings, 5-fold CV, two ways: aspects split at random (as in the paper) vs all aspects
of a sentence (identical texts merged) kept in one fold. Router: same check for repeated reviews in e14's split.

    python e17_sentiment_split_leakage.py arabic | english | router      (independent, can run in parallel)
"""
import json, os, sys, xml.etree.ElementTree as ET
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from _common import REPO, load_original, save_results


def arabic():
    o = load_original("src/4_aspect_sentiment/aspect_sentiment_arabic.py", "AspClassArabic")
    rows = []
    for s in ET.parse(os.path.join(REPO, o.DATA_PATH)).getroot().iter("sentence"):
        t, ops = s.findtext("text"), s.find("Opinions")
        for x in ([] if not t or ops is None else ops.findall("Opinion")):
            if x.get("polarity") in ("positive", "negative"):
                rows.append((t, int(x.get("from")), int(x.get("to")), x.get("polarity")))
    return o, rows


def english():
    o = load_original("src/4_aspect_sentiment/aspect_sentiment_english.py", "AspClassEnglish")
    rows = []
    with open(os.path.join(REPO, "experiments", "reviewer_revision", "data", "cleaned_final_dataset.jsonl"), encoding="utf-8") as f:
        for d in map(json.loads, f):
            for a in d.get("aspect_terms", []):
                if a.get("term") and a.get("polarity") and a["polarity"] not in ("neutral", "conflict"):
                    try:
                        rows.append((d["sentence"], int(a["from"]), int(a["to"]), a["polarity"]))
                    except (KeyError, TypeError, ValueError):
                        pass
    return o, rows


def sentiment(lang):
    o, rows = {"arabic": arabic, "english": english}[lang]()
    X = np.array([o.clean_text(o.char_to_token_window(t, a, b, o.WINDOW_SIZE)) for t, a, b, _ in rows], dtype=object)
    y = np.array([r[3] for r in rows])
    g = np.unique([r[0].strip().lower() for r in rows], return_inverse=True)[1]
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    out = {"n": len(y), "sentences": int(g.max() + 1),
           "paper_test_aspects_with_sentence_in_train": float(np.isin(g[te], g[tr]).mean())}
    print(lang, out, flush=True)
    for name, cv in (("aspect_split", StratifiedKFold(5, shuffle=True, random_state=42)),
                     ("sentence_split", StratifiedGroupKFold(5, shuffle=True, random_state=42))):
        acc, mf = [], []
        for a, b in cv.split(X, y, g):
            v = o.get_advanced_vectorizer()
            m = ImbPipeline([("smote", SMOTE(random_state=42, k_neighbors=5)), ("stacking", o.get_stacking_model())])
            p = m.fit(v.fit_transform(X[a]), y[a]).predict(v.transform(X[b]))
            acc.append(accuracy_score(y[b], p)); mf.append(f1_score(y[b], p, average="macro"))
        out[name] = {"accuracy": float(np.mean(acc)), "std": float(np.std(acc)), "macro_f1": float(np.mean(mf))}
        print(lang, name, out[name], flush=True)
    return out


def router():
    from e14_router_heldout import RS, load_balanced, router as model
    df = load_balanced()
    a, b, ya, yb = train_test_split(df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=RS)
    norm = lambda s: s.astype(str).str.split().str.join(" ")
    dup = norm(b).isin(set(norm(a))).to_numpy()
    p = model().fit(a, ya).predict(b)
    out = {"n_test": len(b), "test_reviews_also_in_train": int(dup.sum()), "accuracy": float(accuracy_score(yb, p)),
           "accuracy_without_them": float(accuracy_score(yb[~dup], p[~dup]))}
    print("router", out, flush=True)
    return out


if __name__ == "__main__":
    task = sys.argv[1]
    save_results(f"e17_split_leakage_{task}", router() if task == "router" else sentiment(task))
