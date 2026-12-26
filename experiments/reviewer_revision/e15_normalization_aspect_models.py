"""Does selective LLM dialect normalization help the Arabic ASPECT models? (protocol D38, fixed before running)

e11 tested review-level polarity only. This tests aspect extraction and aspect sentiment.

  1. Data: SemEval-2016 Arabic hotels, positive / negative opinions, as in r01 (sentiment) and r04 (extraction).
  2. Dialect identification: Qwen, temperature 0, prompt of e11, on every sentence.
  3. Normalization: each DIALECT sentence is rewritten once with the pipeline's own MSA_PROMPT (verbatim).
     MSA sentences are left unchanged (selective normalization).
  4. Gold projection: a gold target is looked up verbatim (after normalize_arabic) in the rewritten sentence; if it
     is not there, Qwen is given original, rewrite and target and must return the exact corresponding substring,
     which is accepted only if it occurs in the rewrite. Dialect sentences with a target that cannot be projected
     are excluded from the scoring in ALL conditions, and counted.
  5. Models: the paper's models and settings (LinearSVC BIO tagger, balanced; stacking ensemble with SMOTE), 5-fold
     GroupKFold over sentence strings, vectorizers fitted on the training folds only.
  6. Conditions: raw (train raw, test raw); test_norm (train raw, test normalized: the pipeline as built);
     both_norm (dialect sentences normalized in training and test: the setting in which Chennafi et al. gained).
  7. Primary comparison: DIALECT sentences, same sentences / opinions in every condition. Also the full data.
     Sentiment: accuracy, macro-F1, exact McNemar vs raw. Extraction: exact-span F1, paired bootstrap over
     sentences (2,000 resamples, seed 42) for the difference vs raw. Whatever comes out is reported.
  Replies are cached in results/e15_cache/. Needs QWEN_API_KEY in .env.

    python e15_normalization_aspect_models.py --limit 60    # smoke test of the LLM steps
    python e15_normalization_aspect_models.py
"""
import argparse
import json
import os
import re
import sys
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

import e11_llm_dialect_normalization as e11
from _common import REPO, RESULTS_DIR, load_original, save_results
from r05_english_aspect_extraction import spans

e11.CACHE = os.path.join(RESULTS_DIR, "e15_cache")
sys.stdout.reconfigure(encoding="utf-8")
LOCK = threading.Lock()
WORKERS = 8
asc = load_original("src/4_aspect_sentiment/aspect_sentiment_arabic.py", "AspClassArabic")
bt = load_original("src/3_aspect_extraction/arabic/prepare_bio_dataset.py", "biotagger")
feat = load_original("src/3_aspect_extraction/arabic/features.py", "features").token_features

PROJECT_PROMPT = """You align Arabic aspect terms between a dialect sentence and its rewrite in Modern Standard Arabic.
For each numbered aspect term of ORIGINAL, return the exact substring of REWRITE that corresponds to it, copied
character by character from REWRITE, without extra words. If nothing in REWRITE corresponds to it, return null.
Return ONLY a JSON list in the same order: [{"id": <number>, "match": "<substring>" or null}, ...]"""


def load():
    out = []
    for s in ET.parse(os.path.join(REPO, asc.DATA_PATH)).getroot().iter("sentence"):
        text, ops = s.findtext("text"), s.find("Opinions")
        if not text:
            continue
        o = [] if ops is None else [(x.get("target"), int(x.get("from")), int(x.get("to")), x.get("polarity"))
                                    for x in ops.findall("Opinion") if x.get("from") and x.get("to")]
        out.append({"id": len(out), "text": text, "ops": [x for x in o if x[3] in ("positive", "negative")]})
    return out


def put(name, row):
    with LOCK:
        e11.append_cache(name, row)


def pool(fn, items, label):
    print(f"[{label}] to do {len(items)}", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for n, _ in enumerate(ex.map(fn, items), 1):
            if n % 100 == 0:
                print(f"  {label} {n}/{len(items)}", flush=True)


def labels(data, key):
    name = "labels.jsonl"

    def ask(ids):
        listing = "\n".join(f"{n + 1}. {data[i]['text'][:1500]}" for n, i in enumerate(ids))
        try:
            reply, _ = e11.chat([{"role": "system", "content": e11.DIALECT_PROMPT},
                                 {"role": "user", "content": listing}], 40 * len(ids) + 50, key)
            got = {int(o["id"]): str(o["label"]).upper() for o in json.loads(re.search(r"\[.*\]", reply, re.S).group(0))}
        except e11.Rejected:
            if len(ids) == 1:
                put(name, {"id": ids[0], "label": "REJECTED"})
            return
        except (AttributeError, ValueError, KeyError, TypeError):
            return
        for n, i in enumerate(ids):
            if got.get(n + 1) in ("MSA", "DIALECT"):
                put(name, {"id": i, "label": got[n + 1]})

    for size in (20, 1, 1):
        done = e11.load_cache(name)
        todo = [d["id"] for d in data if str(d["id"]) not in done]
        pool(ask, [todo[k:k + size] for k in range(0, len(todo), size)], f"dialect labels, batches of {size}")
    done = e11.load_cache(name)
    return {d["id"]: done.get(str(d["id"]), {}).get("label", "UNLABELLED") for d in data}


def rewrites(data, ids, key):
    prompt, name = e11.pipeline_prompt(), "normalized.jsonl"

    def ask(i):
        try:
            reply, _ = e11.chat([{"role": "system", "content": prompt}, {"role": "user", "content": data[i]["text"]}],
                                3000, key)
            put(name, {"id": i, "normalized": re.sub(r"\s+", " ", reply).strip()})
        except e11.Rejected as err:
            put(name, {"id": i, "normalized": None, "reason": str(err)[:150]})

    done = e11.load_cache(name)
    pool(ask, [i for i in ids if str(i) not in done], "rewrites")
    done = e11.load_cache(name)
    return {i: done[str(i)]["normalized"] for i in ids if done.get(str(i), {}).get("normalized")}


def find(term, sentence):
    """Position of a term in a sentence, both already passed through normalize_arabic; whole words preferred."""
    t = bt.normalize_arabic(term).strip()
    if not t:
        return None
    m = re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", sentence) or re.search(re.escape(t), sentence)
    return (m.start(), m.end()) if m else None


def project(data, norm, key):
    """{sentence id: {target: exact substring of the rewrite}}; None marks a target that could not be projected."""
    name, verbatim, asked = "projection.jsonl", {}, {}
    for i, text in norm.items():
        terms = list(dict.fromkeys(o[0] for o in data[i]["ops"] if o[0] and o[0] != "NULL"))
        verbatim[i] = {t: t for t in terms if find(t, bt.normalize_arabic(text))}
        asked[i] = [t for t in terms if t not in verbatim[i]]

    def ask(i):
        user = f"ORIGINAL: {data[i]['text']}\nREWRITE: {norm[i]}\nTERMS:\n" + "\n".join(
            f"{n + 1}. {t}" for n, t in enumerate(asked[i]))
        try:
            reply, _ = e11.chat([{"role": "system", "content": PROJECT_PROMPT}, {"role": "user", "content": user}],
                                1500, key)
            got = {int(o["id"]): o["match"] for o in json.loads(re.search(r"\[.*\]", reply, re.S).group(0))}
        except (e11.Rejected, AttributeError, ValueError, KeyError, TypeError):
            got = {}
        put(name, {"id": i, "map": {t: got.get(n + 1) for n, t in enumerate(asked[i])}})

    done = e11.load_cache(name)
    pool(ask, [i for i in norm if asked[i] and str(i) not in done], "projections")
    done, out, stats = e11.load_cache(name), {}, {"verbatim": 0, "by_qwen": 0, "failed": 0}
    for i, text in norm.items():
        m, low = dict(verbatim[i]), bt.normalize_arabic(text)
        stats["verbatim"] += len(m)
        for t in asked[i]:
            g = done.get(str(i), {}).get("map", {}).get(t)
            ok = isinstance(g, str) and find(g, low) is not None
            m[t] = g if ok else None
            stats["by_qwen" if ok else "failed"] += 1
        out[i] = m
    return out, stats


# ---------------------------------------------------------------- the two tasks
def bio(text, terms):
    sent = bt.normalize_arabic(text)
    tokens, cmap = bt.build_char_map(sent)
    lab = ["O"] * len(tokens)
    for term in terms:
        for start, end in bt.find_all_occurrences(sent, bt.normalize_arabic(term)):
            inside = False
            for k, (a, b) in enumerate(cmap):
                if a >= start and b <= end:
                    lab[k], inside = ("I-ASP" if inside else "B-ASP"), True
    return tokens, lab


def window(text, term, frm, to, nth=0):
    if term is not None:  # rewritten sentence: locate the projected term in the rewrite itself
        hits = [m.start() for m in re.finditer(re.escape(term), text)]
        k = hits[min(nth, len(hits) - 1)] if hits else -1  # same occurrence as annotated, if the term repeats
        if k < 0:         # differs only orthographically
            text = bt.normalize_arabic(text)
            k, e = find(term, text)
            frm, to = k, e
        else:
            frm, to = k, k + len(term)
    return asc.clean_text(asc.char_to_token_window(text, frm, to, asc.WINDOW_SIZE))


def build(data, norm, proj):
    """Per sentence: raw and normalized versions of the BIO sequence and of the sentiment windows."""
    raw, new = [], []
    for d in data:
        i = d["id"]
        r = {"bio": bio(d["text"], [o[0] for o in d["ops"] if o[0]]),
             "win": [window(d["text"], None, o[1], o[2]) for o in d["ops"]]}
        raw.append(r)
        if i in norm:
            m = proj[i]
            new.append({"bio": bio(norm[i], [m[o[0]] for o in d["ops"] if o[0] and o[0] != "NULL"]),
                        "win": [window(norm[i], None, 0, 0) if o[0] in (None, "NULL") else window(norm[i], m[o[0]], 0, 0, d["text"][:o[1]].count(o[0]))
                                for o in d["ops"]]})
        else:
            new.append(r)
    return raw, new


def tagger(train):
    vec = DictVectorizer()
    X = vec.fit_transform([feat(t, k) for t, _ in train for k in range(len(t))])
    clf = LinearSVC(class_weight="balanced").fit(X, [l for _, ls in train for l in ls])
    return lambda t: list(clf.predict(vec.transform([feat(t, k) for k in range(len(t))]))) if t else []


def sentiment(X, y):
    vec = asc.get_advanced_vectorizer()
    m = ImbPipeline([("smote", SMOTE(random_state=42, k_neighbors=5)), ("stacking", asc.get_stacking_model())])
    m.fit(vec.fit_transform(X), y)
    return lambda Z: list(m.predict(vec.transform(Z)))


def counts(gold, pred):
    g, p = spans(gold), spans(pred)
    return len(g & p), len(p - g), len(g - p)


def f1(c):
    tp, fp, fn = c.sum(0)
    return float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    limit = ap.parse_args().limit
    data = load()
    if limit:
        data = data[:limit]
    print(f"{len(data)} sentences, {sum(len(d['ops']) for d in data)} pos/neg opinions", flush=True)
    key = e11.api_key()
    try:
        lab = labels(data, key)
        dia = [i for i, l in lab.items() if l == "DIALECT"]
        norm = rewrites(data, dia, key)
        proj, stats = project(data, norm, key)
    except e11.QuotaExhausted as err:
        sys.exit(f"[STOPPED] Qwen quota exhausted or account overdue; cached, rerun to resume. {err}")
    failed = {i for i in norm if None in proj[i].values()}
    refused = set(dia) - set(norm)
    print("dialect", len(dia), "refused", len(refused), "projection", stats, "sentences excluded", len(failed))
    if limit:
        for i in list(norm)[:4]:
            print("\nORIG", data[i]["text"], "\nMSA ", norm[i], "\nMAP ", proj[i])
        return
    drop = failed | refused
    keep = [d for d in data if d["id"] not in drop]
    n2 = {i: t for i, t in norm.items() if i not in drop}
    raw, new = build(keep, n2, proj)
    is_d = np.array([d["id"] in n2 for d in keep])
    _, groups = np.unique([d["text"] for d in keep], return_inverse=True)

    C = ("raw", "test_norm", "both_norm")
    cnt = {c: np.zeros((len(keep), 3), int) for c in C}
    pol = {c: {} for c in C}
    for fold, (a, b) in enumerate(GroupKFold(5).split(raw, groups=groups), 1):
        for train_set, conds in ((raw, (("raw", raw), ("test_norm", new))), (new, (("both_norm", new),))):
            tag = tagger([train_set[k]["bio"] for k in a])
            clf = sentiment([w for k in a for w in train_set[k]["win"]], [o[3] for k in a for o in keep[k]["ops"]])
            for c, ev in conds:
                for k in b:
                    cnt[c][k] = counts(ev[k]["bio"][1], tag(ev[k]["bio"][0]))
                where = [(k, j) for k in b for j in range(len(keep[k]["ops"]))]
                pol[c].update(zip(where, clf([ev[k]["win"][j] for k, j in where])))
        print(f"fold {fold} done", flush=True)

    rng, res = np.random.RandomState(42), {}
    for subset, mask in (("dialect", is_d), ("all", np.ones(len(keep), bool))):
        idx = np.where(mask)[0]
        items = [w for w in pol["raw"] if mask[w[0]]]
        y = np.array([keep[k]["ops"][j][3] for k, j in items])
        P = {c: np.array([pol[c][w] for w in items]) for c in C}
        boot = [rng.choice(idx, len(idx)) for _ in range(2000)]
        res[subset] = {"n_sentences": int(len(idx)), "n_opinions": int(len(y))}
        for c in C:
            r = {"accuracy": float(accuracy_score(y, P[c])), "macro_f1": float(f1_score(y, P[c], average="macro")),
                 "span_f1": f1(cnt[c][idx])}
            if c != "raw":
                r["mcnemar_vs_raw"] = e11.mcnemar(P["raw"] == y, P[c] == y)
                diff = [f1(cnt[c][s]) - f1(cnt["raw"][s]) for s in boot]
                r["span_f1_diff_ci95"] = [float(v) for v in np.percentile(diff, [2.5, 97.5])]
            res[subset][c] = r
            print(subset, c, r)
    save_results("e15_normalization_aspect_models", {
        "model": e11.MODEL, "run_date": date.today().isoformat(), "n_sentences": len(data),
        "labels": {v: list(lab.values()).count(v) for v in set(lab.values())}, "refused_rewrites": len(refused),
        "projection": stats, "sentences_excluded_projection": len(failed), "results": res})


if __name__ == "__main__":
    main()
