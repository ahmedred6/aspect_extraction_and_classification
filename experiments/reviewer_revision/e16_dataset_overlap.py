"""D6: do the Arabic datasets, or the train and test parts of one dataset, share texts?

Texts are compared after normalize_arabic / lowercasing, with punctuation and extra spaces removed: exact matches, and
near-duplicates (texts of 8+ words sharing >= 80% of their word 5-gram shingles, Jaccard).
"""
import json, os, re, sys, xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from _common import REPO, save_results
from r02_arabic_polarity import normalize_arabic
sys.stdout.reconfigure(encoding="utf-8")
RAW = os.path.join(REPO, "data", "raw")


def key(t):
    return " ".join(re.findall(r"\w+", normalize_arabic(str(t)).lower()))


def shingles(k):
    w = k.split()
    return {hash(tuple(w[i:i + 5])) for i in range(len(w) - 4)} if len(w) >= 8 else set()


def overlap(a, b):
    """How many texts of b also occur in a."""
    A = set(a); exact = [k in A for k in b]
    idx, S = defaultdict(list), [shingles(k) for k in a]
    for i, s in enumerate(S):
        for h in s: idx[h].append(i)
    near = 0
    for k, e in zip(b, exact):
        s = shingles(k)
        if e or not s: continue
        c = defaultdict(int)
        for h in s:
            for i in idx.get(h, ())[:200]: c[i] += 1
        near += any(n / (len(s) + len(S[i]) - n) >= 0.8 for i, n in c.items())
    return {"n_b": len(b), "exact": int(sum(exact)), "near": int(near), "share": (sum(exact) + near) / len(b)}


def main():
    router = [key(t) for t in pd.read_csv(os.path.join(RAW, "router_dataset.csv"))["text"].dropna()]
    root = ET.parse(os.path.join(RAW, "semeval2016_arabic_hotels_cleaned.xml")).getroot()
    hotels = [key(s.findtext("text")) for s in root.iter("sentence") if s.findtext("text")]
    df = pd.read_csv(os.path.join(RAW, "arabic_100k_reviews.tsv"), sep="\t", names=["label", "text"], header=None)
    df = df[df["label"].isin(["Positive", "Negative"])].reset_index(drop=True)
    pol = [key(t) for t in df["text"]]
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42,
                              stratify=df["label"].map({"Negative": 0, "Positive": 1}))
    res = {"router_in_polarity": overlap(pol, router), "hotels_in_router": overlap(router, hotels),
           "hotels_in_polarity": overlap(pol, hotels),
           "polarity_test_in_train": overlap([pol[i] for i in tr], [pol[i] for i in te])}
    # a hotel sentence can also be part of a longer review
    for n, src in (("router", router), ("polarity", pol)):
        blob = "\n".join(src); long = [h for h in hotels if len(h.split()) >= 5]
        res[f"hotel_sentences_inside_{n}_reviews"] = {"n": len(long), "found": sum(h in blob for h in long)}
    for k, v in res.items(): print(k, v)
    save_results("e16_dataset_overlap", res)


if __name__ == "__main__":
    main()
