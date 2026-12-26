"""From the stored e18 predictions: Arabic confusion matrix (preview) and sentence-bootstrap CIs for macro-F1 differences."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from _common import RESULTS_DIR, save_results

out = {}
for lang in ("arabic", "english"):
    d = np.load(os.path.join(RESULTS_DIR, f"e18_oof_{lang}.npz"))
    y, g = d["y"] == "positive", d["group"]
    n = g.max() + 1
    def cells(p):   # per-sentence counts of the four confusion cells
        return np.stack([np.bincount(g, (y == t) & (p == q), minlength=n) for t in (0, 1) for q in (0, 1)], 1)
    def mf1(c):
        tn, fp, fn, tp = c.T
        return (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2
    C = {k: cells(d[k] == "positive") for k in d.files if k not in ("y", "group")}
    rng = np.random.RandomState(42)
    draws = [rng.randint(0, n, n) for _ in range(2000)]
    B = {k: mf1(np.array([c[s].sum(0) for s in draws])) for k, c in C.items()}
    ref = "Stacking_Ensemble"
    out[lang] = {k: {"macro_f1": float(mf1(C[k].sum(0)[None])[0]), "stacking_minus_this_ci95":
                 np.percentile(B[ref] - B[k], [2.5, 97.5]).tolist()} for k in C}
    print(lang, json.dumps(out[lang], indent=1))
    if lang == "arabic":
        cm = C[ref].sum(0).reshape(2, 2).astype(int); print(cm)
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Negative", "Positive"]); ax.set_yticks([0, 1], ["Negative", "Positive"], rotation=90, va="center")
        ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); fig.colorbar(im, label="Aspects")
        fig.tight_layout(); fig.savefig(os.path.join(RESULTS_DIR, "figures", "e18_arabic_sentiment_confusion_matrix.png"), dpi=300)
save_results("e18_macro_f1_bootstrap", out)
