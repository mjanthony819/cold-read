"""Cold Read - train the junction turn predictor.

Reads JSONL samples from tools/gen-data.mjs, splits by RUN (not by sample, so
no junction from a run in training can reappear in the test set), trains a
2-hidden-layer MLP with Adam, and reports honest numbers against baselines.

  python3 train/train.py data/samples.jsonl model/turn-net.json docs/metrics.json
"""

import json
import os
import sys

import numpy as np

SEED = 7
H1, H2 = 48, 48
EPOCHS = 70
BATCH = 128
LR = 2e-3
WD = 1e-4


def load(path):
    F, M, Y, RUNS, PERS, EXITS, PREV = [], [], [], [], [], [], []
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            F.append(r["f"])
            M.append(r["mask"])
            Y.append(r["y"])
            RUNS.append(r["run"])
            PERS.append(r["persona"])
            EXITS.append(r["exits"])
            PREV.append(-1 if r["prev"] is None else r["prev"])
    return (np.array(F, dtype=np.float64), np.array(M, dtype=bool),
            np.array(Y, dtype=np.int64), np.array(RUNS), np.array(PERS),
            np.array(EXITS, dtype=np.int64), np.array(PREV, dtype=np.int64))


def softmax_masked(z, mask):
    z = np.where(mask, z, -1e9)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X, mask):
    w1, b1, w2, b2, w3, b3 = params
    a1 = np.maximum(X @ w1.T + b1, 0.0)
    a2 = np.maximum(a1 @ w2.T + b2, 0.0)
    logits = a2 @ w3.T + b3
    return softmax_masked(logits, mask), (a1, a2)


def accuracy(params, X, mask, y):
    p, _ = forward(params, X, mask)
    pred = p.argmax(axis=1)
    return float((pred == y).mean()), p


def init_params(rng, n_in):
    return [
        rng.normal(0, np.sqrt(2.0 / n_in), (H1, n_in)), np.zeros(H1),
        rng.normal(0, np.sqrt(2.0 / H1), (H2, H1)), np.zeros(H2),
        rng.normal(0, np.sqrt(2.0 / H2), (4, H2)), np.zeros(4),
    ]


def train(params, X, mask, y, rng):
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    step = 0
    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            xb, mb, yb = X[idx], mask[idx], y[idx]
            p, (a1, a2) = forward(params, xb, mb)
            onehot = np.zeros_like(p)
            onehot[np.arange(len(yb)), yb] = 1.0
            dlogits = (p - onehot) / len(yb)
            w1, bb1, w2, bb2, w3, bb3 = params
            gw3 = dlogits.T @ a2
            gb3 = dlogits.sum(axis=0)
            da2 = (dlogits @ w3) * (a2 > 0)
            gw2 = da2.T @ a1
            gb2 = da2.sum(axis=0)
            da1 = (da2 @ w2) * (a1 > 0)
            gw1 = da1.T @ xb
            gb1 = da1.sum(axis=0)
            grads = [gw1, gb1, gw2, gb2, gw3, gb3]
            step += 1
            for i, (p_, g_) in enumerate(zip(params, grads)):
                if p_.ndim == 2:
                    g_ = g_ + WD * p_
                m[i] = b1_ * m[i] + (1 - b1_) * g_
                v[i] = b2_ * v[i] + (1 - b2_) * (g_ ** 2)
                mhat = m[i] / (1 - b1_ ** step)
                vhat = v[i] / (1 - b2_ ** step)
                params[i] = p_ - LR * mhat / (np.sqrt(vhat) + eps)
    return params


def baseline_accuracies(Xtr, Mtr, Ytr, Xte, Mte, Yte, EXtr, EXte, PRtr, PRte):
    out = {}

    # uniform over available exits
    avail = Mte.sum(axis=1)
    out["uniform_masked"] = float((1.0 / avail).mean())

    # global turn frequency
    freq = np.bincount(Ytr, minlength=4) + 1.0
    out["global_frequency"] = float(((freq[None, :] * Mte).argmax(axis=1) == Yte).mean())

    # markov: P(turn | previous turn)
    def markov(train_prev, train_y, test_prev, test_mask):
        table = np.ones((5, 4))
        for pv, yy in zip(train_prev, train_y):
            table[pv + 1, yy] += 1
        preds = []
        for pv, mm in zip(test_prev, test_mask):
            row = table[pv + 1] * mm
            preds.append(int(row.argmax()))
        return np.array(preds)

    out["markov_prev_turn"] = float((markov(PRtr, Ytr, PRte, Mte) == Yte).mean())

    # junction-type frequency
    def jtype(train_ex, train_y, test_ex, test_mask):
        table = np.ones((3, 4))
        for ex, yy in zip(train_ex, train_y):
            table[min(2, max(0, ex - 2)), yy] += 1
        preds = []
        for ex, mm in zip(test_ex, test_mask):
            row = table[min(2, max(0, ex - 2))] * mm
            preds.append(int(row.argmax()))
        return np.array(preds)

    out["junction_type_frequency"] = float((jtype(EXtr, Ytr, EXte, Mte) == Yte).mean())
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/samples.jsonl"
    out_model = sys.argv[2] if len(sys.argv) > 2 else "model/turn-net.json"
    out_metrics = sys.argv[3] if len(sys.argv) > 3 else "docs/metrics.json"

    X, M, Y, RUNS, PERS, EXITS, PREV = load(src)
    print(f"samples={len(X)} runs={len(set(RUNS.tolist()))}")

    rng = np.random.default_rng(SEED)
    runs = np.array(sorted(set(RUNS.tolist())))
    rng.shuffle(runs)
    n = len(runs)
    n_tr = int(n * 0.7)
    n_va = int(n * 0.15)
    tr_runs = set(runs[:n_tr].tolist())
    va_runs = set(runs[n_tr:n_tr + n_va].tolist())
    te_runs = set(runs[n_tr + n_va:].tolist())

    def subset(rs):
        m = np.array([r in rs for r in RUNS])
        return X[m], M[m], Y[m], EXITS[m], PREV[m], PERS[m]

    Xtr, Mtr, Ytr, EXtr, PRtr, PEr = subset(tr_runs)
    Xva, Mva, Yva, EXva, PRva, _ = subset(va_runs)
    Xte, Mte, Yte, EXte, PRte, PEte = subset(te_runs)
    print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)}")

    params = init_params(rng, X.shape[1])
    params = train(params, Xtr, Mtr, Ytr, rng)

    va_acc, _ = accuracy(params, Xva, Mva, Yva)
    te_acc, pte = accuracy(params, Xte, Mte, Yte)
    print(f"val_acc={va_acc:.4f} test_acc={te_acc:.4f}")

    bases = baseline_accuracies(Xtr, Mtr, Ytr, Xte, Mte, Yte, EXtr, EXte, PRtr, PRte)

    # calibration on the test split
    conf = pte.max(axis=1)
    bins = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    calib = []
    for lo, hi in bins:
        m = (conf >= lo) & (conf < hi)
        if m.sum() > 0:
            calib.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": int(m.sum()),
                "mean_confidence": float(conf[m].mean()),
                "accuracy": float((pte.argmax(axis=1)[m] == Yte[m]).mean()),
            })

    # confusion matrix
    pred = pte.argmax(axis=1)
    cm = np.zeros((4, 4), dtype=int)
    for t, q in zip(Yte, pred):
        cm[t, q] += 1

    # transfer: accuracy per persona, all personas were in training, so this is
    # a within-distribution check, not a generalisation claim.
    per_persona = {}
    for persona in sorted(set(PEte.tolist())):
        m = PEte == persona
        per_persona[persona] = {
            "samples": int(m.sum()),
            "accuracy": float((pred[m] == Yte[m]).mean()),
        }

    meta = {
        "trained_on": os.path.basename(src),
        "samples_train": int(len(Xtr)),
        "samples_test": int(len(Xte)),
        "runs_train": len(tr_runs),
        "runs_test": len(te_runs),
        "epochs": EPOCHS,
        "hidden": [H1, H2],
        "features": int(X.shape[1]),
        "val_accuracy": va_acc,
        "test_accuracy": te_acc,
        "baselines": bases,
        "note": "Trained and tested on scripted drivers with fixed habits. The test split holds out whole runs, not samples. This measures how well the net learns driver habits; it is not a claim about human players.",
    }

    model = {
        "in": int(X.shape[1]), "h1": H1, "h2": H2,
        "w1": params[0].round(5).tolist(), "b1": params[1].round(5).tolist(),
        "w2": params[2].round(5).tolist(), "b2": params[3].round(5).tolist(),
        "w3": params[4].round(5).tolist(), "b3": params[5].round(5).tolist(),
        "meta": meta,
    }
    os.makedirs(os.path.dirname(out_model), exist_ok=True)
    with open(out_model, "w") as fh:
        json.dump(model, fh)

    metrics = {
        "meta": meta,
        "calibration": calib,
        "confusion": {"rows_true_left_straight_right_uturn": cm.tolist()},
        "per_persona_test": per_persona,
        "turn_distribution_test": np.bincount(Yte, minlength=4).tolist(),
    }
    os.makedirs(os.path.dirname(out_metrics), exist_ok=True)
    with open(out_metrics, "w") as fh:
        json.dump(metrics, fh, indent=2)

    print(json.dumps({"test_accuracy": te_acc, "baselines": bases, "per_persona": per_persona}, indent=2))
    print(f"wrote {out_model} and {out_metrics}")


if __name__ == "__main__":
    main()
