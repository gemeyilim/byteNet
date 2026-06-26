import os
import sys
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
RESULTS_CSV = os.path.join(HERE, "results.csv")
import sweep as S
from sweep import Net, softmax_ce

d = S.get_mnist()
Xtr, ytr = d["X_train"], d["y_train"].astype(np.int64)
Xva, yva = d["X_val"], d["y_val"].astype(np.int64)

TAGS = ["k5_d4_direct", "k5_d2_direct"]


def load_checkpoint(tag):
    parts = tag.split("_")
    ks = int(parts[0][1]); dw = int(parts[1][1:]); rcfg = parts[2]
    net = Net(ks, dw, rcfg)
    alias = {"k5_d4_direct": "best_mnist_k5d4.npz", "k5_d2_direct": "k5_d2_direct.npz"}
    ckpt = os.path.join(CKPT_DIR, alias.get(tag, f"{tag}.npz"))
    p, K = net.load(ckpt)
    return net, p, K


def acc_and_pred(model, p, K, X):
    pred = []
    for i in range(0, len(X), 2000):
        c = model.forward(p, K, X[i:i + 2000])
        pred.append(c["out"].argmax(axis=1))
    pred = np.concatenate(pred)
    return pred


print("=== VERIFY TOP CONFIGS ===", flush=True)
for tag in TAGS:
    m, p, K = load_checkpoint(tag)
    va = m.accuracy(p, K, Xva, yva)
    ta = m.accuracy(p, K, Xtr, ytr)
    print(f"  {tag:16} val={va*100:.2f}%  train={ta*100:.2f}%  params={m.n_params()}", flush=True)


print("\n=== DIAGNOSE CHAMPION k5_d4_direct ===", flush=True)
net, p, K = load_checkpoint("k5_d4_direct")
net.diagnose(p, K, Xtr[:2000])


print("\n=== SWEEP HEATMAP DATA ===", flush=True)
acc_grid = {}
with open(RESULTS_CSV) as f:
    for row in csv.DictReader(f):
        if row["best_val"] == "ERROR":
            continue
        ks = int(row["ks"]); dw = int(row["dw"]); rcfg = row["rcfg"]
        acc_grid[(ks, dw, rcfg)] = float(row["best_val"]) * 100

KS_LIST = [3, 4, 5]; DW_LIST = [2, 4, 9, 16]; RCFG_LIST = ["direct", "h4", "h9"]
best_over_readout = np.full((len(KS_LIST), len(DW_LIST)), np.nan)
for i, ks in enumerate(KS_LIST):
    for j, dw in enumerate(DW_LIST):
        vals = [acc_grid.get((ks, dw, rc), np.nan) for rc in RCFG_LIST]
        best_over_readout[i, j] = np.nanmax(vals)


def fwd(model, p, K, X, idx):
    return model.forward(p, K, X[idx:idx+1])


champ_pred = acc_and_pred(net, p, K, Xva)
champ_cm = np.zeros((10, 10), int)
for t, pr in zip(yva, champ_pred):
    champ_cm[t, pr] += 1
champ_acc = (champ_pred == yva).mean()
wrong_idx = np.where(champ_pred != yva)[0]
correct_idx = np.where(champ_pred == yva)[0]

fig = plt.figure(figsize=(22, 14))

ax1 = plt.subplot(2, 3, 1)
im = ax1.imshow(best_over_readout, cmap="RdYlGn", aspect="auto", vmin=80, vmax=89)
ax1.set_xticks(range(len(DW_LIST))); ax1.set_xticklabels(DW_LIST)
ax1.set_yticks(range(len(KS_LIST))); ax1.set_yticklabels(KS_LIST)
ax1.set_xlabel("dense width"); ax1.set_ylabel("kernel size")
ax1.set_title("Best val acc % over readout configs\n(any readout)")
for i in range(len(KS_LIST)):
    for j in range(len(DW_LIST)):
        v = best_over_readout[i, j]
        ax1.text(j, i, f"{v:.1f}", ha="center", va="center",
                 color="black", fontsize=11, fontweight="bold")
plt.colorbar(im, ax=ax1, fraction=0.046)

ax2 = plt.subplot(2, 3, 2)
readout_grid = {}
for rc in RCFG_LIST:
    readout_grid[rc] = np.array([[acc_grid.get((ks, dw, rc), np.nan) for dw in DW_LIST] for ks in KS_LIST])
gap = readout_grid["direct"] - readout_grid["h9"]
im2 = ax2.imshow(gap, cmap="RdBu", aspect="auto", vmin=-14, vmax=14)
ax2.set_xticks(range(len(DW_LIST))); ax2.set_xticklabels(DW_LIST)
ax2.set_yticks(range(len(KS_LIST))); ax2.set_yticklabels(KS_LIST)
ax2.set_xlabel("dense width"); ax2.set_ylabel("kernel size")
ax2.set_title("direct − h9  (blue = direct better)\nswept readout gap")
for i in range(len(KS_LIST)):
    for j in range(len(DW_LIST)):
        v = gap[i, j]
        ax2.text(j, i, f"{v:+.1f}", ha="center", va="center",
                 color="white" if abs(v) > 8 else "black", fontsize=10)
plt.colorbar(im2, ax=ax2, fraction=0.046)

ax3 = plt.subplot(2, 3, 3)
ax3.imshow(champ_cm, cmap="Blues")
ax3.set_xticks(range(10)); ax3.set_yticks(range(10))
ax3.set_xlabel("pred"); ax3.set_ylabel("true")
ax3.set_title(f"CHAMPION k5_d4_direct\nval={champ_acc*100:.2f}% (2464w)")
for r in range(10):
    for c in range(10):
        v = champ_cm[r, c]
        ax3.text(c, r, v, ha="center", va="center",
                 color="white" if v > champ_cm.max()/2 else "black", fontsize=7)

ax4 = plt.subplot(2, 3, 4)
all_acc = np.array([acc_grid.get((ks, dw, rc), np.nan)
                    for ks in KS_LIST for dw in DW_LIST for rc in RCFG_LIST])
all_params = np.array([Net(ks, dw, rc).n_params()
                       for ks in KS_LIST for dw in DW_LIST for rc in RCFG_LIST])
colors = {"direct": "tab:red", "h4": "tab:orange", "h9": "tab:blue"}
for ri, rc in enumerate(RCFG_LIST):
    mask = np.array([rc] * len(all_params)) == rc
    pts = np.array([acc_grid.get((ks, dw, rc), np.nan)
                    for ks in KS_LIST for dw in DW_LIST for rc0 in [rc]
                    for dw2 in [dw]])
accs = []; pars = []; rcs = []
for ks in KS_LIST:
    for dw in DW_LIST:
        for rc in RCFG_LIST:
            v = acc_grid.get((ks, dw, rc), np.nan)
            if not np.isnan(v):
                accs.append(v); pars.append(Net(ks, dw, rc).n_params()); rcs.append(rc)
accs = np.array(accs); pars = np.array(pars); rcs = np.array(rcs)
for rc, col in colors.items():
    m = rcs == rc
    ax4.scatter(pars[m], accs[m], c=col, label=rc, s=60, alpha=0.75, edgecolors="black", linewidths=0.5)
ax4.axhline(87.03, ls="--", color="green", alpha=0.6, label="conv13k 87.03% (1680w)")
ax4.axhline(86.33, ls="--", color="purple", alpha=0.5, label="conv9k 86.33%")
ax4.set_xscale("log"); ax4.set_xlabel("params (log)"); ax4.set_ylabel("val acc %")
ax4.set_title("params vs acc, colored by readout")
ax4.legend(fontsize=8); ax4.grid(alpha=0.3)

ax5 = plt.subplot(2, 3, 5)
rec = champ_cm.diagonal() / champ_cm.sum(1) * 100
bars = ax5.bar(range(10), rec, color="tab:red", alpha=0.8)
for i, b in enumerate(bars):
    ax5.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{rec[i]:.0f}",
             ha="center", fontsize=8)
ax5.set_xticks(range(10)); ax5.set_ylim(0, 105)
ax5.set_xlabel("digit"); ax5.set_ylabel("recall %")
ax5.set_title("champion per-class recall"); ax5.grid(alpha=0.3, axis="y")

def show_sample(ax, idx, title):
    img = Xva[idx].reshape(28, 28)
    ax.imshow(img, cmap="gray_r")
    c = fwd(net, p, K, Xva, idx)
    pred = c["out"].argmax()
    ax.set_title(f"{title}\ntrue={yva[idx]} pred={pred}")
    ax.axis("off")
worst_classes = np.argsort(rec)[:3]
shown_wrong = []
for wi in wrong_idx:
    if yva[wi] in worst_classes and len(shown_wrong) < 1:
        shown_wrong.append(wi)
ax6 = plt.subplot(2, 3, 6)
show_sample(ax6, shown_wrong[0] if shown_wrong else wrong_idx[0],
            "hardest-class error")

plt.tight_layout()
out = os.path.join(HERE, "sweep-analysis.png")
plt.savefig(out, dpi=110, bbox_inches="tight")
print(f"saved {out}", flush=True)

print("\n=== PER-CLASS RECALL (champion) ===", flush=True)
for i in range(10):
    err = champ_cm[i].sum() - champ_cm[i, i]
    print(f"  {i}: recall={rec[i]:.1f}%  errors={err}  top-conf={np.argsort(champ_cm[i])[-2] if champ_cm[i].sum()-champ_cm[i,i]>0 else '-'}", flush=True)
