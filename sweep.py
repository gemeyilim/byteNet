import os
import sys
import time
import json
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from data import get_mnist

SWEEP_DIR = os.path.join(HERE, "results")

CLIP = 127
IMG = 28

CODE_BY_LEVEL = np.array([15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int8)
LEVEL = np.empty(16, dtype=np.int8)
for _i, _c in enumerate(CODE_BY_LEVEL):
    LEVEL[_c] = _i
LEVEL[8] = LEVEL[0]
INIT_CODES = np.array([0, 1, 2, 3, 4, 9, 10, 11, 12], dtype=np.int8)


def decode(codes):
    mag = (codes & 7).astype(np.float64)
    sgn = np.where(codes & 8, -1.0, 1.0)
    return np.where(mag == 0, 0.0, sgn * np.power(2.0, mag - 4))


def step_code(val, direction):
    lvl = int(LEVEL[int(val)])
    nl = min(14, max(0, lvl + direction))
    return int(CODE_BY_LEVEL[nl])


def softmax_ce(out, y):
    z = out - out.max(axis=1, keepdims=True)
    e = np.exp(z)
    sm = e / e.sum(axis=1, keepdims=True)
    loss = -np.log(sm[np.arange(len(y)), y] + 1e-12).mean()
    grad = sm.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad


def top_votes(grads, K=64):
    names = list(grads.keys())
    flats = [np.abs(grads[n]).ravel() for n in names]
    sizes = [f.size for f in flats]
    allabs = np.concatenate(flats)
    K = min(K, allabs.size)
    top = np.argpartition(allabs, -K)[-K:]
    top = top[np.argsort(allabs[top])[::-1]]
    bounds = [0]
    for s in sizes:
        bounds.append(bounds[-1] + s)
    out = []
    for gi in top:
        for bi in range(len(names)):
            if gi < bounds[bi + 1]:
                out.append((float(allabs[gi]), names[bi], int(gi - bounds[bi])))
                break
    return out


class Net:
    def __init__(self, KS, DW, RCFG):
        assert KS in (3, 4, 5)
        assert RCFG in ("direct", "h4", "h9")
        self.KS = KS
        self.DW = DW
        self.RCFG = RCFG
        self.kerns = self._build_kernels()
        self.sh = self.sw = 2
        oh = (IMG - KS) // self.sh + 1
        ow = (IMG - KS) // self.sw + 1
        self.SP = oh * ow
        self.NB = 4
        self.concat_w = self.NB * DW
        self.hidden = None if RCFG == "direct" else (4 if RCFG == "h4" else 9)
        self.specs = [(f"d{bi}", (self.SP, DW)) for bi in range(self.NB)]
        if self.hidden:
            self.specs.append(("h1", (self.concat_w, self.hidden)))
        readin_w = self.concat_w if not self.hidden else self.hidden
        self.specs.append(("cOut", (readin_w, 10)))
        self.param_names = [n for n, _ in self.specs]
        self.knames = [f"kc{bi}" for bi in range(self.NB)] + \
                      [f"kd{bi}" for bi in range(self.NB)] + \
                      (["kh1"] if self.hidden else []) + ["kout"]
        self.kinit = {}
        for bi in range(self.NB):
            self.kinit[f"kc{bi}"] = 6
            self.kinit[f"kd{bi}"] = 6
        if self.hidden:
            self.kinit["kh1"] = 6
        self.kinit["kout"] = 4

    def _build_kernels(self):
        KS = self.KS
        v = np.zeros((KS, KS)); v[:, 0] = 8
        h = np.zeros((KS, KS)); h[0, :] = 8
        d1 = np.zeros((KS, KS)); np.fill_diagonal(d1, 8)
        d2 = np.zeros((KS, KS))
        for i in range(KS):
            d2[i, KS - 1 - i] = 8
        return [v, h, d1, d2]

    def tag(self):
        return f"k{self.KS}_d{self.DW}_{self.RCFG}"

    def n_params(self):
        return int(sum(np.prod(s) for _, s in self.specs))

    def init_params(self, seed=0):
        rng = np.random.default_rng(seed)
        return {n: rng.choice(INIT_CODES, size=s).astype(np.int8) for n, s in self.specs}

    def init_k(self):
        return dict(self.kinit)

    def _im2col(self, img):
        B, H, W = img.shape
        KS = self.KS
        sh, sw = self.sh, self.sw
        oh = (H - KS) // sh + 1
        ow = (W - KS) // sw + 1
        col = np.empty((B, KS * KS, oh * ow), dtype=np.float64)
        idx = 0
        for di in range(KS):
            for dj in range(KS):
                col[:, idx, :] = img[:, di:di + sh * oh:sh, dj:dj + sw * ow:sw].reshape(B, -1)
                idx += 1
        return col

    def _cols(self, Xb):
        B = Xb.shape[0]
        Ximg = Xb.reshape(B, IMG, IMG).astype(np.float64)
        return self._im2col(Ximg)

    def _branch_forward(self, p, K, bi, col):
        kern = self.kerns[bi].reshape(-1)
        acc_conv = np.einsum("p,bps->bs", kern, col)
        pre_conv = acc_conv / float(1 << K[f"kc{bi}"])
        h = np.clip(pre_conv, -CLIP, CLIP)
        dw = decode(p[f"d{bi}"])
        acc_dense = h @ dw
        pre_dense = acc_dense / float(1 << K[f"kd{bi}"])
        out_i = np.clip(pre_dense, -CLIP, CLIP)
        return out_i, h, pre_conv, pre_dense

    def _readout_forward(self, p, K, concat):
        if self.hidden:
            h1w = decode(p["h1"])
            acc_h = concat @ h1w
            pre_h = acc_h / float(1 << K["kh1"])
            h_out = np.clip(pre_h, -CLIP, CLIP)
            readin = h_out
        else:
            pre_h = None
            h_out = None
            readin = concat
        cw = decode(p["cOut"])
        acc_out = readin @ cw
        pre_out = acc_out / float(1 << K["kout"])
        out = np.clip(pre_out, -CLIP, CLIP)
        return out, readin, pre_out, pre_h, h_out

    def forward(self, p, K, X):
        col = self._cols(X)
        outs = []
        bc = []
        for bi in range(self.NB):
            out_i, h, pre_conv, pre_dense = self._branch_forward(p, K, bi, col)
            outs.append(out_i)
            bc.append((h, pre_conv, pre_dense, out_i))
        concat = np.concatenate(outs, axis=1)
        out, readin, pre_out, pre_h, h_out = self._readout_forward(p, K, concat)
        return {"out": out, "col": col, "branches": bc, "concat": concat,
                "readin": readin, "pre_out": pre_out, "pre_h": pre_h, "h_out": h_out}

    def backward(self, p, K, c, grad_out):
        g_pre_out = grad_out * (np.abs(c["pre_out"]) < CLIP).astype(np.float64)
        g_acc_out = g_pre_out / float(1 << K["kout"])
        cw = decode(p["cOut"])
        g_cOut = c["readin"].T @ g_acc_out
        g_readin = g_acc_out @ cw.T
        grads = {"cOut": g_cOut}
        if self.hidden:
            g_pre_h = g_readin * (np.abs(c["pre_h"]) < CLIP).astype(np.float64)
            g_acc_h = g_pre_h / float(1 << K["kh1"])
            h1w = decode(p["h1"])
            grads["h1"] = c["concat"].T @ g_acc_h
            g_concat = g_acc_h @ h1w.T
        else:
            g_concat = g_readin
        for bi in range(self.NB):
            h, pre_conv, pre_dense, out_i = c["branches"][bi]
            g_out_i = g_concat[:, bi * self.DW:(bi + 1) * self.DW]
            g_pre_dense = g_out_i * (np.abs(pre_dense) < CLIP).astype(np.float64)
            g_acc_dense = g_pre_dense / float(1 << K[f"kd{bi}"])
            grads[f"d{bi}"] = h.T @ g_acc_dense
        return grads

    def train_round(self, p, K, X, y, Ktop=64, batch=256, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        sel = rng.choice(len(X), batch, replace=False)
        Xb, yb = X[sel], y[sel]
        col = self._cols(Xb)
        outs = []
        bc = []
        for bi in range(self.NB):
            out_i, h, pre_conv, pre_dense = self._branch_forward(p, K, bi, col)
            outs.append(out_i)
            bc.append((h, pre_conv, pre_dense, out_i))
        concat = np.concatenate(outs, axis=1)
        out, readin, pre_out, pre_h, h_out = self._readout_forward(p, K, concat)
        base_loss, grad_out = softmax_ce(out, yb)
        cache = {"col": col, "branches": bc, "concat": concat, "readin": readin,
                 "pre_out": pre_out, "pre_h": pre_h, "h_out": h_out}
        grads = self.backward(p, K, cache, grad_out)
        votes = top_votes(grads, Ktop)

        accepted = 0
        for _, name, fi in votes:
            gs = float(np.sign(grads[name].ravel()[fi]))
            direction = -int(gs)
            if direction == 0:
                continue
            old = int(p[name].ravel()[fi])
            new = step_code(old, direction)
            if new == old:
                continue
            p[name].ravel()[fi] = new

            if name == "cOut":
                new_out, new_readin, new_pre_out, _, _ = self._readout_forward(p, K, concat)
                new_loss, _ = softmax_ce(new_out, yb)
                if new_loss < base_loss:
                    out = new_out; readin = new_readin; pre_out = new_pre_out
                    base_loss = new_loss; accepted += 1
                else:
                    p[name].ravel()[fi] = old
            elif name == "h1":
                new_out, new_readin, new_pre_out, new_pre_h, new_h_out = self._readout_forward(p, K, concat)
                new_loss, _ = softmax_ce(new_out, yb)
                if new_loss < base_loss:
                    out = new_out; readin = new_readin; pre_out = new_pre_out
                    pre_h = new_pre_h; h_out = new_h_out
                    base_loss = new_loss; accepted += 1
                else:
                    p[name].ravel()[fi] = old
            else:
                bi = int(name[1])
                old_out_i = outs[bi]
                new_out_i, new_h, new_pc, new_pd = self._branch_forward(p, K, bi, col)
                outs[bi] = new_out_i
                new_concat = np.concatenate(outs, axis=1)
                new_out, new_readin, new_pre_out, new_pre_h, new_h_out = self._readout_forward(p, K, new_concat)
                new_loss, _ = softmax_ce(new_out, yb)
                if new_loss < base_loss:
                    bc[bi] = (new_h, new_pc, new_pd, new_out_i)
                    concat = new_concat; out = new_out; readin = new_readin
                    pre_out = new_pre_out; pre_h = new_pre_h; h_out = new_h_out
                    base_loss = new_loss; accepted += 1
                else:
                    p[name].ravel()[fi] = old
                    outs[bi] = old_out_i
        return base_loss, accepted

    def k_sweep(self, p, K, X, y, batch=512, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        sel = rng.choice(len(X), batch, replace=False)
        Xb, yb = X[sel], y[sel]
        out = self.forward(p, K, Xb)["out"]
        base_loss, _ = softmax_ce(out, yb)
        moves = []
        for kn in self.knames:
            kold = K[kn]
            best_loss = base_loss
            best_k = kold
            for cand in (kold - 1, kold + 1):
                if cand < 0:
                    continue
                K[kn] = cand
                out = self.forward(p, K, Xb)["out"]
                loss, _ = softmax_ce(out, yb)
                if loss < best_loss:
                    best_loss = loss
                    best_k = cand
            K[kn] = best_k
            if best_k != kold:
                base_loss = best_loss
                moves.append((kn, kold, best_k))
        return base_loss, moves

    def accuracy(self, p, K, X, y, batch=2000):
        correct = 0
        for i in range(0, len(X), batch):
            c = self.forward(p, K, X[i:i + batch])
            correct += np.sum(c["out"].argmax(axis=1) == y[i:i + batch])
        return correct / len(X)

    def save(self, p, K, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d = {n: p[n] for n in self.param_names}
        for kn in self.knames:
            d[kn] = np.array([K[kn]], dtype=np.int8)
        d["_meta"] = np.array([self.KS, self.DW, {"direct": 0, "h4": 1, "h9": 2}[self.RCFG]], dtype=np.int8)
        np.savez(path, **d)

    def load(self, path):
        d = np.load(path)
        p = {n: d[n] for n in self.param_names}
        K = {kn: int(d[kn][0]) for kn in self.knames}
        return p, K

    def diagnose(self, p, K, X):
        c = self.forward(p, K, X[:2000])
        sat = []
        for bi in range(self.NB):
            _, pre_conv, pre_dense, _ = c["branches"][bi]
            sat.append((f"b{bi}", np.mean(np.abs(pre_conv) >= CLIP) * 100,
                        np.mean(np.abs(pre_dense) >= CLIP) * 100))
        print("  " + "  ".join(f"{n}:conv{s:.0f}%/dense{s2:.0f}%" for n, s, s2 in sat))
        print(f"  pre_out[{c['pre_out'].min():.0f},{c['pre_out'].max():.0f}] sat{np.mean(np.abs(c['pre_out'])>=CLIP)*100:.0f}%")
        print("  k: " + " ".join(f"{kn}={K[kn]}" for kn in self.knames))


def train_one(net, Xtr, ytr, Xva, yva, rounds=2000, verbose=True, tag=""):
    p = net.init_params(0)
    K = net.init_k()
    rng = np.random.default_rng(2)
    krng = np.random.default_rng(9)
    best_va = -1.0
    best_p = None
    best_K = None
    t0 = time.time()
    for r in range(rounds):
        loss, kept = net.train_round(p, K, Xtr, ytr, Ktop=64, batch=256, rng=rng)
        if r % 50 == 49:
            net.k_sweep(p, K, Xtr, ytr, batch=512, rng=krng)
        if r % 25 == 24:
            va = net.accuracy(p, K, Xva, yva)
            if va > best_va:
                best_va = va
                best_p = {n: p[n].copy() for n in p}
                best_K = dict(K)
            if verbose and (r % 200 == 199 or r >= rounds - 5):
                el = time.time() - t0
                print(f"   [{tag}] r{r+1:4d} loss={loss:.4f} kept={kept:2d} val={va:.4f} best={best_va:.4f} ({el:.0f}s)", flush=True)
    final_va = net.accuracy(p, K, Xva, yva)
    return best_va, final_va, best_p, best_K, time.time() - t0


CONFIGS = [(ks, dw, r) for ks in (4, 3, 5)
           for dw in (4, 9, 2, 16)
           for r in ("direct", "h4", "h9")]


def main():
    outdir = SWEEP_DIR
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, "results.csv")
    with open(csv_path, "w") as f:
        f.write("tag,ks,dw,rcfg,nparams,best_val,final_val,time_s,k_final\n")

    d = get_mnist()
    Xtr, ytr = d["X_train"], d["y_train"].astype(np.int64)
    Xva, yva = d["X_val"], d["y_val"].astype(np.int64)

    print(f"SWEEP: {len(CONFIGS)} configs x 2000 rounds  ->  {outdir}", flush=True)
    print(f"order: KS in [4,3,5] x DW in [4,9,2,16] x RCFG in [direct,h4,h9]", flush=True)
    print(f"baselines: conv13k=87.03% (1680w)  conv9k=86.33% (5580w)", flush=True)

    global_best = (-1.0, None, None, None)
    t_start = time.time()
    for ci, (ks, dw, rcfg) in enumerate(CONFIGS):
        net = Net(ks, dw, rcfg)
        tag = net.tag()
        npar = net.n_params()
        print(f"\n[{ci+1:2d}/{len(CONFIGS)}] {tag}  params={npar}  hidden={net.hidden}", flush=True)
        try:
            best_va, final_va, p, K, el = train_one(net, Xtr, ytr, Xva, yva, rounds=2000, verbose=True, tag=tag)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  !! FAILED {tag}: {e}", flush=True)
            with open(csv_path, "a") as f:
                f.write(f"{tag},{ks},{dw},{rcfg},{npar},ERROR,ERROR,0,\n")
            continue
        ckpt = os.path.join(outdir, f"{tag}.npz")
        net.save(p, K, ckpt)
        kstr = ";".join(f"{kn}={K[kn]}" for kn in net.knames)
        with open(csv_path, "a") as f:
            f.write(f"{tag},{ks},{dw},{rcfg},{npar},{best_va:.4f},{final_va:.4f},{el:.0f},{kstr}\n")
        print(f"  => {tag} best={best_va*100:.2f}% final={final_va*100:.2f}% ({el:.0f}s) saved", flush=True)
        if best_va > global_best[0]:
            global_best = (best_va, tag, ckpt, dict(net.__dict__))
            shutil.copyfile(ckpt, os.path.join(outdir, "BEST.npz"))
            print(f"  *** NEW GLOBAL BEST {best_va*100:.2f}% ({tag}) ***", flush=True)
        beep = os.system("beepa chime 2>/dev/null")
        elapsed = time.time() - t_start
        remaining = len(CONFIGS) - ci - 1
        avg = elapsed / (ci + 1)
        print(f"  [progress {ci+1}/{len(CONFIGS)}] {elapsed:.0f}s elapsed, ~{avg*remaining:.0f}s remaining (avg {avg:.0f}s/config)", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("SWEEP COMPLETE", flush=True)
    print("=" * 60, flush=True)
    bv, btag, bckpt, _ = global_best
    print(f"GLOBAL BEST: {btag} = {bv*100:.2f}%", flush=True)
    print(f"checkpoint: {bckpt}", flush=True)

    import csv as csvmod
    rows = []
    with open(csv_path) as f:
        rdr = csvmod.DictReader(f)
        for row in rdr:
            if row["best_val"] not in ("ERROR",):
                row["best_val"] = float(row["best_val"])
                row["nparams"] = int(row["nparams"])
                rows.append(row)
    rows.sort(key=lambda r: -r["best_val"])
    print("\nTOP 10 by val acc:", flush=True)
    print(f"{'rank':4} {'tag':16} {'params':>7} {'val%':>7}", flush=True)
    for i, r in enumerate(rows[:10]):
        print(f"{i+1:<4} {r['tag']:16} {r['nparams']:>7} {r['best_val']*100:>6.2f}", flush=True)
    print("\nTOP 5 by params/acc efficiency (acc% per 100 params):", flush=True)
    rows.sort(key=lambda r: -(r["best_val"] * 100 / r["nparams"]))
    print(f"{'rank':4} {'tag':16} {'params':>7} {'val%':>7} {'acc/100p':>8}", flush=True)
    for i, r in enumerate(rows[:5]):
        print(f"{i+1:<4} {r['tag']:16} {r['nparams']:>7} {r['best_val']*100:>6.2f} {r['best_val']*100/r['nparams']:>8.3f}", flush=True)
    os.system("beepa powerup 2>/dev/null")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        d = get_mnist()
        Xtr, ytr = d["X_train"], d["y_train"].astype(np.int64)
        Xva, yva = d["X_val"], d["y_val"].astype(np.int64)
        for ks, dw, rcfg in [(3, 2, "direct"), (4, 9, "h9"), (5, 16, "h4")]:
            net = Net(ks, dw, rcfg)
            p = net.init_params(0)
            K = net.init_k()
            print(f"CHECK {net.tag()} params={net.n_params()} knames={net.knames} SP={net.SP} concat_w={net.concat_w} hidden={net.hidden}")
            c = net.forward(p, K, Xtr[:8])
            y = ytr[:8]
            loss, go = softmax_ce(c["out"], y)
            grads = net.backward(p, K, c, go)
            for n in net.param_names:
                print(f"   {n:5} shape={p[n].shape} grad_norm={np.linalg.norm(grads[n]):.4f}")
            print(f"   out[{c['out'].min():.2f},{c['out'].max():.2f}] loss={loss:.4f}")
            best_va, final_va, _, _, el = train_one(net, Xtr, ytr, Xva, yva, rounds=300, verbose=False, tag=net.tag())
            print(f"   300-round quick val={best_va*100:.2f}% ({el:.0f}s)")
    else:
        main()
