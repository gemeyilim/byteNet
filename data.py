import gzip
import os
import struct
import urllib.request

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mnist.npz")

_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist",
    "https://storage.googleapis.com/cvdf-datasets/mnist",
]

_TRAIN_IMG = "train-images-idx3-ubyte"
_TRAIN_LBL = "train-labels-idx1-ubyte"
_TEST_IMG = "t10k-images-idx3-ubyte"
_TEST_LBL = "t10k-labels-idx1-ubyte"


def _download(name):
    last_err = None
    for base in _MIRRORS:
        url = f"{base}/{name}.gz"
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            return gzip.decompress(data)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"failed to download {name}: {last_err}")


def _read_images(buf):
    magic, n, h, w = struct.unpack(">IIII", buf[:16])
    assert magic == 2051, f"bad magic {magic}"
    arr = np.frombuffer(buf[16:], dtype=np.uint8).reshape(n, h * w)
    return arr


def _read_labels(buf):
    magic, n = struct.unpack(">II", buf[:8])
    assert magic == 2049, f"bad magic {magic}"
    return np.frombuffer(buf[8:], dtype=np.uint8)


def _load_raw():
    X_tr = _read_images(_download(_TRAIN_IMG))
    y_tr = _read_labels(_download(_TRAIN_LBL))
    X_te = _read_images(_download(_TEST_IMG))
    y_te = _read_labels(_download(_TEST_LBL))
    return X_tr, y_tr, X_te, y_te


def get_mnist():
    if not os.path.exists(CACHE):
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        X_tr, y_tr, X_te, y_te = _load_raw()
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(X_tr))
        X_tr, y_tr = X_tr[perm], y_tr[perm]
        n_val = 6000
        X_val, y_val = X_tr[:n_val], y_tr[:n_val]
        X_train, y_train = X_tr[n_val:], y_tr[n_val:]
        np.savez(CACHE, X_train=X_train, y_train=y_train,
                 X_val=X_val, y_val=y_val,
                 X_test=X_te, y_test=y_te)
    d = np.load(CACHE)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    d = get_mnist()
    for k, v in d.items():
        print(f"{k:8s} shape={v.shape} dtype={v.dtype} min={v.min()} max={v.max()}")
    print(f"\nlabel balance (train): {np.bincount(d['y_train'])}")
