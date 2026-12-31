import gzip
import struct
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MIRRORS = {
    "mnist": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
    ],
    "fashion_mnist": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    ],
}

IDX_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download_file(filename, dest, mirrors):
    errors = []
    for base_url in mirrors:
        url = base_url.rstrip("/") + "/" + filename
        try:
            print(f"Downloading {url} -> {dest}")
            urllib.request.urlretrieve(url, dest)
            return
        except (urllib.error.URLError, OSError) as err:
            errors.append(f"{url}: {err}")
            if dest.exists():
                dest.unlink()
    raise RuntimeError(f"Failed to download '{filename}' from all mirrors:\n" + "\n".join(errors))


def _read_images(gz_path):
    with gzip.open(gz_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected IDX image magic number {magic} in {gz_path}.")
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    return raw.reshape(n, 1, rows, cols).astype(np.float32) / np.float32(255.0)


def _read_labels(gz_path):
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected IDX label magic number {magic} in {gz_path}.")
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    return raw.reshape(n).astype(np.int64)


def download_idx_dataset(name="mnist", data_dir="data"):
    if name not in MIRRORS:
        raise ValueError(f"Unknown dataset '{name}'. Supported: {sorted(MIRRORS.keys())}.")
    cache_dir = Path(data_dir) / name
    cache_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for key, filename in IDX_FILES.items():
        path = cache_dir / filename
        if not path.exists():
            _download_file(filename, path, MIRRORS[name])
        paths[key] = path

    X_train = _read_images(paths["train_images"])
    y_train = _read_labels(paths["train_labels"])
    X_test = _read_images(paths["test_images"])
    y_test = _read_labels(paths["test_labels"])
    return X_train, y_train, X_test, y_test


def _make_splits(name, data_dir="data", val_size=5000, flatten=True, normalize=True, seed=42):
    X_full, y_full, X_test, y_test = download_idx_dataset(name=name, data_dir=data_dir)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_full))
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]

    X_train = X_full[train_idx]
    y_train = y_full[train_idx]
    X_val = X_full[val_idx]
    y_val = y_full[val_idx]

    # Compute stats on train only so val/test don't leak in.
    mean = float(X_train.mean())
    std = float(X_train.std())
    if normalize:
        X_train = ((X_train - mean) / (std + 1e-8)).astype(np.float32, copy=False)
        X_val = ((X_val - mean) / (std + 1e-8)).astype(np.float32, copy=False)
        X_test = ((X_test - mean) / (std + 1e-8)).astype(np.float32, copy=False)

    if flatten:
        X_train = X_train.reshape(len(X_train), -1)
        X_val = X_val.reshape(len(X_val), -1)
        X_test = X_test.reshape(len(X_test), -1)

    return {
        "X_train": np.ascontiguousarray(X_train),
        "y_train": np.ascontiguousarray(y_train),
        "X_val": np.ascontiguousarray(X_val),
        "y_val": np.ascontiguousarray(y_val),
        "X_test": np.ascontiguousarray(X_test),
        "y_test": np.ascontiguousarray(y_test),
        "mean": mean,
        "std": std,
    }


def load_mnist(data_dir="data", val_size=5000, flatten=True, normalize=True, seed=42):
    return _make_splits("mnist", data_dir, val_size, flatten, normalize, seed)


def load_fashion_mnist(data_dir="data", val_size=5000, flatten=False, normalize=True, seed=42):
    return _make_splits("fashion_mnist", data_dir, val_size, flatten, normalize, seed)


class DataLoader:
    def __init__(self, X, y, batch_size=128, shuffle=True, drop_last=False, seed=None):
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.X)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.X)
        order = self._rng.permutation(n) if self.shuffle else np.arange(n)
        limit = (n // self.batch_size) * self.batch_size if self.drop_last else n
        for start in range(0, limit, self.batch_size):
            idx = order[start : start + self.batch_size]
            yield np.ascontiguousarray(self.X[idx]), np.ascontiguousarray(self.y[idx])
