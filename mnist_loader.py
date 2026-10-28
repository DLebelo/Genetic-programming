"""Fetches the MNIST dataset and shapes it for the network.
   Downloads the data once (cached under ./data/) from Google's public CVDF mirror
   of Yann LeCun's MNIST, then hands it to the net in the shape backprop expects:
   
   training_data : list of (x, y) pairs
        x : image as a (784,) float array, pixels scaled to [0,1]
        y : the correct digit as a one-hot (10,) vector
            e.g. the digit 3 -> [0,0,0,1,0,0,0,0,0,0]
    
    test_data     : list of (x, label) pairs
                    x : same (784,) image
                    label : the correct digit as a plain int 0..9"""

import gzip
import os
import urllib.request

import numpy as np

_MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _ensure(name):
    """Download one gz file into ./data/ if it isn't cached yet; return its path."""
    os.makedirs(_DATA_DIR, exist_ok=True)
    path = os.path.join(_DATA_DIR, _FILES[name])
    if not os.path.exists(path):
        url = _MIRROR + _FILES[name]
        print(f"downloading {_FILES[name]} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def _read_images(name):
    """Parse an IDX image file -> array of shape (count, 784), floats in [0,1]."""
    with gzip.open(_ensure(name), "rb") as f:
        raw = f.read()
    # header: magic(4) count(4) rows(4) cols(4), big-endian uint32, then pixels
    count = int.from_bytes(raw[4:8], "big")
    rows = int.from_bytes(raw[8:12], "big")
    cols = int.from_bytes(raw[12:16], "big")
    pixels = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return pixels.reshape(count, rows * cols).astype(np.float64) / 255.0


def _read_labels(name):
    """Parse an IDX label file -> array of shape (count,), ints 0..9."""
    with gzip.open(_ensure(name), "rb") as f:
        raw = f.read()
    return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)


def load_mnist():
    """Return (training_data, test_data) in the shapes described at the top."""
    train_x = _read_images("train_images")
    train_y = _read_labels("train_labels")
    test_x = _read_images("test_images")
    test_y = _read_labels("test_labels")

    eye = np.eye(10)  # eye[d] is the one-hot vector for digit d
    training_data = [(x, eye[d]) for x, d in zip(train_x, train_y)]
    test_data = [(x, int(d)) for x, d in zip(test_x, test_y)]
    return training_data, test_data


if __name__ == "__main__":
    tr, te = load_mnist()
    print(f"training examples: {len(tr)}   test examples: {len(te)}")
    x0, y0 = tr[0]
    print(f"one image x: shape {x0.shape}, min {x0.min():.2f}, max {x0.max():.2f}")
    print(f"its target y (one-hot): {y0}  -> digit {int(np.argmax(y0))}")
