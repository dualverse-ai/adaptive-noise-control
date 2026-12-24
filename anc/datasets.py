"""Official image datasets with a fixed, stratified development split."""

import gzip
import hashlib
import os
import pickle
import shutil
import struct
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np


DATASETS = ("mnist", "fashion_mnist", "cifar10")
IDX_MIRRORS = {
    "mnist": (
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
    ),
    "fashion_mnist": (
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    ),
}
CIFAR_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR_EXAMPLES_PER_CLASS = (("train", 5_000), ("test", 1_000))


class Split(NamedTuple):
    images: np.ndarray
    labels: np.ndarray


class Dataset(NamedTuple):
    train: Split
    val: Split
    test: Split
    mean: np.ndarray
    std: np.ndarray


def default_data_dir():
    return Path("./data")


def cached_download(directory, filename, urls, validate):
    """Validate before publishing a cache entry, including on concurrent download."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.is_file():
        try:
            return validate(target)
        except (OSError, ValueError, EOFError):
            pass
    errors = []
    for url in urls:
        temporary = None
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "wm-image-benchmark/1.0"})
            with urllib.request.urlopen(request, timeout=40) as response:
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
                    temporary = Path(output.name)
                    shutil.copyfileobj(response, output)
            data = validate(temporary)
            os.replace(temporary, target)
            return data
        except (OSError, ValueError, EOFError) as error:
            errors.append(f"{url}: {error}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise OSError(f"Could not cache {filename}: " + " | ".join(errors))


def read_idx(path, shape):
    ndim = len(shape)
    with gzip.open(path, "rb") as stream:
        header = stream.read(4 * (ndim + 1))
        expected = (0x0800 + ndim, *shape)
        if header != struct.pack(f">{len(expected)}I", *expected):
            raise ValueError(f"Invalid IDX header, expected uint8 shape {shape}")
        size = int(np.prod(shape))
        payload = stream.read(size + 1)
    if len(payload) != size:
        raise ValueError("Invalid IDX payload length")
    return np.frombuffer(payload, dtype=np.uint8).reshape(shape)


def read_cifar(path):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != CIFAR_MD5:
        raise ValueError("CIFAR-10 archive digest does not match the official release")
    # The release uses pickle. Authenticate the exact archive before deserializing
    # and read only the six named members without extracting paths to disk.
    with tarfile.open(path, "r:gz") as archive:
        batches = []
        for name in [*(f"data_batch_{i}" for i in range(1, 6)), "test_batch"]:
            with archive.extractfile(f"cifar-10-batches-py/{name}") as member:
                batch = pickle.load(member, encoding="bytes")
            images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            batches.append(Split(images, np.asarray(batch[b"labels"], dtype=np.int32)))
    train = Split(*(np.concatenate(parts) for parts in zip(*batches[:5])))
    return train, batches[-1]


def read_cifar_npz(path):
    """Read a local CIFAR-10 mirror export and check the official split layout."""
    splits = []
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected a CIFAR-10 NPZ archive")
        with archive:
            for split, per_class in CIFAR_EXAMPLES_PER_CLASS:
                image_key = f"{split}_images"
                label_key = f"{split}_labels"
                images = archive[image_key]
                labels = archive[label_key]
                image_shape = (10 * per_class, 32, 32, 3)
                label_shape = (10 * per_class,)
                if (not isinstance(images, np.ndarray) or images.shape != image_shape
                        or images.dtype != np.uint8):
                    raise ValueError(f"{image_key} must have shape {image_shape} and dtype uint8")
                if (not isinstance(labels, np.ndarray) or labels.shape != label_shape
                        or labels.dtype.kind not in "iu" or (labels < 0).any() or (labels > 9).any()):
                    raise ValueError(f"{label_key} must have shape {label_shape} and integer values in 0..9")
                labels = labels.astype(np.int32, copy=False)
                if not (np.bincount(labels, minlength=10) == per_class).all():
                    raise ValueError(f"{label_key} must contain {per_class} examples per class")
                splits.append(Split(images, labels))
    except KeyError as error:
        raise ValueError(f"Missing CIFAR-10 NPZ array {error.args[0]}") from error
    except (BadZipFile, EOFError) as error:
        raise ValueError("Invalid CIFAR-10 NPZ archive") from error
    return tuple(splits)


def load_official(name, directory):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}")
    directory = Path(directory) / name
    if name == "cifar10":
        tarball = "cifar-10-python.tar.gz"
        npz = directory / "cifar10_verified.npz"
        if (directory / tarball).exists() or not npz.exists():
            return cached_download(directory, tarball, (CIFAR_URL,), read_cifar)
        return read_cifar_npz(npz)
    splits = []
    for prefix, count in (("train", 60_000), ("t10k", 10_000)):
        arrays = []
        for kind, shape, ndim in (("images", (count, 28, 28), 3), ("labels", (count,), 1)):
            filename = f"{prefix}-{kind}-idx{ndim}-ubyte.gz"
            urls = tuple(base + filename for base in IDX_MIRRORS[name])
            arrays.append(cached_download(directory, filename, urls, lambda path: read_idx(path, shape)))
        splits.append(Split(arrays[0][..., None], arrays[1].astype(np.int32)))
    return tuple(splits)


def stratified_split(labels, first_size, seed=0):
    """Allocate integer class quotas by largest remainder, then shuffle both sets."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not 0 <= first_size <= labels.size or not labels.size:
        raise ValueError("Expected a nonempty label vector and a valid split size")
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    quotas, remainders = np.divmod(counts * first_size, labels.size)
    missing = first_size - quotas.sum()
    quotas[np.argsort(-remainders, kind="stable")[:missing]] += 1
    rng = np.random.default_rng(seed)
    first, second = [], []
    for index, quota in enumerate(quotas):
        indices = rng.permutation(np.flatnonzero(inverse == index))
        first.append(indices[:quota])
        second.append(indices[quota:])
    return rng.permutation(np.concatenate(first)), rng.permutation(np.concatenate(second))


def prepare_dataset(official_train, official_test, val_size, train_size=None):
    """Keep pixels uint8 until batching and freeze stats before train subsampling."""
    images, labels = official_train
    val_idx, train_idx = stratified_split(labels, val_size)
    if train_size is None:
        train_size = len(train_idx)
    if not 0 < train_size <= len(train_idx):
        raise ValueError(f"train-size must be in [1, {len(train_idx)}]")
    full_train = images[train_idx]
    # Channel histograms give exact integer counts and avoid float64 image copies.
    values = np.arange(256, dtype=np.float64) / 255
    hist = np.stack([
        np.bincount(full_train[..., channel].ravel(), minlength=256)
        for channel in range(full_train.shape[-1])
    ])
    density = hist / hist.sum(axis=1, keepdims=True)
    mean = density @ values
    std = np.sqrt(np.sum(density * (values - mean[:, None]) ** 2, axis=1))
    if train_size < len(train_idx):
        subset, _ = stratified_split(labels[train_idx], train_size)
        train = Split(full_train[subset], labels[train_idx[subset]])
    else:
        train = Split(full_train, labels[train_idx])
    varies = (hist > 0).sum(axis=1) > 1
    return Dataset(train, Split(images[val_idx], labels[val_idx]), official_test,
                   mean.astype(np.float32), np.where(varies, std, 1).astype(np.float32))


def load_dataset(name, data_dir=None, train_size=None):
    train, test = load_official(name, default_data_dir() if data_dir is None else data_dir)
    return prepare_dataset(train, test, 5_000 if name == "cifar10" else 10_000, train_size)


def normalize(images, mean, std):
    return (images.astype(np.float32) / np.float32(255) - mean) / std


def augment(images, key, padding="reflect"):
    """Vectorized NHWC crop and flip on raw pixels before normalization."""
    import jax
    import jax.numpy as jnp

    batch, height, width, channels = images.shape
    crop_key, flip_key = jax.random.split(key)
    offsets = jax.random.randint(crop_key, (batch, 2), 0, 9)
    flip = jax.random.bernoulli(flip_key, shape=(batch, 1, 1, 1))
    padded = jnp.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)), mode=padding)

    def crop(image, offset):
        return jax.lax.dynamic_slice(image, (offset[0], offset[1], 0),
                                     (height, width, channels))

    cropped = jax.vmap(crop)(padded, offsets)
    return jnp.where(flip, cropped[:, :, ::-1, :], cropped)
