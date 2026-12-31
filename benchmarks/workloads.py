import csv

import numpy as np

from moe_opencl.cpu import moe_grouped_cpu


def traces(folder, limit=None):
    #Replay all windows from one layer before loading the next
    with (folder / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))[:limit]

    for layer in sorted({row["layer"] for row in rows}):
        W1 = np.load(folder / f"{layer}_wi.npy", mmap_mode="r")
        W2 = np.load(folder / f"{layer}_wo.npy", mmap_mode="r")
        for row in rows:
            if row["layer"] != layer:
                continue
            with np.load(folder / row["file"]) as data:
                yield row["file"], data["X"], W1, W2, data["ids"], data["weights"], data["Y"]


def routing(T, active, skew, rng):
    #Give every active expert at least one token
    if not 1 <= active <= T:
        raise ValueError("Active expert count must be between 1 and T")
    ids = np.arange(T, dtype=np.int32) % active
    if skew != "uniform":
        share = {"moderate": 0.5, "high": 0.8, "extreme": 0.95}[skew]
        hot = min(round(T * share), T - active + 1)
        ids[:hot] = 0
        ids[hot:] = 1 + np.arange(T - hot) % max(active - 1, 1)
    rng.shuffle(ids)
    return ids


def cases(suite):
    if suite == "tuning":
        #Cover the crossover and workloads with both paths
        for T in [16, 32, 48, 56, 64, 72, 96, 128]:
            yield T, 8, 8, "uniform"
        for T in [64, 256, 512]:
            yield T, 8, 8, "high"
        return

    for T in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        yield T, 8, min(T, 8), "uniform"

    for E in [8, 16, 32]:
        for T in [64, 512, 4096]:
            for active in [1, 2, 4, 8]:
                if E != 8 or active != 8:
                    yield T, E, active, "uniform"
            for skew in ["moderate", "high", "extreme"]:
                yield T, E, 8, skew


def synthetic(suite, limit=None, D=768, F=3072):
    rng = np.random.default_rng(42)
    previous = None
    for T, E, active, skew in list(cases(suite))[:limit]:
        if E != previous:
            W1 = rng.standard_normal((E, F, D), dtype=np.float32)
            W2 = rng.standard_normal((E, D, F), dtype=np.float32)
            W1 /= np.sqrt(D)
            W2 /= np.sqrt(F)
            previous = E

        X = rng.standard_normal((T, D), dtype=np.float32)
        ids = routing(T, active, skew, rng)
        weights = rng.uniform(0.1, 1, T).astype(np.float32)
        Y = moe_grouped_cpu(X, W1, W2, ids, weights)
        yield f"{skew}_T{T}_E{E}_A{active}", X, W1, W2, ids, weights, Y


def export_routes(folder):
    #Keep real routing decisions without distributing model weights
    ids, weights = [], []
    with (folder / "manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            with np.load(folder / row["file"]) as data:
                ids.append(data["ids"])
                weights.append(data["weights"])
    np.savez_compressed(folder / "routes.npz", ids=np.concatenate(ids), weights=np.concatenate(weights))


def routes(folder, limit=None, D=768, F=3072):
    rng = np.random.default_rng(42)
    W1 = rng.standard_normal((8, F, D), dtype=np.float32) / np.float32(np.sqrt(D))
    W2 = rng.standard_normal((8, D, F), dtype=np.float32) / np.float32(np.sqrt(F))

    with np.load(folder / "routes.npz") as data:
        ids, weights = data["ids"], data["weights"]
    with (folder / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))

    start = 0
    for row in rows[:limit]:
        T = int(row["tokens"])
        end = start + T
        X = rng.standard_normal((T, D), dtype=np.float32)
        routing = ids[start:end]
        scores = weights[start:end]
        Y = moe_grouped_cpu(X, W1, W2, routing, scores)
        yield row["file"], X, W1, W2, routing, scores, Y
        start = end
