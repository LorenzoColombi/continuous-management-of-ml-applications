import numpy as np


def scenarios(frame, facilities, seed):
    rng = np.random.default_rng(seed)
    a, b = [rng.permutation(frame.index[frame.FACILITY == name])[:4000] for name in facilities]
    assert len(a) == len(b) == 4000
    yield "abrupt", np.r_[a,b]
    yield "recurring", np.column_stack([a.reshape(-1,1000), b.reshape(-1,1000)]).ravel()
    yield "short", np.column_stack([a.reshape(-1,100), b.reshape(-1,100)]).ravel()
    # Increasing probability of B, with exactly 4000 rows per facility.
    slots = np.arange(8000)
    order = np.argsort(rng.random(8000) - slots / 8000)
    stream = np.empty(8000, dtype=int)
    stream[order[:4000]], stream[order[4000:]] = b, a
    yield "gradual", stream
    yield "transient", np.r_[a[:1900], b[:200], a[1900:]]
    for label, sequence in [
        ("abrupt_jitter", np.r_[a,b]),
        ("recurring_jitter", np.column_stack([a.reshape(-1,1000), b.reshape(-1,1000)]).ravel())
    ]:
        yield label, sequence[rng.integers(0,200):]
    yield "shuffled", rng.permutation(np.r_[a,b])
