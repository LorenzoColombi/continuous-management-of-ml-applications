import numpy as np


def scenarios(frame, facilities, seed):
    rng = np.random.default_rng(seed)
    yield "B_original", np.arange(len(frame))
    yield "B_date", frame.sort_values("DOWNLOAD DATE", kind="stable").index.to_numpy()
    a, b = [rng.permutation(frame.index[frame.FACILITY == name])[:4000] for name in facilities]
    assert len(a) == len(b) == 4000
    yield "C_abrupt", np.r_[a,b]
    yield "C_recurring", np.column_stack([a.reshape(-1,1000), b.reshape(-1,1000)]).ravel()
    yield "C_short", np.column_stack([a.reshape(-1,100), b.reshape(-1,100)]).ravel()
    # Increasing probability of B, with exactly 4000 rows per facility.
    slots = np.arange(8000)
    order = np.argsort(rng.random(8000) - slots / 8000)
    stream = np.empty(8000, dtype=int)
    stream[order[:4000]], stream[order[4000:]] = b, a
    yield "C_gradual", stream
    yield "C_transient", np.r_[a[:1900], b[:200], a[1900:]]
    for label, sequence in [
        ("C_abrupt_jitter", np.r_[a,b]),
        ("C_recurring_jitter", np.column_stack([a.reshape(-1,1000), b.reshape(-1,1000)]).ravel())
    ]:
        yield label, sequence[rng.integers(0,200):]
    yield "C_shuffled", rng.permutation(np.r_[a,b])
