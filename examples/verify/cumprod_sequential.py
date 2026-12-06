"""A correct running product in float32, one multiply per column. It stays at infinity once a row
overflows, where an implementation that accumulates in float64 may come back."""


def kernel(x):
    out = x.new_empty(x.shape)
    acc = x.new_ones(x.shape[0])
    for c in range(x.shape[1]):
        acc = acc * x[:, c]
        out[:, c] = acc
    return out
