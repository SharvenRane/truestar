"""Wrong on purpose: the sign vector multiplies along the first axis instead of the last. For a
square matrix of independent draws the two means differ only by sampling noise."""


def kernel(p, y):
    return (1.0 - p * y.unsqueeze(1)).clamp(min=0).mean()
