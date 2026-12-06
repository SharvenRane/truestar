"""Truestar's TPU backend: the cross vendor mode's kernels as exact integer programs in JAX.

`ieeeint` holds the IEEE arithmetic on integer arrays; `same_bits` the kernel case matrix of the
cross vendor mode (docs/CROSS_VENDOR.md) written on it. Importing either switches on JAX's 64 bit
types. See docs/TPU_BACKEND.md.
"""
