"""Save and load a parameter tree (``net.init(seed)`` or ``ts.params``) as one safetensors file.

    nn.save_params("weights.safetensors", p)
    p = nn.load_params("weights.safetensors")       # the same nested dict, the same bits

A tree is nested dicts with string keys and tensors at the leaves; a leaf is stored under its dotted
path (``"0.w"``, ``"1.attn.q.b"``), so the file also opens in any safetensors reader. For a whole
training state (optimizer slots, step count, random key) use ``step.save`` / ``step.load`` instead.
"""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..interop.safetensors import load_file, save_file


def _flatten(tree: Any, prefix: str, out: Dict[str, torch.Tensor]) -> None:
    if isinstance(tree, torch.Tensor):
        if not prefix:
            raise TypeError("[TS1805] save_params takes a tree of tensors (a dict), not a single tensor")
        out[prefix] = tree.detach().contiguous().cpu()
        return
    if not isinstance(tree, dict):
        raise TypeError(f"[TS1805] save_params: {prefix or 'the tree'} is a {type(tree).__name__}; a parameter tree is "
                        f"nested dicts with tensors at the leaves")
    for k, v in tree.items():
        if not isinstance(k, str) or not k or "." in k:
            raise TypeError(f"[TS1805] save_params: key {k!r} under {prefix or 'the root'} must be a non empty string "
                            f"without a dot")
        _flatten(v, f"{prefix}.{k}" if prefix else k, out)


def save_params(path: str, params: Dict[str, Any]) -> str:
    """Write the parameter tree ``params`` to the safetensors file ``path`` (written atomically) and
    return the path. Leaves keep their dtype and bits; nested keys become dotted names.

    Args:
        path: the file to write, usually ending in ".safetensors".
        params: nested dicts with non empty string keys without a dot, and tensors at the leaves
            (``net.init(seed)`` or the ``params`` of a training state).
    Returns:
        The path that was written. Read it back with :func:`load_params`.
    Raises:
        TypeError: when ``params`` is a bare tensor, or holds a leaf that is not a tensor, or a key that is
            not a non empty string without a dot.
    Example:
        import os
        import tempfile

        import torch
        from truestar import nn

        net = nn.Sequential(nn.Linear(4, 8, dtype="f64"), nn.ReLU(), nn.Linear(8, 2, dtype="f64"))
        p = net.init(seed=0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.safetensors")
            assert nn.save_params(path, p) == path
            q = nn.load_params(path)

        assert list(q) == ["0", "2"] and q["0"]["w"].dtype == torch.float64
        assert torch.equal(q["2"]["b"], p["2"]["b"]) and torch.equal(q["0"]["w"], p["0"]["w"])

        try:
            nn.save_params("unused.safetensors", {"a.b": torch.zeros(1)})
        except TypeError as e:
            assert "dot" in str(e)
        else:
            raise AssertionError("a key with a dot must be refused")
    """
    flat: Dict[str, torch.Tensor] = {}
    _flatten(params, "", flat)
    return save_file(flat, path, metadata={"format": "truestar.params"})


def load_params(path: str, device="cpu") -> Dict[str, Any]:
    """Read a file written by ``save_params`` (or any safetensors file with dotted names) back into a
    nested dict of tensors on ``device``. The tensors are copies, so the file may be deleted at once.

    Args:
        path: a safetensors file, written by ``save_params`` or with dotted names.
        device: device the tensors are placed on (default "cpu").
    Returns:
        A nested dict of tensors, copies that do not depend on the file.
    Raises:
        ValueError: when a name sits under a tensor of the same name.
        ArithProfileError: TS1106 when the file declares a reference arithmetic profile (docs/ARITH_PROFILE.md):
            ``truestar.nn`` layers compile to Truestar kernels and cannot emulate it.
    Example:
        import os
        import tempfile

        import torch
        from truestar import nn

        p = nn.Linear(3, 2, dtype="f64").init(seed=0)
        with tempfile.TemporaryDirectory() as d:
            path = nn.save_params(os.path.join(d, "lin.safetensors"), p)
            q = nn.load_params(path)
        assert sorted(q) == ["b", "w"] and torch.equal(q["w"], p["w"])
        print(q["w"].shape)
    """
    from ..interop.safetensors import read_header

    meta = read_header(path)[1]
    if "truestar.arith_profile" in meta:
        from ..arithprofile import refuse_if_declared

        refuse_if_declared(meta, f"truestar.nn.load_params({path!r})")
    flat = load_file(path, device=device, mmap=False)
    tree: Dict[str, Any] = {}
    for name in sorted(flat):
        *path_keys, leaf = name.split(".")
        node = tree
        for k in path_keys:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError(f"[TS1805] load_params: {name} sits under a tensor of the same name in {path}")
        node[leaf] = flat[name]
    return tree
