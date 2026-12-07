"""Child process for the cross framework port check: runs a JAX/Flax NNX or Keras 3 candidate.

Keras fixes its backend when it is first imported, and JAX's float64 switch must be set before any
array exists, so every candidate framework (and every Keras backend) runs in its own process. The
parent sends one JSON request per line on stdin and reads one JSON reply per line on stdout;
arrays travel in safetensors files written and read by Truestar (truestar.interop), and inside this
process framework arrays become torch tensors through DLPack (truestar.interop.from_dlpack, zero
copy and checked) before they are saved.

Requests:
  {"op": "load", "framework": "jax"|"keras", "file": cand.py, "weights": w.safetensors,
   "inputs": in.safetensors, "out": dir}
      builds the candidate with get_model(weights), runs it on the inputs while recording every
      module call, exports its parameters. Reply: modules, calls, files.
  {"op": "replay", "jobs": [{"module": path, "args": [key or null], "file": args.safetensors}], "out": f}
      runs each module alone on the given arguments. Reply: output keys.
  {"op": "quit"}
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Tuple


def _reply(obj: Dict[str, Any]) -> None:
    sys.__stdout__.write(json.dumps(obj) + "\n")
    sys.__stdout__.flush()


class Framework:
    """Interface of one candidate framework: array conversion, module walk, parameters and call patching."""
    name = ""

    def to_native(self, t):
        """Convert a torch tensor to this framework's array type. Subclasses implement it.

        Args:
            t: the torch tensor to convert.

        Raises:
            NotImplementedError: always, in this base class.
        """
        raise NotImplementedError

    def to_torch(self, a):
        """Convert a framework array to a CPU torch tensor.

        A torch tensor is detached and moved to the CPU. Any other array goes through
        truestar.interop.from_dlpack and is cloned; when that raises, it is copied through numpy.

        Args:
            a: the array to convert.

        Returns:
            A CPU torch tensor with the values of ``a``.
        """
        from truestar.interop import from_dlpack
        import numpy as np
        import torch

        if isinstance(a, torch.Tensor):
            return a.detach().cpu()
        try:
            return from_dlpack(a).cpu().clone()
        except Exception:
            return torch.from_numpy(np.array(a))

    def is_array(self, a) -> bool:
        """True when ``a`` is an array of this framework. Subclasses implement it.

        Args:
            a: the object to test.

        Raises:
            NotImplementedError: always, in this base class.
        """
        raise NotImplementedError

    def modules(self, model) -> List[Tuple[str, Any]]:
        """Every module of ``model`` with its dotted path. Subclasses implement it.

        Args:
            model: the candidate model.

        Returns:
            A list of (path, module) pairs, the root with path "".

        Raises:
            NotImplementedError: always, in this base class.
        """
        raise NotImplementedError

    def own_params(self, path: str, module, children) -> Dict[str, Any]:
        """The parameters held by ``module`` itself, not by its submodules. Subclasses implement it.

        Args:
            path: the module's dotted path, "" for the root.
            module: the module.
            children: the modules below ``module``.

        Returns:
            A dict from dotted parameter name to array.

        Raises:
            NotImplementedError: always, in this base class.
        """
        raise NotImplementedError

    def patch(self, mods, record):
        """Wrap the call of every module so ``record`` sees its inputs and outputs. Subclasses implement it.

        Args:
            mods: the (path, module) pairs to wrap.
            record: the Record that receives enter and exit calls.

        Returns:
            A callable with no arguments that removes the wrappers.

        Raises:
            NotImplementedError: always, in this base class.
        """
        raise NotImplementedError

    def call(self, module, args):
        """Call ``module`` with ``args`` as positional arguments.

        Args:
            module: the module to call.
            args: the positional arguments.

        Returns:
            What the module returns.
        """
        return module(*args)


class JaxFramework(Framework):
    """JAX with Flax NNX on the CPU. Construction turns on jax_enable_x64 and sets jax_platforms to cpu."""
    name = "jax"

    def __init__(self):
        import jax

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_platforms", "cpu")
        import jax.numpy as jnp
        from flax import nnx

        self.jax, self.jnp, self.nnx = jax, jnp, nnx

    def version(self) -> str:
        """The JAX and Flax versions, as "jax X, flax Y"."""
        import flax

        return f"jax {self.jax.__version__}, flax {flax.__version__}"

    def to_native(self, t):
        """Convert a torch tensor to a JAX array through DLPack, after making it contiguous.

        Args:
            t: the torch tensor to convert.

        Returns:
            A jax.Array.
        """
        import jax.dlpack

        return jax.dlpack.from_dlpack(t.contiguous())

    def is_array(self, a) -> bool:
        """True when ``a`` is a jax.Array.

        Args:
            a: the object to test.
        """
        return isinstance(a, self.jax.Array)

    def modules(self, model):
        """Every module that ``model.iter_modules()`` yields, its path parts joined with dots.

        Args:
            model: the Flax NNX model.

        Returns:
            A list of (path, module) pairs.
        """
        out = []
        for path, m in model.iter_modules():
            out.append((".".join(str(p) for p in path), m))
        return out

    def own_params(self, path, module, children):
        """The nnx.Param attributes of ``module`` itself, keyed by path plus attribute name.

        Args:
            path: the module's dotted path, "" for the root.
            module: the NNX module.
            children: unused here; attributes of the module itself are read.

        Returns:
            A dict from dotted parameter name to the parameter's value.
        """
        out = {}
        for k, v in vars(module).items():
            if isinstance(v, self.nnx.Param):
                out[(path + "." if path else "") + k] = v.value
        return out

    def patch(self, mods, record):
        """Replace ``__call__`` on the class of every module in ``mods`` with a recording wrapper.

        The wrapper records only instances listed in ``mods`` and calls the original for any other
        instance. Classes that do not define ``__call__`` themselves are skipped.

        Args:
            mods: the (path, module) pairs to record.
            record: the Record that receives enter and exit calls.

        Returns:
            A callable with no arguments that restores the original ``__call__`` of every patched class.
        """
        ids = {id(m): p for p, m in mods}
        classes = {type(m) for _, m in mods}
        saved = []
        for cls in classes:
            orig = cls.__dict__.get("__call__")
            if orig is None:
                continue

            def wrapper(self, *a, _orig=orig, **k):
                p = ids.get(id(self))
                if p is None:
                    return _orig(self, *a, **k)
                tok = record.enter(p, type(self).__name__, a)
                out = _orig(self, *a, **k)
                record.exit(tok, out)
                return out
            saved.append((cls, orig))
            cls.__call__ = wrapper
        return lambda: [setattr(c, "__call__", o) for c, o in saved]


class KerasFramework(Framework):
    """Keras 3 on the backend KERAS_BACKEND selects, with floatx set to float64.

    Under the jax backend, jax_enable_x64 is turned on before keras is imported. ``name`` is
    "keras:" plus the backend name.
    """
    def __init__(self):
        if os.environ.get("KERAS_BACKEND") == "jax":
            import jax

            jax.config.update("jax_enable_x64", True)  # before keras creates any array
        import keras

        self.keras = keras
        self.name = "keras:" + keras.backend.backend()
        keras.config.set_floatx("float64")

    def version(self) -> str:
        """The Keras version and its backend, as "keras X (B backend)"."""
        return f"keras {self.keras.__version__} ({self.keras.backend.backend()} backend)"

    def to_native(self, t):
        """Convert a torch tensor to a tensor of the active Keras backend.

        Under torch the tensor is returned as is; under jax it goes through DLPack after being made
        contiguous; under any other backend it goes through numpy and keras.ops.convert_to_tensor.

        Args:
            t: the torch tensor to convert.

        Returns:
            A tensor of the active backend.
        """
        b = self.keras.backend.backend()
        if b == "torch":
            return t
        if b == "jax":
            import jax.dlpack

            return jax.dlpack.from_dlpack(t.contiguous())
        return self.keras.ops.convert_to_tensor(t.numpy())

    def is_array(self, a) -> bool:
        """True when ``a`` is a tensor of the active Keras backend.

        Under torch this tests for torch.Tensor; otherwise keras.ops.is_tensor, excluding Python ints
        and floats.

        Args:
            a: the object to test.
        """
        import torch

        if self.keras.backend.backend() == "torch":
            return isinstance(a, torch.Tensor)
        return self.keras.ops.is_tensor(a) and not isinstance(a, (int, float))

    def modules(self, model):
        """Every Keras layer reachable from ``model``, each visited once, with its dotted path.

        The walk follows public attributes that are layers or lists and tuples of layers (an item of a
        list gets the path "name.i"), and under the torch backend also the entries of ``_modules``.

        Args:
            model: the Keras model.

        Returns:
            A list of (path, layer) pairs in visit order, the root with path "".
        """
        out = []
        seen = set()

        def walk(path, layer):
            if id(layer) in seen:
                return
            seen.add(id(layer))
            out.append((path, layer))
            items = list(vars(layer).items())
            mods = vars(layer).get("_modules")  # torch backend: sublayers are torch submodules
            if isinstance(mods, dict):
                items += [(k, v) for k, v in mods.items() if k not in vars(layer)]
            for k, v in items:
                if k.startswith("_"):
                    continue
                if isinstance(v, self.keras.layers.Layer):
                    walk((path + "." if path else "") + k, v)
                elif isinstance(v, (list, tuple)):
                    for i, x in enumerate(v):
                        if isinstance(x, self.keras.layers.Layer):
                            walk((path + "." if path else "") + f"{k}.{i}", x)
        walk("", model)
        return out

    def own_params(self, path, module, children):
        """The weights of ``module`` that none of ``children`` holds, keyed by path plus weight name.

        Args:
            path: the layer's dotted path, "" for the root.
            module: the Keras layer.
            children: the layers below ``module``.

        Returns:
            A dict from dotted weight name to the weight's value.
        """
        inner = {id(v) for c in children for v in c.weights}
        out = {}
        for v in module.weights:
            if id(v) in inner:
                continue
            out[(path + "." if path else "") + v.name] = v.value
        return out

    def patch(self, mods, record):
        """Set an instance attribute ``call`` on every layer in ``mods`` that records and calls the original.

        Args:
            mods: the (path, layer) pairs to record.
            record: the Record that receives enter and exit calls.

        Returns:
            A callable with no arguments that removes the instance ``call`` attribute of every layer.
        """
        saved = []
        for p, layer in mods:
            orig = layer.call

            def wrapper(*a, _orig=orig, _p=p, _l=layer, **k):
                tok = record.enter(_p, type(_l).__name__, a)
                out = _orig(*a, **k)
                record.exit(tok, out)
                return out
            layer.call = wrapper
            saved.append(layer)
        return lambda: [l.__dict__.pop("call", None) for l in saved]


class Record:
    """The module calls of one forward run: their arguments, outputs and nesting, and the tensors saved.

    ``calls`` holds one dict per call (module, type, index, args, parent, outputs); ``tensors`` maps
    the keys "c<n>.in<j>" and "c<n>.out<j>" to CPU torch tensors.
    """
    def __init__(self, fw: Framework):
        self.fw = fw
        self.calls: List[Dict[str, Any]] = []
        self.tensors: Dict[str, Any] = {}
        self.stack: List[int] = []
        self.counts: Dict[str, int] = {}

    def _leaves(self, obj) -> List[Any]:
        if isinstance(obj, (list, tuple)):
            return [x for o in obj for x in self._leaves(o)]
        if isinstance(obj, dict):
            return [x for k in sorted(obj, key=str) for x in self._leaves(obj[k])]
        return [obj] if self.fw.is_array(obj) else []

    def enter(self, path, type_name, args):
        """Record the start of a module call and push it on the call stack.

        Array arguments are saved as "c<n>.in<j>"; None, bool, int, float and str arguments are kept as
        {"value": a}; any other argument as {"opaque": type name}.

        Args:
            path: the module's dotted path.
            type_name: the module's class name.
            args: the positional arguments of the call.

        Returns:
            The index of this call in ``calls``.
        """
        idx = self.counts.get(path, 0)
        self.counts[path] = idx + 1
        n = len(self.calls)
        arg_keys = []
        for j, a in enumerate(args):
            if self.fw.is_array(a):
                key = f"c{n}.in{j}"
                self.tensors[key] = self.fw.to_torch(a)
                arg_keys.append(key)
            elif a is None or isinstance(a, (bool, int, float, str)):
                arg_keys.append({"value": a})
            else:
                arg_keys.append({"opaque": type(a).__name__})
        self.calls.append({"module": path, "type": type_name, "index": idx, "args": arg_keys,
                           "parent": self.stack[-1] if self.stack else None, "outputs": []})
        self.stack.append(n)
        return n

    def exit(self, n, out):
        """Record the end of call ``n``: pop the stack and save every array leaf of ``out`` as "c<n>.out<j>".

        Args:
            n: the call index that ``enter`` returned.
            out: what the module returned; lists, tuples and dicts (in key order) are walked for arrays.
        """
        self.stack.pop()
        keys = []
        for j, a in enumerate(self._leaves(out)):
            key = f"c{n}.out{j}"
            self.tensors[key] = self.fw.to_torch(a)
            keys.append(key)
        self.calls[n]["outputs"] = keys


def _import(path):
    spec = importlib.util.spec_from_file_location("truestar_xport_candidate", path)
    mod = importlib.util.module_from_spec(spec)
    d = os.path.dirname(os.path.abspath(path))
    if d not in sys.path:
        sys.path.insert(0, d)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "get_model"):
        raise ValueError(f"[TS020] {path} must define get_model(weights_path)")
    return mod


def main() -> int:
    """Serve the load, replay and quit requests of the module docstring, one JSON line each on stdin.

    sys.stdout is redirected to stderr so candidate prints do not reach the protocol. A request that
    raises gets a reply with ok false, the error and the last 2000 characters of the traceback.

    Returns:
        0, on a quit request or at the end of stdin.
    """
    sys.stdout = sys.stderr  # candidate prints never corrupt the protocol
    fw = None
    model = None
    mods: List[Tuple[str, Any]] = []
    from truestar.interop import load_file, save_file
    import torch

    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "quit":
                _reply({"ok": True})
                return 0
            if req["op"] == "load":
                fw = JaxFramework() if req["framework"] == "jax" else KerasFramework()
                cand = _import(req["file"])
                model = cand.get_model(req["weights"])
                mods = fw.modules(model)
                by_path = dict(mods)
                children = {p: [m for q, m in mods if q != p and (p == "" or q.startswith(p + "."))] for p, _ in mods}
                params: Dict[str, Any] = {}
                owned: Dict[str, List[str]] = {}
                for p, m in mods:
                    own = fw.own_params(p, m, [c for c in children[p]])
                    owned[p] = list(own)
                    for k, v in own.items():
                        params[k] = fw.to_torch(v).to(torch.float64)
                inputs = load_file(req["inputs"], mmap=False)
                args = [fw.to_native(inputs[f"in{i}"].clone()) for i in range(len(inputs))]
                rec = Record(fw)
                undo = fw.patch(mods, rec)
                try:
                    out = fw.call(model, args)
                finally:
                    undo()
                final = [fw.to_torch(a) for a in rec._leaves(out)]
                os.makedirs(req["out"], exist_ok=True)
                pf = os.path.join(req["out"], "params.safetensors")
                rf = os.path.join(req["out"], "records.safetensors")
                save_file({k: v.contiguous() for k, v in params.items()}, pf)
                tens = dict(rec.tensors)
                for i, t in enumerate(final):
                    tens[f"final{i}"] = t
                save_file({k: v.contiguous() for k, v in tens.items()}, rf)
                _reply({"ok": True, "version": fw.version(), "framework": fw.name,
                        "modules": [{"path": p, "type": type(m).__name__, "params": owned[p]} for p, m in mods],
                        "calls": rec.calls, "params": pf, "records": rf, "final": [f"final{i}" for i in range(len(final))]})
                del by_path
            elif req["op"] == "replay":
                by_path = dict(mods)
                outs: Dict[str, Any] = {}
                for j, job in enumerate(req["jobs"]):
                    arrs = load_file(job["file"], mmap=False)
                    args = [fw.to_native(arrs[k].clone()) if isinstance(k, str) else k.get("value") for k in job["args"]]
                    res = fw.call(by_path[job["module"]], args)
                    for i, a in enumerate(Record(fw)._leaves(res)):
                        outs[f"j{j}.out{i}"] = fw.to_torch(a).contiguous()
                save_file(outs, req["out"])
                _reply({"ok": True, "outputs": sorted(outs)})
            else:
                _reply({"ok": False, "error": f"unknown op {req['op']}"})
        except Exception as exc:
            _reply({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
