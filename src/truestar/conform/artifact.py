"""Deployed artifact formats: detection, graph units mapped to modules, cuts and float64 meaning.

A *unit* is the part of the artifact that came from one PyTorch module: the nodes (ONNX) or
operators (TFLite) whose source location names that module, with the tensors entering and leaving
it. Conformance cuts a unit out as a model of its own, runs it in the same runtime on the float64
reference inputs of that module and so measures the unit's own error, with nothing inherited and
without instrumenting the run that is judged.

What each format allows:

| format | units mapped from | cut | float64 meaning of the file |
|---|---|---|---|
| .onnx | `pkg.torch.onnx.name_scopes` metadata (torch.onnx dynamo exporter), else `/a/b/Op` node names | onnx.utils.Extractor | onnx.reference evaluator on a float64 copy |
| .tflite | tensor names `<module path>/<name>` | tflite_graph.cut | tflite_graph.evaluate64 (listed ops) |
| .pte | not mappable: the program keeps no module names | no | no |
| .tstar | not mapped (the reference interpreter is the meaning) | no | the IR reference interpreter, float64 |
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ONNX, TFLITE, PTE, TSTAR, COREML = "onnx", "tflite", "pte", "tstar", "coreml"


class ArtifactError(RuntimeError):
    """The artifact cannot be read or its format is not supported here (code TS620).

    Args:
        *args: the message, as for RuntimeError.
    """

    code = "TS620"


@dataclass
class Unit:
    """The part of an artifact exported from one PyTorch module.

    Fields: `module` is the module path ("" for the top module), `nodes` the node or operator indices
    in graph order, `inputs` the non constant tensor ids entering the unit, `outputs` the tensor ids
    leaving it and `ops` the op type of each node.
    """
    module: str  # module path in the PyTorch model ("" is the top module)
    nodes: List[int]  # node or operator indices, in graph order
    inputs: List[str]  # tensor ids entering the unit (no constants)
    outputs: List[str]  # tensor ids leaving the unit
    ops: List[str] = field(default_factory=list)  # op type per node


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect(path: str) -> str:
    """Name the format of an artifact from its magic bytes, then its extension.

    A directory ending in .mlpackage or holding Manifest.json is Core ML; a file starting with
    TRUESTAR is .tstar, bytes 4 to 8 equal to TFL3 is TFLite, bytes 4 to 6 equal to ET or a .pte
    extension is ExecuTorch, .mlmodel is Core ML and .onnx is ONNX.

    Args:
        path: the artifact file or Core ML package directory.

    Returns:
        One of "onnx", "tflite", "pte", "tstar" or "coreml".

    Raises:
        ArtifactError: TS620 when the path does not exist, is a directory that is not a Core ML package,
            or matches none of the formats.
    """
    if not os.path.exists(path):
        raise ArtifactError(f"{path} not found")
    if os.path.isdir(path):
        if path.rstrip("/\\").endswith(".mlpackage") or os.path.isfile(os.path.join(path, "Manifest.json")):
            return COREML
        raise ArtifactError(f"{path} is a directory, not a model file")
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:8] == b"TRUESTAR":
        return TSTAR
    if head[4:8] == b"TFL3":
        return TFLITE
    if head[4:6] == b"ET" or ext == ".pte":
        return PTE
    if ext == ".mlmodel":
        return COREML
    if ext == ".onnx":
        return ONNX
    raise ArtifactError(f"{path}: unknown artifact format (extension {ext or 'none'}); conform reads "
                        ".onnx, .tflite, .pte and .tstar files")


COREML_REASON = ("Core ML artifacts (.mlpackage, .mlmodel) can only be run by Apple's Core ML "
                 "framework, which exists on macOS and iOS only; coremltools on Windows has no "
                 "wheel (pip builds 9.0 from source) and its predict() needs macOS. Run conform on a "
                 "Mac, or check the .onnx or .tflite export of the same model here.")


class Artifact:
    """A loaded artifact. Subclasses implement the format specific parts."""

    format = ""
    can_cut = False
    can_mean = False

    def __init__(self, path: str, data: bytes):
        self.path = path
        self.data = data
        self.sha256 = _sha256(data)

    # signature: (name, shape, numpy dtype) per input and output
    def input_specs(self) -> List[Tuple[str, Tuple[int, ...], Any]]:
        """The (name, shape, numpy dtype) of each graph input, -1 for a dimension with no fixed size."""
        raise NotImplementedError

    def output_names(self) -> List[str]:
        """The names of the graph outputs, in order."""
        raise NotImplementedError

    def node_count(self) -> int:
        """The number of nodes or operators in the artifact; 0 in this base class."""
        return 0

    def node_info(self, i: int) -> Dict[str, str]:
        """Describe one node of the graph.

        Args:
            i: the node index.

        Returns:
            A dict with the keys "node", "op" and "module"; empty in this base class.
        """
        return {}

    def units(self) -> List[Unit]:
        """The units mapped to PyTorch modules; an empty list in this base class."""
        return []

    def cut(self, unit: Unit) -> bytes:
        """Serialize one unit as a model of its own.

        Args:
            unit: the unit to cut out.

        Returns:
            The bytes of the cut model in this artifact's format.

        Raises:
            ArtifactError: TS620 always in this base class, whose format cannot be cut.
        """
        raise ArtifactError(f"{self.format} artifacts cannot be cut")

    def meaning64(self, feeds: Dict[str, np.ndarray], wanted: Sequence[str],
                  unit: Optional[Unit] = None) -> Optional[List[np.ndarray]]:
        """Evaluate the file's math in float64.

        Args:
            feeds: input arrays by tensor name or id.
            wanted: the tensor names or ids to return.
            unit: when given, evaluate only this unit; None for the whole graph.

        Returns:
            One float64 array per wanted tensor, or None when no float64 meaning exists (always None here).
        """
        return None

    # values cross into and out of the file as real numbers; a format with quantized tensors maps
    # them to and from its integer codes
    def encode(self, tid: str, a: np.ndarray, dtype) -> np.ndarray:
        """Convert a real valued array to what the file stores for tensor `tid`.

        Args:
            tid: the tensor id (unused in this base class).
            a: the array to convert.
            dtype: the numpy dtype a floating point array is cast to.

        Returns:
            `a` cast to `dtype` when it is floating point, else `a` unchanged.
        """
        return a.astype(dtype) if a.dtype.kind == "f" else a

    def decode(self, tid: str, a: np.ndarray) -> np.ndarray:
        """Convert what the file stored for tensor `tid` to real numbers.

        Args:
            tid: the tensor id (unused in this base class).
            a: the stored array.

        Returns:
            `a` unchanged in this base class.
        """
        return a

    def encode_inputs(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        """Convert the graph input arrays to what the file stores.

        Args:
            arrays: one array per graph input, in order.

        Returns:
            `arrays` unchanged in this base class.
        """
        return arrays

    def decode_outputs(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        """Convert the graph output arrays to real numbers.

        Args:
            arrays: one array per graph output, in order.

        Returns:
            `arrays` unchanged in this base class.
        """
        return arrays

    def describe(self) -> Dict[str, Any]:
        """A dict with the artifact's path, format, sha256, size in bytes and node count."""
        return {"path": self.path, "format": self.format, "sha256": self.sha256,
                "bytes": len(self.data), "nodes": self.node_count()}


# ----------------------------------------------------------------------------- ONNX

def _scope_module(node) -> Optional[str]:
    for p in node.metadata_props:
        if p.key == "pkg.torch.onnx.name_scopes":
            try:
                scopes = json.loads(p.value.replace("'", '"'))
            except Exception:
                return None
            # cumulative paths: ['', 'blocks', 'blocks.0', 'blocks.0.fc', 'linear']
            paths = [s for s in scopes[:-1] if s]
            return paths[-1] if paths else ""
    name = node.name or ""
    if name.startswith("/") and name.count("/") >= 2:  # TorchScript exporter: /blocks.0/fc/Gemm
        return ".".join(p for p in name.strip("/").split("/")[:-1] if p)
    return None


_ONNX_NP = {1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64,
            9: np.bool_, 10: np.float16, 11: np.float64}


class OnnxArtifact(Artifact):
    """An ONNX model, with units mapped from name scope metadata or `/a/b/Op` node names.

    Args:
        path: the .onnx file.
        data: its bytes.

    Raises:
        MissingDependencyError: when the onnx package is not installed.
        ArtifactError: TS620 when the bytes are not a readable ONNX model.
    """
    format = ONNX
    can_cut = True
    can_mean = True

    def __init__(self, path: str, data: bytes):
        super().__init__(path, data)
        try:
            import onnx
        except ImportError:
            from ..deps import MissingDependencyError

            raise MissingDependencyError("onnx", "Reading a .onnx file") from None
        try:
            self.model = onnx.load_from_string(data)
        except Exception as exc:
            raise ArtifactError(f"{path}: not a readable ONNX model ({type(exc).__name__}: {exc})") from exc
        g = self.model.graph
        self.inits = {i.name for i in g.initializer}
        self.const_out = {o for n in g.node if n.op_type == "Constant" for o in n.output}

    def input_specs(self):
        """The (name, shape, numpy dtype) of each graph input that is not an initializer; -1 for a
        dimension without a fixed value and float32 for an element type not in the table.
        """
        out = []
        for i in self.model.graph.input:
            if i.name in self.inits:
                continue
            t = i.type.tensor_type
            shape = tuple(int(d.dim_value) if d.HasField("dim_value") else -1 for d in t.shape.dim)
            out.append((i.name, shape, _ONNX_NP.get(t.elem_type, np.float32)))
        return out

    def output_names(self):
        """The names of the graph outputs, in order."""
        return [o.name for o in self.model.graph.output]

    def node_count(self):
        """The number of nodes in the top level graph."""
        return len(self.model.graph.node)

    def node_info(self, i):
        """Describe one node of the graph.

        Args:
            i: the node index.

        Returns:
            A dict with the node name, its op type and its module path ("" when none is known).
        """
        n = self.model.graph.node[i]
        return {"node": n.name, "op": n.op_type, "module": _scope_module(n) or ""}

    def units(self) -> List[Unit]:
        """The units of the graph, one per module path and per each of its parent paths.

        A unit holds every node whose module is the path or lies under it. Its inputs leave out
        initializers and Constant node outputs; its outputs are the tensors that are graph outputs or are
        read by a node outside the unit. Units are sorted by the index of their earliest node, then by path.

        Returns:
            The units, or an empty list when no node carries a module.
        """
        nodes = list(self.model.graph.node)
        mod = [_scope_module(n) for n in nodes]
        if all(m is None for m in mod):
            return []
        produced_by = {o: i for i, n in enumerate(nodes) for o in n.output}
        consumers: Dict[str, List[int]] = {}
        for i, n in enumerate(nodes):
            for t in n.input:
                consumers.setdefault(t, []).append(i)
        graph_out = set(self.output_names())
        paths = set()
        for m in mod:
            if m:
                parts = m.split(".")
                for k in range(1, len(parts) + 1):
                    paths.add(".".join(parts[:k]))
        units = []
        for p in sorted(paths, key=lambda s: (min(i for i, m in enumerate(mod) if m and (m == s or m.startswith(s + "."))), s)):
            idx = [i for i, m in enumerate(mod) if m and (m == p or m.startswith(p + "."))]
            # skip Constant nodes: they are folded into the cut as they are
            ids = set(idx)
            ins, outs = [], []
            for i in idx:
                for t in nodes[i].input:
                    if not t or t in self.inits or t in ins:
                        continue
                    src = produced_by.get(t)
                    if src is not None and (src in ids or nodes[src].op_type == "Constant"):
                        continue
                    ins.append(t)
                for t in nodes[i].output:
                    if t in graph_out or any(c not in ids for c in consumers.get(t, [])):
                        if t not in outs:
                            outs.append(t)
            units.append(Unit(p, idx, ins, outs, [nodes[i].op_type for i in idx]))
        return units

    def cut(self, unit: Unit) -> bytes:
        """Extract one unit as an ONNX model with onnx.utils.Extractor.

        Args:
            unit: the unit whose inputs and outputs bound the extracted graph.

        Returns:
            The serialized ONNX model.

        Raises:
            ArtifactError: TS620 when the extractor fails.
        """
        import onnx
        from onnx.utils import Extractor

        try:
            m = Extractor(self.model).extract_model(list(unit.inputs), list(unit.outputs))
        except Exception as exc:
            raise ArtifactError(f"could not cut module {unit.module or '(top)'} out of the ONNX "
                                f"graph: {type(exc).__name__}: {exc}") from exc
        return m.SerializeToString()

    def _double_model(self, model):
        """A float64 copy: float initializers, constants, casts and declared types widened.

        A Cast to float16 still rounds: it becomes Cast to float16 then Cast to float64, so every
        value the file stores in 16 bits carries exactly its 16 bit value. That is the rule of
        Truestar's float64 reference (ir.reference ``cast``: 16 bit casts round, float32 and wider are
        exact), so a float16 cast the program has rounds on both sides and matches, while a float16
        cast the program does not have rounds only here and shows as a conversion error."""
        import copy

        from onnx import TensorProto, helper, numpy_helper

        m = copy.deepcopy(model)
        F, D, H = TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16
        taken = set()

        def round16(g):
            nodes = list(g.node)
            taken.update(o for n in nodes for o in n.output)
            taken.update(v.name for v in list(g.input) + list(g.initializer))
            del g.node[:]
            for n in nodes:
                to = next((a.i for a in n.attribute if a.name == "to"), None)
                if n.op_type == "Cast" and to == H and len(n.output) == 1:
                    mid, k = f"{n.output[0]}__f16", 0
                    while mid in taken:
                        k += 1
                        mid = f"{n.output[0]}__f16_{k}"
                    taken.add(mid)
                    keep = n.output[0]
                    n.output[0] = mid
                    g.node.append(n)
                    g.node.append(helper.make_node("Cast", [mid], [keep], to=D))
                else:
                    g.node.append(n)

        def widen(g):   # a graph and every subgraph (Scan, Loop and If bodies)
            round16(g)
            for init in g.initializer:
                if init.data_type in (F, TensorProto.FLOAT16):
                    arr = numpy_helper.to_array(init).astype(np.float64)
                    init.CopyFrom(numpy_helper.from_array(arr, init.name))
            for vi in list(g.input) + list(g.output) + list(g.value_info):
                if vi.type.tensor_type.elem_type in (F, TensorProto.FLOAT16):
                    vi.type.tensor_type.elem_type = D
            for n in g.node:
                for a in n.attribute:
                    if n.op_type == "Cast" and a.name == "to" and a.i == F:   # float16: round16 above
                        a.i = D
                    if a.type == a.TENSOR and a.t.data_type in (F, TensorProto.FLOAT16):
                        arr = numpy_helper.to_array(a.t).astype(np.float64)
                        a.t.CopyFrom(numpy_helper.from_array(arr, a.t.name))
                    if a.type == a.GRAPH:
                        widen(a.g)
                    for sub in a.graphs:
                        widen(sub)

        widen(m.graph)
        return m

    def meaning64(self, feeds, wanted, unit=None):
        """Run the model, or one cut unit, in float64 with the onnx reference evaluator.

        The model is widened by `_double_model`; floating point feeds are cast to float64. On a failure
        the reason is kept in `self.meaning_error`.

        Args:
            feeds: input arrays by tensor name.
            wanted: the tensor names to return.
            unit: when given, evaluate the cut of this unit; None for the whole model.

        Returns:
            One float64 array per wanted tensor, or None when onnx.reference cannot be imported or the
            evaluation raised.
        """
        try:
            from onnx.reference import ReferenceEvaluator
        except Exception:
            return None
        try:
            base = self.model if unit is None else __import__("onnx").load_from_string(self.cut(unit))
            from .onnx_ref64 import new_ops

            extra = new_ops(base)
            ev = ReferenceEvaluator(self._double_model(base), new_ops=extra or None)
            f64 = {k: (np.asarray(v, dtype=np.float64) if np.asarray(v).dtype.kind == "f" else np.asarray(v))
                   for k, v in feeds.items()}
            outs = ev.run(list(wanted), f64)
            return [np.asarray(o, dtype=np.float64) for o in outs]
        except Exception as exc:   # kept for the report: which op the evaluator could not run
            self.meaning_error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:240] if str(exc) else ''}"
            return None


# ----------------------------------------------------------------------------- TFLite

class TfliteArtifact(Artifact):
    """A TFLite flatbuffer, with units mapped from tensor names of the form `<module path>/<name>`.

    Tensor ids are "<index>:<tensor name>".

    Args:
        path: the .tflite file.
        data: its bytes.

    Raises:
        MissingDependencyError: when ai-edge-litert is not installed.
        ArtifactError: TS620 when the bytes are not a readable TFLite model.
    """
    format = TFLITE
    can_cut = True
    can_mean = True

    def __init__(self, path: str, data: bytes):
        super().__init__(path, data)
        from .tflite_graph import TfliteGraph

        try:
            self.graph = TfliteGraph(data)
        except ImportError:
            from ..deps import MissingDependencyError

            raise MissingDependencyError("ai_edge_litert", "Reading a .tflite file",
                                         package="ai-edge-litert") from None
        except Exception as exc:
            raise ArtifactError(f"{path}: not a readable TFLite model ({type(exc).__name__}: {exc})") from exc

    def tid(self, i: int) -> str:
        """The tensor id of a tensor index.

        Args:
            i: the tensor index.

        Returns:
            "<i>:<tensor name>".
        """
        return f"{i}:{self.graph.tensor_name(i)}"

    @staticmethod
    def index(tid: str) -> int:
        """The tensor index of a tensor id.

        Args:
            tid: a tensor id of the form "<index>:<name>".

        Returns:
            The integer before the colon.
        """
        return int(tid.split(":", 1)[0])

    def input_specs(self):
        """The (name, shape, numpy dtype) of each graph input."""
        g = self.graph
        return [(g.tensor_name(i), g.shape(i), g.dtype(i)) for i in g.inputs]

    def output_names(self):
        """The tensor names of the graph outputs, in order."""
        return [self.graph.tensor_name(i) for i in self.graph.outputs]

    def node_count(self):
        """The number of operators in the graph."""
        return len(self.graph.ops)

    def _op_module(self, op) -> Optional[str]:
        names = [self.graph.tensor_name(t) for t in op.outputs]
        for n in names:
            first = n.split(";")[0]
            if "/" in first:
                return first.rsplit("/", 1)[0].replace("/", ".")
        return None

    def node_info(self, i):
        """Describe one operator of the graph.

        Args:
            i: the operator index.

        Returns:
            A dict with the name of its output tensor (the index when it has no output), its op name and
            its module path ("" when none is known).
        """
        op = self.graph.ops[i]
        return {"node": self.graph.tensor_name(op.outputs[0]) if op.outputs else str(i), "op": op.name,
                "module": self._op_module(op) or ""}

    def units(self) -> List[Unit]:
        """The units of the graph, one per module path and per each of its parent paths.

        A unit holds every operator whose module is the path or lies under it. Its inputs leave out
        constant tensors and tensors produced inside the unit; its outputs are tensors that are graph
        outputs or are read by an operator outside the unit. Units are sorted by the index of their
        earliest operator, then by path.

        Returns:
            The units, or an empty list when no operator output names a module.
        """
        g = self.graph
        mod = [self._op_module(op) for op in g.ops]
        if all(m is None for m in mod):
            return []
        consumers: Dict[int, List[int]] = {}
        for op in g.ops:
            for t in op.inputs:
                consumers.setdefault(t, []).append(op.index)
        prod = g.producers()
        graph_out = set(g.outputs)
        paths = set()
        for m in mod:
            if m:
                parts = m.split(".")
                for k in range(1, len(parts) + 1):
                    paths.add(".".join(parts[:k]))
        units = []
        for p in sorted(paths, key=lambda s: (min(i for i, m in enumerate(mod) if m and (m == s or m.startswith(s + "."))), s)):
            idx = [i for i, m in enumerate(mod) if m and (m == p or m.startswith(p + "."))]
            ids = set(idx)
            ins, outs = [], []
            for i in idx:
                for t in g.ops[i].inputs:
                    if t < 0 or g.constant(t) is not None or self.tid(t) in ins:
                        continue
                    if prod.get(t) in ids:
                        continue
                    ins.append(self.tid(t))
                for t in g.ops[i].outputs:
                    if t in graph_out or any(c not in ids for c in consumers.get(t, [])):
                        if self.tid(t) not in outs:
                            outs.append(self.tid(t))
            units.append(Unit(p, idx, ins, outs, [g.ops[i].name for i in idx]))
        return units

    def _encode_index(self, i: int, a: np.ndarray, dtype=None) -> np.ndarray:
        g = self.graph
        if g.quant(i) is not None and np.asarray(a).dtype.kind == "f":
            return g.quantize(i, a)
        return super().encode("", np.asarray(a), dtype if dtype is not None else g.dtype(i))

    def _decode_index(self, i: int, a: np.ndarray) -> np.ndarray:
        g = self.graph
        a = np.asarray(a)
        return g.dequantize(i, a) if g.quant(i) is not None and a.dtype.kind in "iu" else a

    def encode(self, tid, a, dtype):
        """Convert a real valued array to what the file stores for tensor `tid`.

        Args:
            tid: the tensor id.
            a: the array to convert.
            dtype: the numpy dtype used when the tensor is not quantized.

        Returns:
            The integer codes for a quantized tensor and a floating point array, else the array cast as in
            `Artifact.encode`.
        """
        return self._encode_index(self.index(tid), a, dtype)

    def decode(self, tid, a):
        """Convert what the file stored for tensor `tid` to real numbers.

        Args:
            tid: the tensor id.
            a: the stored array.

        Returns:
            The dequantized float64 values for a quantized tensor holding integers, else `a`.
        """
        return self._decode_index(self.index(tid), a)

    def encode_inputs(self, arrays):
        """Convert the graph input arrays to what the file stores, per input tensor.

        Args:
            arrays: one array per graph input; arrays past the graph inputs pass through unchanged.

        Returns:
            The converted arrays.
        """
        return [self._encode_index(i, a) for i, a in zip(self.graph.inputs, arrays)] + list(arrays[len(self.graph.inputs):])

    def decode_outputs(self, arrays):
        """Convert the graph output arrays to real numbers, per output tensor.

        Args:
            arrays: one array per graph output; arrays past the graph outputs pass through unchanged.

        Returns:
            The converted arrays.
        """
        return [self._decode_index(i, a) for i, a in zip(self.graph.outputs, arrays)] + list(arrays[len(self.graph.outputs):])

    def cut(self, unit: Unit) -> bytes:
        """Cut one unit as a TFLite model of its own with `TfliteGraph.cut`.

        Args:
            unit: the unit to cut out.

        Returns:
            The bytes of the cut model.
        """
        return self.graph.cut(unit.nodes, [self.index(t) for t in unit.inputs],
                              [self.index(t) for t in unit.outputs])

    def single_op(self, i: int) -> bytes:
        """Cut one operator as a TFLite model of its own, its non constant inputs as graph inputs.

        Args:
            i: the operator index.

        Returns:
            The bytes of the cut model.
        """
        g = self.graph
        op = g.ops[i]
        ins = [t for t in op.inputs if t >= 0 and g.constant(t) is None]
        return g.cut([i], ins, op.outputs)

    def meaning64(self, feeds, wanted, unit=None):
        """Evaluate the graph, or one unit, in float64 with `TfliteGraph.evaluate64`.

        For the whole graph, feeds keyed by tensor id are mapped by index and other feeds are taken in
        order as the graph inputs; a wanted entry is a tensor id or a graph output name.

        Args:
            feeds: input arrays by tensor id or input name.
            wanted: the tensors to return.
            unit: when given, evaluate only its operators, with feeds and wanted keyed by tensor id.

        Returns:
            One float64 array per wanted tensor, or None when an operator has no float64 rule.
        """
        g = self.graph
        if unit is None:
            f = {g.inputs[k]: v for k, v in enumerate(feeds.values())} if not all(
                ":" in k for k in feeds) else {self.index(k): v for k, v in feeds.items()}
            return g.evaluate64(f, [self.index(w) if ":" in w else g.outputs[self.output_names().index(w)]
                                    for w in wanted])
        f = {self.index(k): v for k, v in feeds.items()}
        return g.evaluate64(f, [self.index(w) for w in wanted], unit.nodes)


# ----------------------------------------------------------------------------- ExecuTorch

class PteArtifact(Artifact):
    """An ExecuTorch program. It keeps no module names, so it has no units, no cut and no float64 meaning.

    Args:
        path: the .pte file.
        data: its bytes.

    Raises:
        MissingDependencyError: when executorch is not installed.
        ArtifactError: TS620 when the bytes are not a readable ExecuTorch program.
    """
    format = PTE

    def __init__(self, path: str, data: bytes):
        super().__init__(path, data)
        self.program = None
        try:
            from executorch.exir._serialize._program import deserialize_pte_binary

            p = deserialize_pte_binary(data)
            self.program = getattr(p, "program", p)
        except ImportError:
            from ..deps import MissingDependencyError

            raise MissingDependencyError("executorch", "Reading a .pte file") from None
        except Exception as exc:
            raise ArtifactError(f"{path}: not a readable ExecuTorch program ({type(exc).__name__}: {exc})") from exc

    def plan(self):
        """The program's execution plan at index 0."""
        return self.program.execution_plan[0]

    def input_specs(self):
        """An empty list: the input signature is read from the loaded method at run time."""
        return []  # taken from the loaded method at run time

    def output_names(self):
        """Names "output0", "output1" and on, one per output of the execution plan."""
        return [f"output{i}" for i in range(len(self.plan().outputs))]

    def instructions(self) -> List[Dict[str, Any]]:
        """Each instruction: a kernel call (operator name) or a delegate call (backend id)."""
        plan = self.plan()
        out = []
        for c in plan.chains:
            for ins in c.instructions:
                a = ins.instr_args
                kind = type(a).__name__
                if kind == "KernelCall":
                    op = plan.operators[a.op_index]
                    nm = op.name + (f".{op.overload}" if getattr(op, "overload", "") else "")
                    out.append({"kind": "kernel", "op": nm})
                elif kind == "DelegateCall":
                    out.append({"kind": "delegate", "backend": plan.delegates[a.delegate_index].id})
        return out

    def node_count(self):
        """The number of kernel and delegate instructions in the execution plan."""
        return len(self.instructions())


# ----------------------------------------------------------------------------- Truestar export

class TstarArtifact(Artifact):
    """A Truestar .tstar export, whose float64 meaning is the IR reference interpreter. It has no units.

    Args:
        path: the .tstar file.
        data: its bytes.

    Raises:
        ArtifactError: TS620 when the file cannot be loaded as a Truestar artifact.
    """
    format = TSTAR
    can_mean = True

    def __init__(self, path: str, data: bytes):
        super().__init__(path, data)
        from ..export import runner as R

        try:
            self.runner = R.load(path)
        except Exception as exc:
            raise ArtifactError(f"{path}: not a readable Truestar artifact ({type(exc).__name__}: {exc})") from exc

    def input_specs(self):
        """The (name, shape, numpy dtype) of each program input; -1 for a dimension that is not an int."""
        import torch

        out = []
        for v in self.runner.program.inputs:
            shape = tuple(int(d) if isinstance(d, int) else -1 for d in v.type.shape)
            out.append((v.name, shape, torch.empty(0, dtype=v.type.dtype).numpy().dtype.type))
        return out

    def output_names(self):
        """The names of the program outputs, in order."""
        return [v.name for v in self.runner.program.outputs]

    def node_count(self):
        """The number of nodes in the program."""
        return len(self.runner.program.nodes)

    def meaning64(self, feeds, wanted, unit=None):
        """Run the program with the reference executor and return its outputs as float64.

        Args:
            feeds: the input arrays, taken in order; their keys are not read.
            wanted: not read: every program output is returned.
            unit: not read.

        Returns:
            One float64 array per program output.
        """
        import torch

        from ..export import runner as R

        r = R.Runner(self.runner.artifact, executor="reference", cast_outputs=False)
        ins = [torch.from_numpy(np.ascontiguousarray(v)) for v in feeds.values()]
        outs = r(*ins)
        return [o.detach().cpu().double().numpy() for o in outs]


def load(path: str) -> Artifact:
    """Read an artifact file, detecting its format from its magic bytes or extension.

    Args:
        path: the .onnx, .tflite, .pte or .tstar file.

    Returns:
        The `Artifact` subclass for its format.

    Raises:
        ArtifactError: the path is missing, a directory, of an unknown format, or a Core ML model.
    """
    fmt = detect(path)
    if fmt == COREML:
        raise ArtifactError(COREML_REASON)
    with open(path, "rb") as f:
        data = f.read()
    return {ONNX: OnnxArtifact, TFLITE: TfliteArtifact, PTE: PteArtifact, TSTAR: TstarArtifact}[fmt](path, data)
