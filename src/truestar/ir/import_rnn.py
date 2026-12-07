"""Recurrent layers over a symbolic sequence length (shapes03, docs/DYNAMIC_SHAPES.md).

``torch.nn.LSTM``, ``GRU`` and ``RNN`` trace as one aten op whose shape function steps through the
sequence, so torch.export fixes the length (a ``Dim`` on it fails with "specialized it to be a
constant") and the importer unrolled the layer over that one length (ROADMAP section 8). During an
import with a symbolic length each such layer instead calls ``truestar::rnn_seq``, an op whose shape
function keeps the length symbolic, and the importer turns it into one IR ``loop`` per layer and
direction: the step reads ``x[t]`` with ``select_dynamic``, runs the cell (the same IR ops as the
unrolled import, ``importer_extra._cell``) and writes ``h`` at ``t`` with ``index_copy``; step k of a
reverse direction reads and writes position T - 1 - k. One program serves every length.

Only the import sees the op: a layer whose length is fixed in the export, an unbatched input or
dropout in training mode keep torch's own forward and the unrolled import. An LSTM with a projection
(``proj_size``) takes the loop too (shapes03b): its h is [B, P], c stays [B, H], and the step ends with
the projection, as the unrolled import's cell does.
Author: Sharven Rane. 2026-11-30.
"""

from __future__ import annotations

import contextlib
from typing import Iterator, List

import torch

KINDS = {"LSTM": "lstm", "GRU": "gru"}


@torch.library.custom_op("truestar::rnn_seq", mutates_args=())
def rnn_seq(x: torch.Tensor, hx: List[torch.Tensor], params: List[torch.Tensor], kind: str, num_layers: int,
            bidirectional: bool, batch_first: bool, has_biases: bool) -> List[torch.Tensor]:
    """The layer's own aten op (eager runs of the swapped module give torch's result)."""
    if kind == "lstm":
        out = torch.lstm(x, hx, params, has_biases, num_layers, 0.0, False, bidirectional, batch_first)
    else:
        fn = {"gru": torch.gru, "rnn_tanh": torch.rnn_tanh, "rnn_relu": torch.rnn_relu}[kind]
        out = fn(x, hx[0], params, has_biases, num_layers, 0.0, False, bidirectional, batch_first)
    return [t.clone() for t in out]


@rnn_seq.register_fake
def _(x, hx, params, kind, num_layers, bidirectional, batch_first, has_biases):
    hidden = hx[0].shape[-1]
    dirs = 2 if bidirectional else 1
    shape = list(x.shape[:-1]) + [dirs * hidden]
    return [x.new_empty(shape)] + [h.new_empty(h.shape) for h in hx]


def _kind(m: torch.nn.Module):
    """The rnn_seq kind of a torch recurrent layer whose forward is torch's own, else None. A subclass
    with a forward of its own (steps around the recurrence) keeps it: torch.export traces it as written,
    since rnn_seq would replace the whole forward and drop those steps (hf525x)."""
    if type(m).forward not in (torch.nn.RNN.forward, torch.nn.LSTM.forward, torch.nn.GRU.forward):
        return None
    if isinstance(m, torch.nn.RNN):
        return "rnn_tanh" if m.nonlinearity == "tanh" else "rnn_relu"
    return KINDS.get(type(m).__name__) if isinstance(m, (torch.nn.LSTM, torch.nn.GRU)) else None


def _forward(m: torch.nn.Module, orig, kind: str):
    def forward(x, hx=None):
        if (x.dim() != 3 or (m.training and m.dropout > 0)
                or not isinstance(x.shape[1 if m.batch_first else 0], torch.SymInt)):
            return orig(x, hx)
        b = x.shape[0 if m.batch_first else 1]
        n = m.num_layers * (2 if m.bidirectional else 1)
        if hx is None:
            z = x.new_zeros((n, b, m.hidden_size))
            p = getattr(m, "proj_size", 0)
            hx = (x.new_zeros((n, b, p)) if p else z.clone(), z) if kind == "lstm" else z
        states = list(hx) if kind == "lstm" else [hx]
        out = torch.ops.truestar.rnn_seq(x, states, list(m._flat_weights), kind, m.num_layers, m.bidirectional,
                                         m.batch_first, m.bias)
        return (out[0], (out[1], out[2])) if kind == "lstm" else (out[0], out[1])
    return forward


@contextlib.contextmanager
def symbolic_rnns(model: torch.nn.Module) -> Iterator[int]:
    """During the block every recurrent layer of ``model`` calls ``truestar::rnn_seq`` when its sequence
    length is symbolic; yields how many layers were swapped."""
    swapped = []
    for m in model.modules():
        kind = _kind(m)
        if kind is not None and "forward" not in vars(m):
            m.forward = _forward(m, m.forward, kind)
            swapped.append(m)
    try:
        yield len(swapped)
    finally:
        for m in swapped:
            del m.forward


def register_handler() -> None:
    """Register the importer of ``torch.ops.truestar.rnn_seq``: each layer and direction as a loop over
    the time steps of one cell.
    """
    from .core import Builder
    from .importer import _emit_multi, aten
    from .importer_extra import _cell, _op, _reshape

    class _Body:
        """The emitter interface of importer_extra._cell over a loop body's builder."""

        def __init__(self, b):
            self.b = b

        def emit(self, op, inputs, **attrs):
            return self.b.op(op, *inputs, **attrs)

    def one_direction(c, kind, seq, h0, c0, weights, hidden, reverse):
        """One loop over the time major sequence seq [T, B, F]: (outputs [T, B, P], h_n, c_n), P the
        size of h (hidden, or proj_size with a projection weight w_hr)."""
        T, B = seq.type.shape[0], seq.type.shape[1]
        w_ih, w_hh, b_ih, b_hh, w_hr = weights
        out_size = h0.type.shape[-1]
        b = Builder("rnn_step")
        k = b.input("t", torch.int64, ())
        h = b.input("h", h0.type.dtype, h0.type.shape)
        cs = b.input("c", c0.type.dtype, c0.type.shape) if c0 is not None else None
        buf = b.input("out", seq.type.dtype, (T, B, out_size))
        xs = b.input("xs", seq.type.dtype, seq.type.shape)
        ws = [b.input(f"w{i}", w.type.dtype, w.type.shape) for i, w in enumerate((w_ih, w_hh))]
        bs = [None if v is None else b.input(f"b{i}", v.type.dtype, v.type.shape) for i, v in enumerate((b_ih, b_hh))]
        wr = None if w_hr is None else b.input("wr", w_hr.type.dtype, w_hr.type.shape)
        e = _Body(b)
        # step k of a reverse direction is position T - 1 - k: read there and write there
        pos = b.op("sub", b.op("dim_scalar", expr=T - 1, dtype=torch.int64), k) if reverse else k
        x_t = b.op("select_dynamic", xs, pos, dim=0)
        h2, c2 = _cell(e, kind, x_t, h, cs, ws[0], ws[1], bs[0], bs[1], hidden, wr)
        at = b.op("reshape", pos, shape=[1])
        buf2 = b.op("index_copy", buf, at, b.op("reshape", h2, shape=[1, B, out_size]), dim=0)
        carried = [h2] + ([c2] if cs is not None else []) + [buf2]
        body = b.build(carried)
        init = [h0] + ([c0] if c0 is not None else [])
        zeros = c.emit("full", [], shape=[T, B, out_size], value=0, dtype=seq.type.dtype)
        extra = [seq, w_ih, w_hh] + [v for v in (b_ih, b_hh, w_hr) if v is not None]
        outs = _emit_multi(c, "loop", init + [zeros] + extra, n_carried=len(init) + 1, body=body, trip_count=T)
        hn = outs[0]
        cn = outs[1] if c0 is not None else None
        return outs[len(init)], hn, cn

    @aten("truestar.rnn_seq.default")
    def _rnn_seq(c, a):
        kind = a["kind"]
        x = c.tensor(a["x"])
        hx = [c.tensor(t) for t in a["hx"]]
        params = [c.tensor(p) for p in a["params"]]
        layers, bi, bf, has_b = int(a["num_layers"]), bool(a["bidirectional"]), bool(a["batch_first"]), \
            bool(a["has_biases"])
        dirs = 2 if bi else 1
        h0, c0 = hx[0], (hx[1] if kind == "lstm" else None)
        proj = c0 is not None and c0.type.shape[2] != h0.type.shape[2]
        per = (4 if has_b else 2) + (1 if proj else 0)
        hidden = c0.type.shape[2] if proj else h0.type.shape[2]
        out_size = h0.type.shape[2]
        b_ = x.type.shape[0 if bf else 1]
        layer_in = _op(c, "permute", x, dims=[1, 0, 2]) if bf else x          # [T, B, F]
        hn, cn = [], []
        for layer in range(layers):
            outs = []
            for d in range(dirs):
                k = (layer * dirs + d) * per
                weights = ((params[k], params[k + 1]) + ((params[k + 2], params[k + 3]) if has_b else (None, None))
                           + ((params[k + per - 1],) if proj else (None,)))
                slot = layer * dirs + d
                h = _op(c, "select", h0, dim=0, index=slot)
                cs = _op(c, "select", c0, dim=0, index=slot) if c0 is not None else None
                ys, h_n, c_n = one_direction(c, kind, layer_in, h, cs, weights, hidden, reverse=d == 1)
                outs.append(ys)
                hn.append(_reshape(c, h_n, [1, b_, out_size]))
                if c_n is not None:
                    cn.append(_reshape(c, c_n, [1, b_, hidden]))
            layer_in = outs[0] if dirs == 1 else _op(c, "cat", *outs, dim=2)
        out = _op(c, "permute", layer_in, dims=[1, 0, 2]) if bf else layer_in
        h_n = hn[0] if len(hn) == 1 else _op(c, "cat", *hn, dim=0)
        res = [out, h_n]
        if kind == "lstm":
            res.append(cn[0] if len(cn) == 1 else _op(c, "cat", *cn, dim=0))
        return res
