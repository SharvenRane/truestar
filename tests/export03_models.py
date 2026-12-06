"""Small hybrid models for the deploy writers (ONNX opset 27 LinearAttention, LiteRT unrolled
recurrences): random weights, deterministic, no downloads, no transformers needed."""

import torch
import torch.nn.functional as F
from torch import nn

import truestar.linattn.torch_op  # noqa: F401  (registers torch.ops.truestar.linear_attention)


class LinAttnBlock(nn.Module):
    """A Gated DeltaNet style mixer: causal depthwise conv and SiLU on the projections, L2 normed
    q and k, a decay per head (or per key channel), beta for the delta rule, the recurrence as
    ``torch.ops.truestar.linear_attention`` (or ``_state`` with an initial state), an output
    projection and a residual."""

    def __init__(self, d=32, heads=2, dk=8, dv=8, rule="delta", per_channel=False, state=False, conv=4):
        super().__init__()
        self.h, self.dk, self.dv, self.rule, self.per_channel, self.state = heads, dk, dv, rule, per_channel, state
        self.q = nn.Linear(d, heads * dk, bias=False)
        self.k = nn.Linear(d, heads * dk, bias=False)
        self.v = nn.Linear(d, heads * dv, bias=False)
        self.conv = nn.Conv1d(heads * dk, heads * dk, conv, groups=heads * dk, padding=conv - 1, bias=False) \
            if conv else None
        self.a = nn.Linear(d, heads * dk if per_channel else heads)
        self.b = nn.Linear(d, heads)
        self.A = nn.Parameter(torch.linspace(0.5, 2.0, heads))
        self.o = nn.Linear(heads * dv, d, bias=False)

    def forward(self, x, s0=None):
        B, T, _ = x.shape
        q = self.q(x)
        if self.conv is not None:
            q = F.silu(self.conv(q.transpose(1, 2))[:, :, :T].transpose(1, 2))
        q = F.normalize(q.reshape(B, T, self.h, self.dk), dim=-1)
        k = F.normalize(self.k(x).reshape(B, T, self.h, self.dk), dim=-1)
        v = self.v(x).reshape(B, T, self.h, self.dv)
        if self.per_channel:
            g = -F.softplus(self.a(x)).reshape(B, T, self.h, self.dk)
        else:
            g = -F.softplus(self.a(x)) * self.A
        beta = torch.sigmoid(self.b(x)) if self.rule == "delta" else None
        scale = self.dk ** -0.5
        if self.state:
            o, S = torch.ops.truestar.linear_attention_state(q, k, v, g, beta, s0, self.rule, scale)
            return x + self.o(o.reshape(B, T, self.h * self.dv)), S
        o = torch.ops.truestar.linear_attention(q, k, v, g, beta, self.rule, scale)
        return x + self.o(o.reshape(B, T, self.h * self.dv))


def _init(m: nn.Module, seed: int) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (0.3 if p.dim() > 1 else 0.5))
    return m.eval()


def linattn(rule="delta", per_channel=False, state=False, conv=4, t=6, b=2):
    torch.manual_seed(0)
    m = _init(LinAttnBlock(rule=rule, per_channel=per_channel, state=state, conv=conv), 7)
    x = torch.randn(b, t, 32, generator=torch.Generator().manual_seed(1))
    if state:
        s0 = 0.1 * torch.randn(b, 2, 8, 8, generator=torch.Generator().manual_seed(2))
        return m, (x, s0)
    return m, (x,)
