# CPU referee for verifiable inference (`truestar.referee`)

Written 2026-11-30. Code: `src/truestar/referee/`; tests
`tests/test_referee.py`.

## Problem

Decentralized and outsourced inference needs a way to settle "did this worker compute what it
claims". Zero knowledge proofs are far too slow for LLMs; trusted hardware trusts the vendor;
optimistic schemes settle disputes by re executing an operator, but because GPUs of different
models give different bits they compare within tolerance regions calibrated per operator and
accelerator, or emulate each GPU generation's rounding on a CPU.

## Prior work

The game is the refereed delegation of computation scheme (Canetti, Riva and Rothblum, 2013) applied
to ML: Verde (arXiv 2502.19405) and TAO (arXiv 2510.16028) also bisect to one operator. What is new
here is the leaf: Truestar's same bits mode makes the final one op comparison exact, with no
tolerance region and no per GPU emulator.

## Design

Truestar's same bits mode (deterministic, round once math, order free sums; portable tensor cores
for half precision dots) gives one answer per op on every device. A dispute can therefore end with
an exact comparison of bits on one op, rerun on a CPU: no tolerance, no emulator.

1. **Trace.** A worker runs the program (a chain of Truestar kernels) and records per op the hashes
   of its inputs and output. Leaves are chained, `leaf_i = H(leaf_{i-1} | i | op | in | out)`, so
   two traces that differ at an op differ at every later leaf; the leaves are committed with a
   Merkle root.
2. **Challenge.** Anyone reruns (on any device) and compares roots. Equal roots end it.
3. **Bisection.** Each round both parties reveal one leaf with its Merkle proof against their
   committed roots; chained leaves make the first difference monotone, so ceil(log2 n) rounds find
   it. A revealed leaf that fails its proof loses the game.
4. **Referee.** At the first differing op both parties agree on every earlier leaf, hence on the
   hashes of the op's inputs. The claimer hands over the input tensors; the referee checks their
   hashes, reruns that one op on a CPU in same bits mode and compares the output hash with both
   claims: claimer wrong, challenger wrong, or both.

Checks the referee makes (each has an adversarial test): every revealed leaf is proved against the
committed root at its own index; at the disputed op each party's revealed record and previous leaf
must rebuild its committed leaf (a party cannot commit one record and reveal another); each input
hash must equal the committed program input or the agreed output of the producing op, so a false
input hash blames only its author; hashes are domain separated (leaf, node, start). Differing roots
never end with no one to blame.

Costs: O(log n) hashes per bisection round (one leaf and its proof per party), plus O(d log n) at the
final op, where d is how far back the op reads its inputs (the segment check reveals every leaf from
the producer to the agreed leaf; an independent check measured 32 to 102 hashes on 4 to 7 op programs); one op
on the CPU. The portable mode's GPU cost is paid by workers
that opt in, or only for sampled requests (docs/CROSS_VENDOR.md gives its measured range).

Scope now: ops the CPU backend runs in same bits mode (pointwise, softmax, row sums, max pool).
Half precision linear layers have a CPU twin (`tcexact.emulate_matmul`) not yet wired here;
attention and convolution have none yet. A production version adds signatures on roots, a timeout
per round and data availability for the inputs.

## Demo (tests/test_referee.py)

x -> silu -> softmax -> multiply by x -> row sums: four kernels, 64 x 1000. A cheating worker
changes one ulp of one element at op k (inside an allclose tolerance, checked in the test). For
every k the referee names the claimer at op k in at most 2 rounds with under 80 hashes exchanged (bisection plus segment checks); a
cheating challenger is named the same way; a forged leaf fails its Merkle proof. GPU (G14, RTX 5060
Laptop, 11-30, under the G14 queue): the GPU worker's trace equals the CPU trace bit for bit on all
four ops, and a GPU cheat at op 1 is named by the CPU referee in 2 rounds, 41 hashes and a 1.6 ms CPU
rerun (current protocol, commit bb79af86; log reports/edge_certs/g14_gpu_2026-11-30.log in the research
folder). One GPU model so far.
