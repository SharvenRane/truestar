"""Where does the JAX and TensorFlow time go on the MLP? Pipelined (50 calls, one sync) against
sync per call, TF with and without XLA, and a bare 4096^3 matmul in each."""
import sys
import time
import numpy as np

which = sys.argv[1]
rng = np.random.default_rng(0)
x = rng.standard_normal((512, 1024)).astype(np.float32)
ws = [rng.standard_normal(s).astype(np.float32) * 0.02 for s in ((4096, 1024), (4096, 4096), (1024, 4096))]
a = rng.standard_normal((4096, 4096)).astype(np.float32)


def report(name, f, sync, n=50):
    for _ in range(5):
        f()
    sync()
    t = time.perf_counter()
    for _ in range(n):
        f()
    sync()
    pipe = (time.perf_counter() - t) / n * 1e3
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); sync(); ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    print(f"{which} {name}: pipelined {pipe:.3f} ms, sync per call {ts[n // 2]:.3f} ms", flush=True)


if which == "jax":
    import jax
    import jax.numpy as jnp
    for dt in (jnp.float32, jnp.bfloat16):
        jax.config.update("jax_default_matmul_precision", "highest")
        X = jnp.asarray(x, dt); W = [jnp.asarray(w, dt) for w in ws]; A = jnp.asarray(a, dt)
        mlp = jax.jit(lambda x: jax.nn.gelu(jax.nn.gelu(x @ W[0].T, approximate=True) @ W[1].T, approximate=True) @ W[2].T)
        mm = jax.jit(lambda p: p @ p)
        out = {}
        report(f"mlp {dt.__name__}", lambda: out.__setitem__("o", mlp(X)), lambda: out["o"].block_until_ready())
        report(f"matmul4096 {dt.__name__}", lambda: out.__setitem__("o", mm(A)), lambda: out["o"].block_until_ready())
else:
    import tensorflow as tf
    tf.config.experimental.enable_tensor_float_32_execution(False)
    with tf.device("/GPU:0"):
        for dt in (tf.float32, tf.bfloat16):
            X = tf.constant(x, dt); W = [tf.constant(w, dt) for w in ws]; A = tf.constant(a, dt)

            def mlp(x):
                h = tf.nn.gelu(tf.matmul(x, W[0], transpose_b=True), approximate=True)
                h = tf.nn.gelu(tf.matmul(h, W[1], transpose_b=True), approximate=True)
                return tf.matmul(h, W[2], transpose_b=True)
            for jit in (True, False):
                f = tf.function(mlp, jit_compile=jit)
                m = tf.function(lambda p: tf.matmul(p, p), jit_compile=jit)
                report(f"mlp {dt.name} jit={jit}", lambda: f(X), tf.test.experimental.sync_devices)
                report(f"matmul4096 {dt.name} jit={jit}", lambda: m(A), tf.test.experimental.sync_devices)
