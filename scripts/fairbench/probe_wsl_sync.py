"""How much does one host sync cost under WSL? Times a tiny jitted op with block_until_ready per call,
and 200 calls with one sync at the end. Also the same for TensorFlow with sync_devices."""
import time
import jax
import jax.numpy as jnp

x = jnp.ones((256,), jnp.float32)
f = jax.jit(lambda a: a + 1.0)
f(x).block_until_ready()
ts = []
for _ in range(200):
    t = time.perf_counter(); y = f(x); y.block_until_ready(); ts.append((time.perf_counter() - t) * 1e6)
ts.sort()
print("jax tiny op, sync per call: median us", ts[100])
t = time.perf_counter()
y = x
for _ in range(200):
    y = f(y)
y.block_until_ready()
print("jax tiny op, 200 calls one sync: us per call", (time.perf_counter() - t) / 200 * 1e6)
import tensorflow as tf
with tf.device("/GPU:0"):
    v = tf.ones((256,))
    g = tf.function(lambda a: a + 1.0, jit_compile=True)
    g(v)
    for name, sync in (("sync_devices", tf.test.experimental.sync_devices), ):
        ts = []
        for _ in range(200):
            t = time.perf_counter(); g(v); sync(); ts.append((time.perf_counter() - t) * 1e6)
        ts.sort(); print("tf tiny op,", name, "per call: median us", ts[100])
    ts = []
    for _ in range(200):
        t = time.perf_counter(); r = g(v); r.numpy(); ts.append((time.perf_counter() - t) * 1e6)
    ts.sort(); print("tf tiny op, .numpy() per call: median us", ts[100])
    t = time.perf_counter()
    for _ in range(200):
        r = g(v)
    sync()
    print("tf tiny op, 200 calls one sync: us per call", (time.perf_counter() - t) / 200 * 1e6)
