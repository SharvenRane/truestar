"""Is TensorFlow's matmul on this GPU going through cuBLAS? Times a 4096^3 float32 matmul eagerly."""
import time
import tensorflow as tf

tf.config.experimental.enable_tensor_float_32_execution(False)
with tf.device("/GPU:0"):
    a = tf.random.normal((4096, 4096))
    b = tf.matmul(a, a)
    tf.test.experimental.sync_devices()
    t = time.perf_counter()
    for _ in range(10):
        b = tf.matmul(a, a)
    tf.test.experimental.sync_devices()
    print("RESULT eager matmul ms", (time.perf_counter() - t) / 10 * 1e3, b.device)
