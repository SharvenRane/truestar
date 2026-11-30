"""Does TensorFlow create a GPU device here, and where does a matmul run?"""
import tensorflow as tf
print("RESULT physical", tf.config.list_physical_devices("GPU"))
print("RESULT logical", tf.config.list_logical_devices("GPU"))
tf.config.set_soft_device_placement(False)
with tf.device("/GPU:0"):
    a = tf.ones((8, 8))
    print("RESULT placed", (a @ a).device)
