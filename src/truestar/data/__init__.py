"""Deterministic data loading (docs/DATA.md).

``Loader`` serves the same batches on every machine, OS, worker count and worker mode, shards across
data parallel ranks with no overlap and no drop unless ``drop_last``, and resumes mid epoch from a
saved position. ``StreamLoader`` streams records from shard files with the same guarantees. Sources: ``ArraySource`` (in memory), ``MemmapSource`` (numpy memory maps),
``FolderSource`` (a folder of files), ``LinesSource`` and ``JsonLinesSource`` (text and JSONL).
"""

from .collate import collate, to_torch
from .errors import DATA_CODES, DataError
from .buckets import BucketLoader, bucket_plan
from .loader import Loader
from .order import epoch_order, mix_array, sample_key, sample_keys, shard
from .sources import ArraySource, FolderSource, JsonLinesSource, LinesSource, MemmapSource
from .stream import StreamLoader, json_lines, npy_rows, record_key
from .transforms import RandomCropFlip, ScaleToFloat32, key_ints

__all__ = ["Loader", "BucketLoader", "bucket_plan", "StreamLoader", "json_lines", "npy_rows", "record_key", "ArraySource", "MemmapSource", "FolderSource", "LinesSource", "JsonLinesSource",
           "RandomCropFlip", "ScaleToFloat32", "key_ints", "collate", "to_torch", "epoch_order", "sample_key", "sample_keys", "shard", "mix_array", "DataError", "DATA_CODES"]
