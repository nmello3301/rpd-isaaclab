"""Convert staged pickle episode files to TFRecord shards and TFDS dataset.

This script runs in a SEPARATE Python process (no Isaac Sim) so that
TensorFlow can be imported without DLL conflicts.

Called by record_successful_episodes.py via subprocess after Isaac Sim exits.
Can also be called manually:

    python convert_to_tfrecords.py \\
        --dataset_name push_cube_angle1_rpd_dataset \\
        --staged_dir datasets/push_a1/push_cube_angle1_rpd_dataset/staged \\
        --output_dir datasets/push_a1 \\
        --isaaclab_root .
"""

import argparse
import importlib.util
import pickle
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name",  required=True)
parser.add_argument("--staged_dir",    required=True)
parser.add_argument("--output_dir",    required=True)
parser.add_argument("--isaaclab_root", default=".")
args = parser.parse_args()

dataset_name  = args.dataset_name
staged_dir    = Path(args.staged_dir)
output_dir    = Path(args.output_dir)
isaaclab_root = Path(args.isaaclab_root)

print(f"[converter] dataset_name={dataset_name}")
print(f"[converter] staged_dir={staged_dir}")
print(f"[converter] output_dir={output_dir}")

# ── Import TF (safe here — no Isaac Sim in this process) ──────────────────
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # force CPU — avoids CUDA init

import tensorflow as tf
import tensorflow_datasets as tfds

print(f"[converter] TF version: {tf.__version__}  TFDS: {tfds.__version__}")

# ── TFRecord helper functions ──────────────────────────────────────────────

def _bytes_feat(v: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))

def _int64_feat(v: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[v]))

def _float_feat_list(arrays) -> tf.train.FeatureList:
    return tf.train.FeatureList(feature=[
        tf.train.Feature(float_list=tf.train.FloatList(value=a.tolist()))
        for a in arrays
    ])

def _bytes_feat_list(byte_seq) -> tf.train.FeatureList:
    return tf.train.FeatureList(feature=[
        tf.train.Feature(bytes_list=tf.train.BytesList(value=[b]))
        for b in byte_seq
    ])

def _int64_feat_list(vals) -> tf.train.FeatureList:
    return tf.train.FeatureList(feature=[
        tf.train.Feature(int64_list=tf.train.Int64List(value=[v]))
        for v in vals
    ])


def episode_to_sequence_example(
    steps: list[dict],
    episode_id: str,
    task: str,
) -> tf.train.SequenceExample:
    n = len(steps)
    context = tf.train.Features(feature={
        "episode_id":     _bytes_feat(episode_id.encode()),
        "task":           _bytes_feat(task.encode()),
        "success":        _int64_feat(1),
        "episode_length": _int64_feat(n),
    })
    feature_lists = tf.train.FeatureLists(feature_list={
        "image":    _bytes_feat_list([s["image"].tobytes() for s in steps]),
        "state":    _float_feat_list([s["state"]   for s in steps]),
        "action":   _float_feat_list([s["action"]  for s in steps]),
        "reward":   _float_feat_list([np.array([s["reward"]], dtype=np.float32) for s in steps]),
        "is_first": _int64_feat_list([int(s["is_first"])    for s in steps]),
        "is_last":  _int64_feat_list([int(s["is_last"])     for s in steps]),
        "is_terminal": _int64_feat_list([int(s["is_terminal"]) for s in steps]),
        "language_instruction": _bytes_feat_list([
            s["language_instruction"].encode() for s in steps
        ]),
    })
    return tf.train.SequenceExample(context=context, feature_lists=feature_lists)


# ── Step 1: Convert pickle shards → TFRecord shards ───────────────────────

tfrecord_dir = staged_dir.parent / "staged_tfrecords"
tfrecord_dir.mkdir(parents=True, exist_ok=True)

pkl_shards = sorted(staged_dir.glob("shard_*.pkl"))
if not pkl_shards:
    print(f"[converter] No pickle shards found in {staged_dir}")
    # Check if TFRecord shards already exist (pre-converted run)
    tfrecord_shards = sorted(staged_dir.glob("shard_*.tfrecord"))
    if tfrecord_shards:
        print(f"[converter] Found {len(tfrecord_shards)} existing TFRecord shards — using them")
        tfrecord_dir = staged_dir  # already converted
    else:
        print("[converter] Nothing to convert. Exiting.")
        sys.exit(1)

total_eps = 0
shard_out_idx = 0

for pkl_path in pkl_shards:
    print(f"[converter] Processing {pkl_path.name} ...")
    with open(pkl_path, "rb") as f:
        episodes = pickle.load(f)

    out_path = tfrecord_dir / f"shard_{shard_out_idx:05d}.tfrecord"
    with tf.io.TFRecordWriter(str(out_path)) as w:
        for ep in episodes:
            se = episode_to_sequence_example(ep["steps"], ep["episode_id"], ep["task"])
            w.write(se.SerializeToString())
    n = len(episodes)
    total_eps += n
    print(f"[converter]   → shard_{shard_out_idx:05d}.tfrecord ({n} eps)")
    shard_out_idx += 1

print(f"[converter] Converted {total_eps} episodes to TFRecords in {tfrecord_dir}")

# ── Step 2: Build TFDS dataset from TFRecord shards ───────────────────────

builder_py = isaaclab_root / "datasets" / dataset_name / f"{dataset_name}.py"

if not builder_py.exists():
    print(f"[converter] TFDS builder not found at {builder_py}. Staged TFRecords at: {tfrecord_dir}")
    sys.exit(0)

spec = importlib.util.spec_from_file_location(dataset_name, str(builder_py))
mod  = importlib.util.module_from_spec(spec)
sys.modules[dataset_name] = mod
spec.loader.exec_module(mod)

builder_cls = None
for attr in vars(mod).values():
    if (isinstance(attr, type)
            and issubclass(attr, tfds.core.GeneratorBasedBuilder)
            and attr is not tfds.core.GeneratorBasedBuilder
            and getattr(attr, "DATASET_NAME", "") != ""):
        builder_cls = attr
        break

if builder_cls is None:
    print(f"[converter] No concrete GeneratorBasedBuilder in {builder_py}")
    sys.exit(1)

print(f"[converter] Building TFDS dataset with {builder_cls.__name__} ...")
builder = builder_cls(data_dir=str(output_dir))
builder.download_and_prepare(
    download_config=tfds.download.DownloadConfig(manual_dir=str(tfrecord_dir)),
)
final_dir = output_dir / dataset_name / str(builder.VERSION)
print(f"[converter] TFDS dataset written to {final_dir}")
print(f"[converter] Done. {total_eps} episodes available.")
