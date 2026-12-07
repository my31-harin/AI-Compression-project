#!/usr/bin/env python3
"""Write a Kaggle kernel-metadata.json from the push-script arguments."""
import json
import sys

path, user, slug, stage, gpu, datasets, shape = sys.argv[1:8]
meta = {
    "id": f"{user}/{slug}",
    "title": f"tadvc {stage}",
    "code_file": "_run_gen.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": gpu == "true",
    "enable_internet": True,
    "dataset_sources": json.loads(datasets),
    "competition_sources": [],
    "kernel_sources": [],
}
if shape:
    meta["machine_shape"] = shape
open(path, "w").write(json.dumps(meta, indent=2))
print(json.dumps({k: meta[k] for k in ("id", "enable_gpu") if k in meta}), end=" ")
print(meta.get("machine_shape", "default-shape"))
