#!/usr/bin/env python
"""
Single-GPU Benchmark Runner
============================
Runs all experiments sequentially on a single GPU.

Usage:
    python kaggle_dual_gpu.py
"""

import subprocess
import sys
import os
import torch
import time


def main():
    n_gpus = torch.cuda.device_count()
    if n_gpus > 0:
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🔍 Detected GPU: {name} ({vram:.1f} GB)")
    else:
        print("🔍 No GPU detected — running on CPU")

    print(f"\n🚀 Running all experiments on single GPU (all 5 seeds)...")
    print("=" * 60)

    start = time.time()

    # Set to use only GPU 0
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"

    # Run all seeds on one GPU sequentially
    proc = subprocess.Popen(
        [sys.executable, "-u", "run_benchmark.py",
         "--datasets", "CICIDS2017", "UNSW-NB15",
         "--seeds", "42", "123", "456", "789", "1024"],
        env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1
    )
    print(f"✅ Started (PID {proc.pid}) — seeds [42, 123, 456, 789, 1024]")
    print()

    # Stream output live
    for line in iter(proc.stdout.readline, ''):
        print(line, end='', flush=True)

    returncode = proc.wait()

    elapsed = time.time() - start
    hours = int(elapsed // 3600)
    mins = int((elapsed % 3600) // 60)

    print(f"\n{'='*60}")
    print(f"🏁 Finished (exit={returncode}) — Total time: {hours}h {mins}m")
    print(f"{'='*60}")

    # Merge results
    print("\n📊 Merging results...")
    merge_results()

    # Generate tables
    print("📋 Generating publication tables...")
    subprocess.run([sys.executable, "generate_tables.py"])
    print("\n✅ Results saved to outputs/benchmark_results/")


def merge_results():
    """Merge individual JSON result files into all_results.json."""
    import json
    import glob

    results_dir = "outputs/benchmark_results"
    pattern = os.path.join(results_dir, "*_seed*.json")
    result_files = sorted(glob.glob(pattern))

    if not result_files:
        print("   ⚠ No individual result files found in outputs/benchmark_results/")
        return

    all_results = []
    for f in result_files:
        try:
            with open(f, 'r') as fh:
                result = json.load(fh)
                all_results.append(result)
        except Exception as e:
            print(f"   ⚠ Could not load {f}: {e}")

    # Save combined results
    combined_path = os.path.join(results_dir, "all_results.json")
    with open(combined_path, 'w') as fh:
        json.dump(all_results, fh, indent=2)

    print(f"   ✅ Merged {len(all_results)} experiments from {len(result_files)} files into all_results.json")


if __name__ == '__main__':
    main()
