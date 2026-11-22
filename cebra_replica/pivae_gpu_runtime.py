"""Load the Windows GPU DLLs before running the existing TensorFlow piVAE code."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("script", nargs="?")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    runtime = args.runtime_dir.resolve()
    dll = runtime / "zlibwapi.dll"
    if not dll.is_file():
        raise RuntimeError(f"Missing GPU dependency: {dll}")
    directories = [runtime, Path(sys.prefix) / "Library" / "bin", Path(sys.prefix)]
    handles = []
    if os.name == "nt":
        for directory in directories:
            if directory.is_dir():
                handles.append(os.add_dll_directory(str(directory)))
        os.environ["PATH"] = os.pathsep.join(map(str, directories)) + os.pathsep + os.environ.get("PATH", "")
        handles.append(ctypes.WinDLL(str(dll)))
    os.environ["PIVAE_GPU_RUNTIME_DLL_SHA256"] = hashlib.sha256(dll.read_bytes()).hexdigest()

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("piVAE GPU requested but TensorFlow cannot see a GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if args.probe:
        with tf.device("/GPU:0"):
            values = tf.ones((2, 10, 120))
            kernel = tf.Variable(tf.ones((3, 120, 8)))
            with tf.GradientTape() as tape:
                result = tf.nn.conv1d(values, kernel, stride=1, padding="SAME")
                loss = tf.reduce_mean(result)
            gradient = tape.gradient(loss, kernel)
            finite = bool(tf.reduce_all(tf.math.is_finite(gradient)).numpy())
        if "GPU:0" not in result.device or not finite:
            raise RuntimeError(f"GPU convolution probe failed: {result.device}, finite={finite}")
        print(json.dumps({
            "status": "gpu_probe_passed", "python": sys.executable,
            "tensorflow": tf.__version__, "device": result.device,
            "gpu": tf.config.experimental.get_device_details(gpus[0]).get("device_name"),
            "convolution_gradient_finite": finite,
            "zlibwapi_path": str(dll),
            "zlibwapi_sha256": os.environ["PIVAE_GPU_RUNTIME_DLL_SHA256"],
        }), flush=True)
        return
    if not args.script:
        parser.error("Provide a script or --probe")
    script = Path(args.script).resolve()
    sys.argv = [str(script), *args.script_args]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
