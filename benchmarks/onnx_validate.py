"""Re-export fixtures, check ONNX Runtime parity and measure the installed C ABI.

    python -m pip install onnx==1.24.0 onnxruntime==1.32.0 numpy==2.5.5 protobuf==7.37.0
    python benchmarks/onnx_validate.py --check
    python benchmarks/onnx_validate.py results.json --library zig-out/bin/zig_ml.dll --cuda --timing 8

Use --generate to refresh the checked-in fixtures after changing their definitions.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys
from time import perf_counter_ns as now

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "tests" / "models"
ABI = 1
BACKENDS = {"cpu": 0, "cuda": 1}
WARMUPS, CALLS = 20, 1000
ATOL, RTOL = 1e-5, 1e-4
SEED = 42


def inputs():
    return {
        "demo": np.array([[1, 2], [-2, 1]], np.float32),
        "residual": np.array([[1, 2], [-3, 4]], np.float32),
        "gemm": np.array([[1, 2, 3], [-1, 0, 2]], np.float32),
        "dense_residual": ((np.arange(16 * 128) % 31 - 15) / 16).astype(np.float32).reshape(16, 128),
    }


def export(name, x):
    import onnx
    from onnx import TensorProto, helper as h, numpy_helper

    def info(key, shape):
        return h.make_tensor_value_info(key, TensorProto.FLOAT, shape)

    def tensor(key, values):
        array = np.asarray(values, dtype=np.float32)
        # Exercise both packed float_data and the raw_data representation.
        if name == "gemm":
            return h.make_tensor(key, TensorProto.FLOAT, array.shape, array.ravel())
        return numpy_helper.from_array(array, name=key)

    if name == "demo":
        params = [tensor("w1", [[1, -1, 1], [0, 1, 2]]), tensor("b1", [1, 0, -1]),
                  tensor("w2", [[2], [-1], [1]]), tensor("b2", [0.5])]
        nodes = [h.make_node("Gemm", ["x", "w1", "b1"], ["z"]),
                 h.make_node("Relu", ["z"], ["hidden"]),
                 h.make_node("Gemm", ["hidden", "w2", "b2"], ["y"])]
        outputs = [info("y", [2, 1])]
    elif name == "gemm":
        params = [tensor("w", [[1, 0, -1], [0, 1, 2], [2, -1, 0], [-1, -1, 1]]),
                  tensor("b", [[0.25, -1, 1.5, 0.5]])]
        nodes = [h.make_node("Gemm", ["x", "w", "b"], ["y"],
                             transA=0, transB=1, alpha=-0.5, beta=2.0)]
        outputs = [info("y", [2, 4])]
    else:
        if name == "residual":
            params = [tensor("w", [[2, -1], [-1, 1]]), tensor("b", [1, -2])]
        else:
            # Same periodic inputs and parameters as src/bench.zig, with a skip connection.
            p = (np.arange(128 * 128 + 128) % 17 - 8) / 64
            params = [tensor("w", p[:-128].reshape(128, 128)), tensor("b", p[-128:])]
        nodes = [h.make_node("MatMul", ["x", "w"], ["product"]),
                 h.make_node("Add", ["product", "b"], ["z"]),
                 h.make_node("Relu", ["z"], ["hidden"]),
                 h.make_node("Add", ["hidden", "x"], ["y"])]
        outputs = [info("y", x.shape)]
        if name == "residual":
            outputs.append(info("hidden", x.shape))  # Export in reverse production order.
    graph = h.make_graph(nodes, name, [info("x", x.shape)], outputs, initializer=params)
    model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 13)])
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(deterministic=True)


def fixture(name):
    return MODELS / (name + ".onnx")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def references(generate):
    import onnxruntime as ort

    config = ort.SessionOptions()
    config.intra_op_num_threads = 1
    config.inter_op_num_threads = 1
    config.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    known = {"demo": [7.5, -2.5], "residual": [2, 2, -3, 9, 1, 0, 0, 5],
             "gemm": [1.5, -6, 3, 1, 2, -4, 4, -0.5]}
    rng = np.random.default_rng(SEED)
    for name, x in inputs().items():
        data = export(name, x)
        path = fixture(name)
        if generate:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if data != path.read_bytes():
            raise ValueError(f"Fixture differs from deterministic export: {path}")
        session = ort.InferenceSession(data, sess_options=config, providers=["CPUExecutionProvider"])
        shapes = {out.name: out.shape for out in session.get_outputs()}
        batches = [x, *(rng.standard_normal(x.shape, dtype=np.float32) for _ in range(8))]
        expected = []
        for batch in batches:
            outputs = session.run(None, {"x": batch})
            for y, shape in zip(outputs, shapes.values(), strict=True):
                if list(y.shape) != shape or y.dtype != np.float32 or not np.isfinite(y).all():
                    raise ValueError(f"Unexpected ONNX Runtime output for {name}")
            expected.append(np.concatenate([y.ravel() for y in outputs]))
        if name in known:
            np.testing.assert_array_equal(expected[0], known[name])
        print(name, "bytes", len(data), "input", x.shape, "outputs", shapes, "batches", len(batches))
        yield name, data, shapes, batches, np.stack(expected)


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    u32, size, handle = ct.c_uint32, ct.c_size_t, ct.c_void_p
    fp = ct.POINTER(ct.c_float)
    for op, args, result in (
        ("abi_version", [], u32),
        ("create", [u32, u32, ct.POINTER(handle)], u32),
        ("prepare", [handle, ct.c_char_p, size], u32),
        ("lengths", [handle, ct.POINTER(size), ct.POINTER(size)], u32),
        ("run", [handle, fp, size, fp, size], u32),
        ("wait", [handle], u32),
        ("last_error", [handle], ct.c_char_p),
        ("destroy", [handle], None),
    ):
        fn = getattr(lib, "zml_" + op)
        fn.argtypes, fn.restype = args, result
    if lib.zml_abi_version() != ABI:
        raise ValueError("Incompatible Zig ML ABI")
    return lib


def execute(lib, name, backend, batches, output_len, timed=False):
    h = ct.c_void_p()
    info = dict(model=name, backend=backend)

    def check(status):
        if status:
            detail = lib.zml_last_error(h) if h else b"create"
            raise RuntimeError(f"{name}/{backend} status {status}: {detail!r}")

    data = fixture(name).read_bytes()
    start = now()
    check(lib.zml_create(ABI, BACKENDS[backend], ct.byref(h)))
    info["create_ns"] = now() - start
    try:
        start = now()
        check(lib.zml_prepare(h, data, len(data)))
        info["prepare_ns"] = now() - start
        ni, no = ct.c_size_t(), ct.c_size_t()
        check(lib.zml_lengths(h, ct.byref(ni), ct.byref(no)))
        if (ni.value, no.value) != (batches[0].size, output_len):
            raise ValueError(f"{name}/{backend} returned the wrong buffer lengths")
        outputs = np.full((len(batches), output_len), np.nan, dtype=np.float32)
        run, wait = lib.zml_run, lib.zml_wait
        fp = ct.POINTER(ct.c_float)
        for x, y in zip(batches, outputs, strict=True):
            args = h, x.ctypes.data_as(fp), x.size, y.ctypes.data_as(fp), y.size
            start = now()
            check(run(*args))
            check(wait(h))
            info["first_ns"] = now() - start
            if timed:
                for _ in range(WARMUPS):
                    check(run(*args))
                    check(wait(h))
                y.fill(np.nan)
                samples = []
                for _ in range(CALLS):
                    start = now()
                    status = run(*args) or wait(h)
                    elapsed = now() - start
                    check(status)
                    samples.append(elapsed)
                info["samples_ns"] = samples
        return outputs, info
    finally:
        lib.zml_destroy(h)


def fingerprint(scores):
    # The canonical fixtures are exact binary fractions. Normalize signed zero.
    return digest((scores + np.float32(0)).astype("<f4").tobytes())


def order(rep, backends):
    names = list(inputs())
    for index in range(len(names)):
        name = names[(index + rep) % len(names)]
        for backend in (backends if (rep + names.index(name)) % 2 == 0 else backends[::-1]):
            yield name, backend


def worker(path, rep, backends):
    # A fresh process avoids inheriting library and GPU setup from validation.
    xs = inputs()
    output_lens = {"demo": 2, "residual": 8, "gemm": 8, "dense_residual": 16 * 128}
    start = now()
    lib = library(path)
    result = dict(load_ns=now() - start, rows=[])
    for name, backend in order(rep, backends):
        out, row = execute(lib, name, backend, [xs[name]], output_lens[name], timed=True)
        row["output_sha256"] = fingerprint(out[0])
        result["rows"].append(row)
    print(json.dumps(result))


def evaluate(args, backends):
    import onnx
    import onnxruntime as ort
    from google.protobuf import __version__ as protobuf

    lib = library(args.library)
    report = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        library_sha256=digest(args.library.read_bytes()), os=platform.platform(),
        abi=ABI, python=platform.python_version(), numpy=np.__version__, protobuf=protobuf,
        onnx=onnx.__version__, onnxruntime=ort.__version__, reference="CPUExecutionProvider",
        ir_version=9, opset=13, seed=SEED, atol=ATOL, rtol=RTOL, backends=backends, models={},
        repetitions=args.timing, warmups=WARMUPS, calls=CALLS, runs=[],
    )
    for name, data, shapes, batches, expected in references(False):
        model = dict(model_sha256=digest(data), input_shape=list(batches[0].shape), output_shapes=shapes,
                     input_sha256=digest(np.stack(batches).astype("<f4").tobytes()),
                     canonical_sha256=fingerprint(expected[0]), batches=len(batches), results={})
        for backend in backends:
            observed, _ = execute(lib, name, backend, batches, expected.shape[1])
            np.testing.assert_array_equal(observed[0], expected[0])
            np.testing.assert_allclose(observed, expected, rtol=RTOL, atol=ATOL, equal_nan=False)
            error = np.abs(observed.astype(np.float64) - expected)
            model["results"][backend] = dict(verified=int(error.size), max_abs=float(error.max()))
        report["models"][name] = model
    for rep in range(args.timing):
        cmd = [sys.executable, "-B", __file__, "--worker", str(rep), "--library", str(args.library)]
        if args.cuda:
            cmd.append("--cuda")
        report["runs"].append(json.loads(subprocess.check_output(cmd)))
    return report


def summarize(report):
    models = report["models"]
    runs = report["runs"]
    backends = report["backends"]
    if (list(models) != list(inputs()) or len(runs) != report["repetitions"]
            or (report["warmups"], report["calls"]) != (WARMUPS, CALLS)):
        raise ValueError("Unexpected models or repetitions")
    for rep, run in enumerate(runs):
        if [(r["model"], r["backend"]) for r in run["rows"]] != list(order(rep, backends)):
            raise ValueError("Unexpected benchmark order")
        for row in run["rows"]:
            times = row["samples_ns"]
            if (len(times) != CALLS or min(times) <= 0
                    or row["output_sha256"] != models[row["model"]]["canonical_sha256"]):
                raise ValueError("Invalid samples or output")
    for name, model in models.items():
        for backend in backends:
            result = model["results"][backend]
            print(name, backend, "checked", result["verified"], "max abs", result["max_abs"])
            if not runs:
                continue
            rows = [r for run in runs for r in run["rows"]
                    if (r["model"], r["backend"]) == (name, backend)]
            times = sorted(t for r in rows for t in r["samples_ns"])
            p95, p99 = [times[math.ceil(len(times) * q) - 1] for q in (0.95, 0.99)]
            rate = round(model["input_shape"][0] * 1e9 / mean(times))
            print("  median/p95/p99 ns", median(times), p95, p99, "examples/s", rate,
                  "median prepare ns", median(r["prepare_ns"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", help="JSON results path")
    parser.add_argument("--library", type=Path, help="Installed Zig ML shared library")
    parser.add_argument("--cuda", action="store_true", help="Also check the explicit CUDA backend")
    parser.add_argument("--timing", type=int, default=0, help="Fresh processes for C ABI wall timing")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true", help="Write and verify the fixtures")
    mode.add_argument("--check", action="store_true", help="Verify fixture exports with ONNX Runtime")
    mode.add_argument("--summarize", action="store_true", help="Recompute summaries from saved JSON")
    mode.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.generate or args.check:
        for _ in references(args.generate):
            pass
        return
    if args.summarize:
        if not args.file:
            parser.error("Specify an existing results file")
        return summarize(json.loads(args.file.read_text(encoding="utf-8")))
    if not args.library or args.timing < 0:
        parser.error("Specify --library and a nonnegative process count")
    backends = list(BACKENDS) if args.cuda else ["cpu"]
    if args.worker is not None:
        return worker(args.library, args.worker, backends)
    if not args.file:
        parser.error("Specify a results file")
    report = evaluate(args, backends)
    summarize(report)
    args.file.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
                         encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
