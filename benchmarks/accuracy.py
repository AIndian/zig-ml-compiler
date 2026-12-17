"""Train two classifiers, then validate both CUDA precisions on unseen digits.

From the repository root with Python 3.13 and CUDA 13 available, run
    python -m pip install scikit-learn==1.7.2 numpy==2.5.5 scipy==1.18.1
    python benchmarks/accuracy.py accuracy.json --zig zig
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess

import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
HELD_OUT = 360
BUILD = ["build", "accuracy-bin", "-Dcuda=true", "-Doptimize=fast"]
BUDGET = dict(max_accuracy_loss_pp=1.0, min_agreement_pct=99.0,
              max_relative_rms=dict(fp32=1e-5, fp16=0.005))


def fixture():
    pixels, labels = load_digits(return_X_y=True)
    train, test = train_test_split(np.arange(len(labels)), test_size=HELD_OUT,
                                   stratify=labels, random_state=SEED)
    x = pixels / 16.0
    inputs = [x[test]]
    references = {}
    for name, model in [
        ("logistic", LogisticRegression(solver="lbfgs", max_iter=500, random_state=SEED)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64,), activation="relu",
                              solver="lbfgs", max_iter=500, random_state=SEED)),
    ]:
        model.fit(x[train], labels[train])
        predictions = model.predict(x[test])
        if name == "logistic":
            inputs.extend([model.coef_.T, model.intercept_])
            scores = model.decision_function(x[test])
        else:
            # The MLP exposes probabilities. Reconstruct pre-softmax scores
            # with its FP64 parameters and verify labels against predict().
            scores = x[test]
            for i, (weights, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
                inputs.extend([weights, bias])
                if i:
                    scores = np.maximum(0, scores)
                scores = scores @ weights + bias
        if not np.array_equal(predictions, scores.argmax(axis=1)):
            raise ValueError(f"Unexpected class labels for {name}")
        references[name] = scores
    packet = b"DIGITS01" + b"".join(a.astype("<f4").tobytes(order="C") for a in inputs)
    return packet, references, labels[test], len(train)


def accuracy(scores, truth):
    return 100.0 * float(np.mean(scores.argmax(axis=1) == truth))


def compare(scores, baseline, truth, precision):
    # All score statistics use FP64. The denominator covers all 3,600
    # class scores, avoiding a relative-error singularity near zero.
    delta = scores - baseline
    loss = accuracy(baseline, truth) - accuracy(scores, truth)
    same = scores.argmax(axis=1) == baseline.argmax(axis=1)
    agreement = 100.0 * float(np.mean(same))
    relative = float(np.linalg.norm(delta) / np.linalg.norm(baseline))
    return dict(accuracy_loss_pp=loss, agreement_pct=agreement,
                disagreements=int(np.sum(~same)), relative_rms=relative,
                rmse=float(np.sqrt(np.mean(delta**2))),
                max_abs=float(np.abs(delta).max()),
                passed=(loss <= BUDGET["max_accuracy_loss_pp"]
                        and agreement >= BUDGET["min_agreement_pct"]
                        and relative <= BUDGET["max_relative_rms"][precision]))


def evaluate(executable):
    with threadpool_limits(limits=1):
        packet, refs, truth, training = fixture()
    raw = subprocess.check_output([executable], cwd=ROOT, input=packet)
    rows = [json.loads(line) for line in raw.splitlines()]
    if [(r["model"], r["precision"]) for r in rows] != [
            (key, precision) for key in refs for precision in ("fp32", "fp16")]:
        raise ValueError("Unexpected model or precision sequence")
    scores = {}
    for r in rows:
        # Recover the original f32 values from Zig's round-trip decimals.
        v = np.asarray(r["logits"], dtype=np.float32).astype(np.float64)
        if v.shape != (10 * HELD_OUT,) or not np.isfinite(v).all():
            raise ValueError("Invalid GPU scores")
        scores[r["model"], r["precision"]] = v.reshape(HELD_OUT, 10)
    results = {}
    for name, reference in refs.items():
        full, half = scores[name, "fp32"], scores[name, "fp16"]
        checks = dict(fp32_vs_sklearn=compare(full, reference, truth, "fp32"),
                      fp16_vs_sklearn=compare(half, reference, truth, "fp16"),
                      fp16_vs_fp32=compare(half, full, truth, "fp16"))
        results[name] = dict(accuracy_pct=dict(sklearn=accuracy(reference, truth),
                                              fp32=accuracy(full, truth),
                                              fp16=accuracy(half, truth)),
                             comparisons=checks, passed=all(c["passed"] for c in checks.values()))
    return dict(dataset="sklearn.datasets.load_digits", training=training,
                held_out=HELD_OUT, seed=SEED, stratified=True, divisor=16,
                layer_widths=dict(logistic=[64, 10], mlp=[64, 64, 10]),
                fixture_sha256=hashlib.sha256(packet).hexdigest(),
                labels_sha256=hashlib.sha256(truth.astype("u1").tobytes()).hexdigest(),
                python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, scipy=scipy.__version__, zig=rows[0]["zig"],
                gpu=rows[0]["gpu"], budget=BUDGET, models=results,
                passed=all(r["passed"] for r in results.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--zig", default="zig")
    args = parser.parse_args()
    subprocess.run([args.zig, *BUILD], cwd=ROOT, check=True)
    executable = ROOT / "zig-out/bin" / ("accuracy.exe" if os.name == "nt" else "accuracy")
    result = evaluate(executable)
    result["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 cwd=ROOT, text=True).strip()
    result["modified_sources"] = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "build.zig", "build.zig.zon",
         "benchmarks/accuracy.py"], cwd=ROOT))
    result["build"] = ["zig", *BUILD]
    args.file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, data in result["models"].items():
        print(name, data["accuracy_pct"], data["comparisons"]["fp16_vs_fp32"])
    if not result["passed"]:
        raise SystemExit("Classifier accuracy, agreement or score drift exceeded the budget")


if __name__ == "__main__":
    main()
