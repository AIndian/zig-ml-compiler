"""Exercise one simulated context loss and two full process replacements.

zig build recovery-bin -Dcuda=true -Doptimize=fast
python scripts/recovery.py recovery.json
python scripts/recovery.py recovery.json --summarize
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "zig-out/bin" / ("recovery.exe" if os.name == "nt" else "recovery")
# Only an explicitly injected, isolated error authorizes the CPU fallback.
# A real failure or crash is a failed qualification and stops the exercise.
STAGES = [
    ("--inject-context-loss", "cuda", "inject_context_loss", 75),
    ("--disable-cuda", "cpu", "cuda_disabled", 0),
    ("--cuda", "cuda", "explicit_cuda", 0),
]


def validate(row, stage):
    flag, backend, selection, code = stage
    event = row["event"]
    if (row["exit_code"] != code or event["backend"] != backend
            or event["selection"] != selection or event["verified"] is not True):
        raise ValueError(f"{flag} failed, exit {row['exit_code']}, error {event.get('failure')}")
    # A tiny CPU call can take less than one tick of the host clock.
    if (row["process_ns"] <= 0 or event["request_ns"] < 0
            or event["setup_ns"] < 0 or event["device_bytes"] < 0
            or (event["device_bytes"] > 0) != (backend == "cuda")):
        raise ValueError(f"Invalid timing or allocation record for {flag}")
    if code == 75:
        diagnostic = event["diagnostic"]
        if (event["failure"] != "CudaRuntimeFailure" or event["failed_request_isolated"] is not True
                or event["fault_ns"] is None or event["fault_ns"] < 0
                or diagnostic["source"] != "runtime" or diagnostic["status"] != 709
                or diagnostic["operation"] != "cudaEventSynchronize"):
            raise ValueError("Expected an isolated, injected context loss at completion")
    elif (event["failure"] is not None or event["failed_request_isolated"]
          or event["diagnostic"] is not None or event["fault_ns"] is not None):
        raise ValueError(f"Unexpected fault in replacement worker {flag}")


def collect(worker):
    worker = worker.resolve(strict=True)
    digest = hashlib.sha256(worker.read_bytes()).hexdigest()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    workers = []
    for stage in STAGES:
        env = os.environ.copy()
        if stage[1] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            env.pop("CUDA_PATH", None)
        start = perf_counter_ns()
        process = subprocess.run([worker, stage[0]], env=env, capture_output=True, timeout=60)
        elapsed = perf_counter_ns() - start
        try:
            event = json.loads(process.stdout)
        except ValueError as err:
            raise RuntimeError(f"{stage[0]} produced no valid event, exit {process.returncode}") from err
        row = dict(exit_code=process.returncode, process_ns=elapsed, event=event)
        validate(row, stage)
        workers.append(row)
    if hashlib.sha256(worker.read_bytes()).hexdigest() != digest:
        raise ValueError("Worker binary changed during recovery")
    return dict(checkout_revision=revision, worker_sha256=digest, simulated=True, workers=workers,
                process_restarts=len(workers) - 1,
                fallbacks=sum(row["event"]["backend"] == "cpu" for row in workers),
                injected_failures=sum(row["exit_code"] == 75 for row in workers))


def summarize(report):
    if (report["simulated"] is not True or report["process_restarts"] != 2
            or report["fallbacks"] != 1 or report["injected_failures"] != 1):
        raise ValueError("Incorrect recovery counters")
    for row, stage in zip(report["workers"], STAGES, strict=True):
        validate(row, stage)
        event = row["event"]
        print(event["selection"], "first verified request ns", event["request_ns"],
              "process ns", row["process_ns"], "exit", row["exit_code"])
    print("Verified simulated CUDA context loss, isolated request, CPU fallback and CUDA restart")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        return summarize(json.loads(args.file.read_text(encoding="utf-8")))
    report = collect(args.worker)
    summarize(report)
    args.file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
