"""Extract and check the two-layer demo's CUDA timeline from an Nsight SQLite export."""
import argparse
import csv
import sqlite3
from pathlib import Path


def extract(db):
    # A profiler session also contains host information, local paths and stdout.
    # Export only GPU activity and relative times for the measured sequence.
    copies = list(db.execute("""
        SELECT start, end, streamId, copyKind, bytes
        FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start
    """))
    kernels = list(db.execute("""
        SELECT k.start, k.end, k.streamId, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
        ORDER BY k.start
    """))
    if [(kind, size) for _, _, _, kind, size in copies] != [(1, 52), (1, 16), (2, 8)]:
        raise ValueError("Expected weights, input and output transfers only")
    if len(kernels) != 8:
        raise ValueError("Expected two fused kernels per pass on the reference configuration")
    if any(stream != copies[1][2] or start < copies[1][1] or end > copies[2][0]
           for start, end, stream, _ in kernels):
        raise ValueError("Expected eight kernels on the request stream between input and output")
    if copies[2][2] != copies[1][2]:
        raise ValueError("Output used another stream")
    runtime = dict(db.execute("""
        SELECT s.value, count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id = r.nameId GROUP BY s.value
    """))
    for name, expected in [("cudaMemcpyAsync", 3), ("cudaLaunchKernel", 8),
                           ("cudaEventSynchronize", 4)]:
        if sum(n for symbol, n in runtime.items() if symbol.split("_")[0] == name) != expected:
            raise ValueError(f"Unexpected API call count for {name}")
    origin = copies[0][0]
    rows = [(s-origin, e-origin, stream, label, "HtoD" if kind == 1 else "DtoH", size)
            for (s, e, stream, kind, size), label in zip(copies, ["weights", "input", "output"])]
    for i, (s, e, stream, kernel) in enumerate(kernels):
        phase = "warmup" if i < 2 else f"resident-{i // 2}"
        rows.append((s-origin, e-origin, stream, phase, kernel, ""))
    return sorted(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = extract(db)
    with args.csv.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["start_ns", "end_ns", "stream", "phase", "operation", "bytes"])
        out.writerows(rows)
    print("Verified three transfers, eight kernels, four completion waits")


if __name__ == "__main__":
    main()
