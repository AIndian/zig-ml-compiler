"""Extract and check the two-layer demo's CUDA timeline from an Nsight SQLite export."""
import argparse
import csv
import sqlite3
from pathlib import Path


def extract(db, replay=False):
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
    if len(kernels) != (10 if replay else 8):
        raise ValueError("Expected two fused kernels per pass on the reference configuration")
    if replay:
        nodes = list(db.execute("""
            SELECT graphId, graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start
        """))
        if (nodes[:2] != [(None, None)] * 2 or nodes[2:] != nodes[2:4] * 4
                or not nodes[2][0] or nodes[2][0] != nodes[3][0]
                or None in (nodes[2][1], nodes[3][1]) or nodes[2][1] == nodes[3][1]):
            raise ValueError("Expected a warmup and four replays of the same two graph nodes")
    # Nsight can give the graph nodes their own stream ID. Check the graph
    # and node sequence above, and require ordered activity inside the copies.
    prior_end = copies[1][1]
    for i, (start, end, stream, _) in enumerate(kernels):
        if (start < prior_end or end > copies[2][0]
                or ((not replay or i < 2) and stream != copies[1][2])):
            raise ValueError("Expected sequential kernels between input and output")
        prior_end = end
    if copies[2][2] != copies[1][2]:
        raise ValueError("Output used another stream")
    runtime = dict(db.execute("""
        SELECT s.value, count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id = r.nameId GROUP BY s.value
    """))
    launch = ("cudaGraphLaunch", 4) if replay else ("cudaLaunchKernel", 8)
    for name, expected in [("cudaMemcpyAsync", 3), launch, ("cudaEventSynchronize", 4)]:
        if sum(n for symbol, n in runtime.items() if symbol.split("_")[0] == name) != expected:
            raise ValueError(f"Unexpected API call count for {name}")
    origin = copies[0][0]
    rows = [(s-origin, e-origin, stream, label, "HtoD" if kind == 1 else "DtoH", size)
            for (s, e, stream, kind, size), label in zip(copies, ["weights", "input", "output"])]
    for i, (s, e, stream, kernel) in enumerate(kernels):
        mode = "replay" if replay else "resident"
        phase = "warmup" if i < 2 else f"{mode}-{i // 2}"
        rows.append((s-origin, e-origin, stream, phase, kernel, ""))
    return sorted(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--replay", action="store_true", help="Check --profile-replay with graph node tracing")
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = extract(db, args.replay)
    with args.csv.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["start_ns", "end_ns", "stream", "phase", "operation", "bytes"])
        out.writerows(rows)
    print(f"Verified three transfers, {len(rows)-3} kernels, four completion waits")


if __name__ == "__main__":
    main()
