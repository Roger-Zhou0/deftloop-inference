"""Validate paired request traces and recompute wall-clock throughput. Python 3.9+."""
from collections import defaultdict
from pathlib import Path
import csv


def load():
    runs = defaultdict(lambda: defaultdict(list))
    with Path(__file__).with_name("data").joinpath("requests.csv").open() as fp:
        for r in csv.DictReader(fp):
            runs[float(r["rate"])][r["engine"], int(r["batch_limit"])].append(r)
    return runs


def summarize(rows):
    workload = {}
    for r in rows:
        i = int(r["request"])
        start, first, end = [float(r[k]) for k in ("arrival_s", "first_s", "finish_s")]
        if i in workload or not 0 <= start <= first <= end:
            raise ValueError(f"Invalid request {i}")
        workload[i] = int(r["prompt_tokens"]), start, int(r["output_tokens"])
    if set(workload) != set(range(32)) or any(
            not 16384 <= n <= 32768 or count != 256 for n, _, count in workload.values()):
        raise ValueError("Unexpected workload")
    ((seconds, reported),) = {(float(r["elapsed_s"]), float(r["reported_tok_s"])) for r in rows}
    rate = sum(count for _, _, count in workload.values()) / seconds
    # The logs store elapsed seconds to two decimals and completion times to three.
    if abs(seconds - max(float(r["finish_s"]) for r in rows)) > 0.006 or abs(rate - reported) > 0.02:
        raise ValueError("Timing disagreement")
    return workload, rate


def main():
    for rate, runs in sorted(load().items()):
        metrics = {k: summarize(rows) for k, rows in runs.items()}
        reference = metrics["vLLM", 3][0]
        if any(schedule != reference for schedule, _ in metrics.values()):
            raise ValueError("Mismatched request schedules")
        print(f"Arrival rate {rate} requests/s | 32 matched requests")
        for (name, batch), (_, tps) in metrics.items():
            print(f"  {name:<10} batch limit {batch}    {tps:6.2f} output tokens/s")
        for experiment, baseline in [(("DeftLoop", 6), ("vLLM", 3)),
                                     (("DeftLoop", 2), ("Exact", 2))]:
            gain = metrics[experiment][1] / metrics[baseline][1] - 1
            print(f"  DeftLoop ({experiment[1]}) vs {baseline[0]} ({baseline[1]})   {gain:+.1%}")


if __name__ == "__main__":
    main()
