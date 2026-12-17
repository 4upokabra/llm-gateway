"""results/ from scripts/bench.sh -> report.md and PNG charts.

python scripts/report.py results
"""

import gzip
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"mock-fast": "#00798c", "mock-smart": "#edae49"}


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def per_second(raw: Path) -> tuple[list[int], dict[str, list[int]], list[float]]:
    """Requests per provider and p95 latency for each second of a run."""
    served: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    latency: dict[str, list[float]] = defaultdict(list)
    with gzip.open(raw, "rt") as f:
        for line in f:
            if '"Point"' not in line:
                continue
            if '"metric":"served"' in line:
                point = json.loads(line)["data"]
                served[point["time"][:19]][point["tags"]["provider"]] += 1
            elif '"metric":"http_req_duration"' in line:
                point = json.loads(line)["data"]
                latency[point["time"][:19]].append(point["value"])
    seconds = sorted(latency)[1:-1]
    start = datetime.fromisoformat(seconds[0])
    t = [int((datetime.fromisoformat(s) - start).total_seconds()) for s in seconds]
    providers = sorted({p for s in seconds for p in served[s]})
    counts = {p: [served[s].get(p, 0) for s in seconds] for p in providers}
    p95 = [percentile(latency[s], 0.95) for s in seconds]
    return t, counts, p95


def plot_failover(results: Path, name: str, title: str) -> None:
    t, counts, p95 = per_second(results / f"{name}.raw.json.gz")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    names = list(counts)
    top.stackplot(
        t,
        [counts[n] for n in names],
        labels=names,
        colors=[COLORS.get(n, "#d1495b") for n in names],
        alpha=0.85,
    )
    top.set_ylabel("ответов в секунду")
    top.legend(loc="upper right")
    top.set_title(title)
    for ax in (top, bottom):
        ax.axvspan(20, 60, color="#d1495b", alpha=0.08)
        ax.grid(alpha=0.3)
    bottom.plot(t, [v / 1000 for v in p95], color="#333")
    bottom.set_ylabel("p95, с")
    bottom.set_xlabel("секунды (красная зона: mock-fast сломан)")
    fig.tight_layout()
    fig.savefig(results / f"{name}.png", dpi=120)


def row(label: str, r: dict) -> str:
    return (
        f"| {label} | {r['rps']} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['p99_ms']:.1f} | "
        f"{r['failed_rate'] * 100:.2f}% |"
    )


def main(results: Path) -> None:
    def load(name: str) -> dict:
        return json.loads((results / f"{name}.json").read_text())

    plot_failover(results, "failover-down", "mock-fast остановлен (connection refused)")
    plot_failover(results, "failover-slow", "mock-fast завис (ответ дольше таймаута 3 с)")
    nocache, cache = load("nocache"), load("cache")
    lines = [
        "| Сценарий | RPS | p50, мс | p95, мс | p99, мс | Ошибки |",
        "|---|---|---|---|---|---|",
        row("Без кэша (каждый запрос к провайдеру)", nocache),
        row(f"С кэшем ({cache['cache_hits']} попаданий из {cache['requests']})", cache),
        row("Провайдер остановлен на 40 с", load("failover-down")),
        row("Провайдер завис на 40 с", load("failover-slow")),
    ]
    (results / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
