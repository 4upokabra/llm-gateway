#!/usr/bin/env bash
# Gateway benchmarks against the docker compose stack (mock providers).
#   1. p95 without cache (every request goes to a provider) and with cache
#   2. provider down: mock-fast is stopped for 40 s in the middle of the load
#   3. provider slow: mock-fast hangs for 40 s, the gateway hits its timeout
# Usage: ./scripts/bench.sh   (after docker compose up -d --build)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
chmod 777 results

COMPOSE="docker compose"
RATE="${RATE:-100}"
FAILOVER_RATE="${FAILOVER_RATE:-50}"

k6run() {  # name mode rate duration [raw]
  local out=()
  [[ "${5:-}" == "raw" ]] && out=(--out "json=/results/$1.raw.json.gz")
  $COMPOSE run --rm -e NAME="$1" -e MODE="$2" -e RATE="$3" -e DURATION="$4" \
    k6 run --quiet "${out[@]}" /scripts/chat.js
}

wait_ready() {
  for _ in $(seq 1 120); do curl -sf localhost:8000/readyz >/dev/null && return 0; sleep 1; done
  return 1
}

mock_mode() { curl -sf -X POST "localhost:9001/admin/mode" -H 'Content-Type: application/json' -d "$1" >/dev/null; }

echo "== waiting for the gateway"; wait_ready

echo "== warm-up"; k6run warmup nocache 20 10s >/dev/null

echo "== 1. no cache vs cache at ${RATE} RPS"
k6run nocache nocache "$RATE" 30s
k6run cache cache "$RATE" 30s

echo "== 2. mock-fast stopped from 20 s to 60 s"
( sleep 20 && $COMPOSE stop mock-fast >/dev/null 2>&1 && sleep 40 && $COMPOSE start mock-fast >/dev/null 2>&1 ) &
k6run failover-down failover "$FAILOVER_RATE" 100s raw
wait
$COMPOSE restart gateway >/dev/null; wait_ready  # reset circuit breakers

echo "== 3. mock-fast hangs from 20 s to 60 s"
( sleep 20 && mock_mode '{"mode": "slow"}' && sleep 40 && mock_mode '{"mode": "ok", "latency_ms": 300}' ) &
k6run failover-slow failover "$FAILOVER_RATE" 100s raw
wait

echo "== done"
