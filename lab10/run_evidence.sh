#!/usr/bin/env bash
# Run from lab10 with the dev dependencies installed.
set -euo pipefail
destination=${1:-logs}
mkdir -p "$destination"
server=
trap 'if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; fi' EXIT

start_server() {
    LAB10_LOG="$destination/$2.jsonl" python -m uvicorn app:app --host 127.0.0.1 --port "$1" --no-access-log > "$destination/$2-server.log" 2>&1 &
    server=$!
    for _ in {1..40}; do
        if curl -fsS "http://127.0.0.1:$1/health" >/dev/null 2>&1; then return; fi
        if ! kill -0 "$server" 2>/dev/null; then cat "$destination/$2-server.log"; return 1; fi
        sleep 0.25
    done
    cat "$destination/$2-server.log"
    return 1
}

start_server 8000 requests
for count in 1 10 50 100; do
    python -m locust -f locustfile.py --headless --host http://127.0.0.1:8000 \
        -u "$count" -r "$count" -t 16s --reset-stats --csv "$destination/locust-$count" \
        > "$destination/locust-$count.log" 2>&1
    printf 'Completed %s users\n' "$count"
done
kill "$server"
wait "$server" || true
server=

start_server 8010 drift
python drift_demo.py "$destination/drift.jsonl" > "$destination/drift_excerpt.jsonl"
