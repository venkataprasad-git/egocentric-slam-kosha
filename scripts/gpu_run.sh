#!/usr/bin/env bash
# Serialize GPU jobs: take a lock, and also wait while any other DROID container is running
# (e.g. the LaMAria queue's own DROID runs, which do not take the lock).
exec 9>"$(cd "$(dirname "$0")/.." && pwd)/.gpu.lock"
flock 9
while pgrep -f "^python /code/run_droid.py" >/dev/null; do sleep 10; done
"$@"
