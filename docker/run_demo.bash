#!/usr/bin/env bash
# Headless Silico.jl demo: upstream test suite, then a reduced reproduction of the
# single-level vs bilevel benchmark (paper Fig. 9 / Fig. 11).
# Set SILICO_SKIP_TESTS=1 to run only the benchmark.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

status=0
if [ "${SILICO_SKIP_TESTS:-0}" != "1" ]; then
    echo "[demo] running upstream test suite (test/runtests.jl)"
    if julia --project=. test/runtests.jl; then
        echo "[demo] tests: PASS"
    else
        echo "[demo] tests: FAIL"
        status=1
    fi
fi

echo "[demo] running single-level vs bilevel benchmark (docker/fig9_benchmark.jl)"
if ! julia --project=. docker/fig9_benchmark.jl; then
    status=1
fi

if [ "$status" -eq 0 ]; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
fi
exit "$status"
