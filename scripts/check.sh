#!/usr/bin/env bash
# One command that says whether a change is done: release tests plus an
# ASan+UBSan run. CI runs this same script, so passing here means passing there.
#
#   bash scripts/check.sh            release + ASan/UBSan
#   VMX_CHECK_TSAN=1 bash scripts/check.sh   also ThreadSanitizer (slower)
set -euo pipefail
cd "$(dirname "$0")/.."

jobs="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
gen=()
command -v ninja >/dev/null 2>&1 && gen=(-G Ninja)

run() {
    local dir="$1"; shift
    echo "== $dir"
    cmake -S tests -B "$dir" "${gen[@]}" "$@" >/dev/null
    cmake --build "$dir" -j "$jobs"
    ctest --test-dir "$dir" --output-on-failure -j "$jobs"
}

run build-check/release -DCMAKE_BUILD_TYPE=Release
run build-check/asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVMX_TEST_SANITIZE=ON

if [ "${VMX_CHECK_TSAN:-0}" = "1" ]; then
    # TSan needs ASLR off on some kernels (WSL2: "unexpected memory mapping").
    tsan_flags="-fsanitize=thread -g -O1"
    echo "== build-check/tsan"
    cmake -S tests -B build-check/tsan "${gen[@]}" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DCMAKE_C_FLAGS="$tsan_flags" -DCMAKE_CXX_FLAGS="$tsan_flags" \
        -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread >/dev/null
    cmake --build build-check/tsan -j "$jobs"
    if command -v setarch >/dev/null 2>&1; then
        setarch "$(uname -m)" -R ctest --test-dir build-check/tsan --output-on-failure
    else
        ctest --test-dir build-check/tsan --output-on-failure
    fi
fi

echo "check.sh: all passed"
