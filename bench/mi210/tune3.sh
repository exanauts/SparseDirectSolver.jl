#!/bin/bash
# Fused-solve constants sweep: for each configuration, set BWR / INVWG / CHWG / NSTRIP in src/fused.jl (one at a
# time from SDS's values 8 / 128 / 1024 / 4), then run bench/mi210/tune3.jl in a fresh process (SDS and its
# dependents re-precompile). The constants are restored at the end.
set -u
cd "$(dirname "$0")/../.."
F=src/fused.jl
cp $F /tmp/fused.jl.orig.$$
setc() { sed -i -E "s/^const $1 = [0-9]+/const $1 = $2/" $F; grep -q "^const $1 = $2\b" $F || { echo "FAILED to set $1=$2"; exit 1; }; }
run() { echo "=== $1"; julia --project=bench/mi210 bench/mi210/tune3.jl "$1"; }
base() { cp /tmp/fused.jl.orig.$$ $F; }
rc=0
base; run baseline || rc=1
for v in 4 16; do base; setc BWR $v; run "BWR=$v" || rc=1; done
for v in 64 256; do base; setc INVWG $v; run "INVWG=$v" || rc=1; done
for v in 256 512; do base; setc CHWG $v; run "CHWG=$v" || rc=1; done
for v in 2 8; do base; setc NSTRIP $v; run "NSTRIP=$v" || rc=1; done
base; rm -f /tmp/fused.jl.orig.$$
exit $rc
