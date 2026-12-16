#!/bin/sh
# Base code stays SSE4.2 so pre-AVX2 CPUs can run the 128-bit paths.
# Only vmxcodec_avx2.cpp is built with AVX2; dispatch is runtime-checked.
set -e
CXX=${CXX:-clang++}
CFLAGS="-O3 -std=c++17 -fdeclspec -fPIC -fno-strict-aliasing -msse4.2 -falign-functions=64 -falign-loops=32"
$CXX $CFLAGS -c ../src/vmxcodec_x86.cpp -o vmxcodec_x86.o
$CXX $CFLAGS -mavx2 -mbmi -mbmi2 -mlzcnt -c ../src/vmxcodec_avx2.cpp -o vmxcodec_avx2.o
$CXX $CFLAGS -c ../src/vmxcodec.cpp -o vmxcodec.o
$CXX -shared -Wl,-rpath,'$ORIGIN' vmxcodec.o vmxcodec_x86.o vmxcodec_avx2.o -o libvmx.so
rm -f vmxcodec.o vmxcodec_x86.o vmxcodec_avx2.o
