#!/bin/sh
set -e
GFLAGS="-O3 -std=c++17 -D_WINDOWS -fPIC -fno-strict-aliasing -msse4.2 -falign-functions=64 -falign-loops=32"
g++ $GFLAGS -c ../src/dllmain.cpp -o dllmain.o
g++ $GFLAGS -c ../src/vmxcodec_x86.cpp -o vmxcodec_x86.o
g++ $GFLAGS -mavx2 -mbmi -mbmi2 -mlzcnt -c ../src/vmxcodec_avx2.cpp -o vmxcodec_avx2.o
g++ $GFLAGS -c ../src/vmxcodec.cpp -o vmxcodec.o
g++ -lmingw32 -fPIC -dynamiclib -static -shared dllmain.o vmxcodec.o vmxcodec_x86.o vmxcodec_avx2.o -o libvmx.dll
rm -f dllmain.o vmxcodec.o vmxcodec_x86.o vmxcodec_avx2.o
