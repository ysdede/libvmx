@echo off
setlocal
set CFLAGS=-O3 -std=c++17 -fdeclspec -fno-strict-aliasing -msse4.2 -falign-functions=64 -falign-loops=32
clang++ %CFLAGS% -c ..\src\vmxcodec_x86.cpp -o vmxcodec_x86.o || exit /b 1
clang++ %CFLAGS% -mavx2 -mbmi -mbmi2 -mlzcnt -c ..\src\vmxcodec_avx2.cpp -o vmxcodec_avx2.o || exit /b 1
clang++ %CFLAGS% -c ..\src\vmxcodec.cpp -o vmxcodec.o || exit /b 1
clang++ -shared -Wl,/DEF:exports.def vmxcodec.o vmxcodec_x86.o vmxcodec_avx2.o -o libvmx.dll || exit /b 1
del vmxcodec.o vmxcodec_x86.o vmxcodec_avx2.o
