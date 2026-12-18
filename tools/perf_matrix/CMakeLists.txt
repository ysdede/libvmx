# CPU benchmark for one libvmx version: cmake -S tools/perf_matrix -B <build> -DVMX_SRC=<that version's src dir>
# Every version is compiled with the same flags as tests/CMakeLists.txt, stock included,
# so differences come from the code and not the build.
cmake_minimum_required(VERSION 3.16)
project(VmxPerfMatrix LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(VMX_SRC "" CACHE PATH "src directory of the libvmx version under test")
if(NOT EXISTS "${VMX_SRC}/vmxcodec.cpp")
    message(FATAL_ERROR "VMX_SRC must point at a libvmx src directory, got '${VMX_SRC}'")
endif()
find_package(Threads REQUIRED)

set(VMX_SOURCES ${VMX_SRC}/vmxcodec.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    list(APPEND VMX_SOURCES ${VMX_SRC}/vmxcodec_arm.cpp)
    set(VMX_IS_X86 FALSE)
else()
    list(APPEND VMX_SOURCES ${VMX_SRC}/vmxcodec_x86.cpp ${VMX_SRC}/vmxcodec_avx2.cpp)
    set(VMX_IS_X86 TRUE)
endif()

add_library(vmx_under_test STATIC ${VMX_SOURCES})
target_include_directories(vmx_under_test PUBLIC ${VMX_SRC})
target_link_libraries(vmx_under_test PUBLIC Threads::Threads)
if(VMX_IS_X86)
    if(MSVC)
        set_source_files_properties(${VMX_SRC}/vmxcodec_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        target_compile_options(vmx_under_test PRIVATE -msse4.2 -fno-strict-aliasing -falign-functions=64 -falign-loops=32)
        set_source_files_properties(${VMX_SRC}/vmxcodec_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mbmi;-mbmi2;-mlzcnt")
    endif()
endif()

add_executable(vmx_perf_cpu_bench cpu_bench.cpp)
target_link_libraries(vmx_perf_cpu_bench PRIVATE vmx_under_test)

add_executable(vmx_nv12_bench nv12_bench.cpp)
target_link_libraries(vmx_nv12_bench PRIVATE vmx_under_test)
