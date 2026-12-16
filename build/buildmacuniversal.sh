mkdir arm64
g++ -O3 -std=c++17 -fdeclspec -fPIC -target arm64-apple-darwin -mmacosx-version-min=10.15 -dynamiclib ../src/vmxcodec_arm.cpp ../src/vmxcodec.cpp -o arm64/libvmx.dylib
install_name_tool -id @rpath/libvmx.dylib arm64/libvmx.dylib
mkdir x86
XCFLAGS="-O3 -std=c++17 -fdeclspec -fPIC -target x86_64-apple-darwin -mmacosx-version-min=10.15 -fno-strict-aliasing -msse4.2 -falign-functions=64 -falign-loops=32"
g++ $XCFLAGS -c ../src/vmxcodec_x86.cpp -o x86/vmxcodec_x86.o
g++ $XCFLAGS -mavx2 -mbmi -mbmi2 -mlzcnt -c ../src/vmxcodec_avx2.cpp -o x86/vmxcodec_avx2.o
g++ $XCFLAGS -c ../src/vmxcodec.cpp -o x86/vmxcodec.o
g++ -target x86_64-apple-darwin -mmacosx-version-min=10.15 -dynamiclib x86/vmxcodec.o x86/vmxcodec_x86.o x86/vmxcodec_avx2.o -o x86/libvmx.dylib
rm -f x86/vmxcodec.o x86/vmxcodec_x86.o x86/vmxcodec_avx2.o
install_name_tool -id @rpath/libvmx.dylib x86/libvmx.dylib
lipo -create -output libvmx.dylib x86/libvmx.dylib arm64/libvmx.dylib
install_name_tool -id @rpath/libvmx.dylib libvmx.dylib
