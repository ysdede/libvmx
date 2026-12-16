// Build: clang++ -std=c++17 -fdeclspec -I../src gen_golomb_lut2.cpp -o gen_golomb_lut2 && ./gen_golomb_lut2 > golomb_lut2.inc
// Builds a 2-symbol decode LUT from GolombLookupLut. Entry k (12-bit peek) decodes the
// first symbol exactly as GolombLookupLut[k]; a second symbol is added only when the
// single-symbol LUT entry at the following bit position is the same for every possible
// continuation of the unseen bits, so the parse is identical to two single steps.
#include <cstdio>
#include <cstdint>
#include "pch.h"
#include "vmxcodec_common.h"
int main(int argc, char** argv){
  int both=0;
  printf("struct GolombLookup2 { uint8_t length; uint8_t advance; uint8_t zeros1; uint8_t flagDelta; int16_t value1; int16_t value2; };\n");
  printf("//2-symbol AC decode LUT, generated from GolombLookupLut (see tools/gen_golomb_lut2.cpp). length: 0 = manual decode.\n");
  printf("alignas(64) static const GolombLookup2 GolombLookup2Lut[] = {\n");
  for(int k=0;k<4096;k++){
    GolombLookup a=GolombLookupLut[k];
    int cnt=0, len=0; int v2=0,z2=0;
    if(a.length){ cnt=1; len=a.length;
      int L=a.length; int base=(k<<L)&0xFFF; GolombLookup ref=GolombLookupLut[base]; bool ok = ref.length>0 && ref.length<=12-L;
      for(int c=0; ok && c<(1<<L); c++){ GolombLookup t=GolombLookupLut[base|c]; if(t.length!=ref.length||t.value!=ref.value||t.zeros!=ref.zeros) ok=false; }
      if(ok){ cnt=2; len=L+ref.length; v2=ref.value; z2=ref.zeros; both++; }
    }
    int adv = a.length ? (a.zeros + z2) : 0;
    int z1 = a.length ? a.zeros : 0;
    int fdelta = (cnt == 2) ? a.zeros : 0;
    int v1 = a.length ? a.value : 0;
    printf("{%d,%d,%d,%d,%d,%d},%s", len, adv, z1, fdelta, v1, v2, (k%8==7)?"\n":"");
  }
  printf("};\n");
  fprintf(stderr,"entries with 2 symbols: %d of 4096\n", both);
}
