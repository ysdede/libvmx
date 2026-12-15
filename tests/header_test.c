#include "../src/vmxcodec.h"

int main(void) {
    VMX_SIZE sz = {16, 16};
    VMX_INSTANCE* inst = 0;
    (void)inst;
    return (sz.width == 16 && sz.height == 16 && VMX_SLICE_HEIGHT == 16) ? 0 : 1;
}
