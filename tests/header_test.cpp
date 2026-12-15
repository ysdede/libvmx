#include "../src/vmxcodec.h"

static_assert(VMX_SLICE_HEIGHT == 16, "slice height contract");
static_assert(VMX_QUALITY_COUNT == 25, "quality count contract");
static_assert(VMX_MAX_PLANES == 4, "plane count contract");

int main() {
    VMX_SIZE sz{16, 16};
    VMX_INSTANCE* inst = nullptr;
    (void)inst;
    return (sz.width == 16 && sz.height == 16) ? 0 : 1;
}
