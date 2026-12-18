// NV12/NV21 sources whose rows match the internal plane take a direct path (on ARM64 the chroma
// column pass also uses the vertical repeat). A padded source goes through the generic conversion.
// Both must give the same bytes for the same picture.
#include "../src/vmxcodec.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int EncodeFrame(const std::vector<BYTE>& y, const std::vector<BYTE>& uv, int w, int h, int stride, bool nv21, int quality, int threads, std::vector<BYTE>& out)
{
	std::vector<BYTE> py(static_cast<size_t>(stride) * h, 0xA5), puv(static_cast<size_t>(stride) * (h / 2), 0x5A);
	for (int i = 0; i < h; i++) memcpy(&py[static_cast<size_t>(i) * stride], &y[static_cast<size_t>(i) * w], w);
	for (int i = 0; i < h / 2; i++) memcpy(&puv[static_cast<size_t>(i) * stride], &uv[static_cast<size_t>(i) * w], w);
	VMX_SIZE size = { w, h };
	VMX_INSTANCE* e = VMX_Create(size, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	if (!e) return -1;
	VMX_SetThreads(e, threads);
	VMX_SetQuality(e, quality);
	const VMX_ERR err = nv21 ? VMX_EncodeNV21(e, py.data(), stride, puv.data(), stride, 0) : VMX_EncodeNV12(e, py.data(), stride, puv.data(), stride, 0);
	out.assign(static_cast<size_t>(w) * h * 8 + (1 << 20), 0);
	const int len = err == VMX_ERR_OK ? VMX_SaveTo(e, out.data(), static_cast<int>(out.size())) : -1;
	VMX_Destroy(e);
	return len;
}

int main()
{
	const int sizes[][2] = { { 16, 16 }, { 64, 48 }, { 176, 144 }, { 640, 360 }, { 1920, 1080 } };
	uint32_t rng = 1;
	auto next = [&] { rng = rng * 1664525u + 1013904223u; return static_cast<BYTE>(rng >> 24); };
	int cases = 0, failures = 0;
	for (const auto& sz : sizes)
		for (int pattern = 0; pattern < 4; pattern++)
			for (int quality : { 30, 85, 99 })
				for (int nv21 = 0; nv21 < 2; nv21++)
				{
					const int w = sz[0], h = sz[1];
					std::vector<BYTE> y(static_cast<size_t>(w) * h), uv(static_cast<size_t>(w) * (h / 2));
					auto fill = [&](std::vector<BYTE>& p) {
						for (size_t i = 0; i < p.size(); i++)
						{
							const int col = static_cast<int>(i % w), row = static_cast<int>(i / w);
							p[i] = pattern == 0 ? next() : pattern == 1 ? ((next() & 1) ? 255 : 0) : pattern == 2 ? ((row & 1) ? 255 : 0) : static_cast<BYTE>(col / 4 + row / 2 + (next() & 3));
						}
					};
					fill(y);
					fill(uv);
					std::vector<BYTE> direct, padded;
					const int a = EncodeFrame(y, uv, w, h, w, nv21 != 0, quality, 1 + (cases & 3), direct);
					const int b = EncodeFrame(y, uv, w, h, w + 32, nv21 != 0, quality, 1, padded);
					cases++;
					if (a <= 0 || a != b || memcmp(direct.data(), padded.data(), a) != 0)
					{
						printf("FAIL %dx%d pattern %d quality %d nv21 %d: %d vs %d bytes\n", w, h, pattern, quality, nv21, a, b);
						failures++;
					}
				}
	printf("vmx_nv12_paths: %d cases, %d failures\n", cases, failures);
	return failures != 0;
}
