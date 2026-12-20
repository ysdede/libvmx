// The AC code of a run of 65536 or more zeros is at least 34 bits, two more than the reader is
// guaranteed to hold between reloads, and one more than the 128-bit writer has free after a flush. Frames 4096 or more wide have slices long enough for it; a
// flat alpha plane, as in any opaque image, is one such run. The luma cases end a slice with the
// run at varying bit positions, where a misread also corrupts the chroma that follows.
#include "../src/vmxcodec.h"
#include "../src/vmxcodec_common.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Textured color with opaque alpha, 8-bit (BGRA) or 16-bit (PA16). Returns the number of damaged frames.
static int TestOpaqueAlpha(int w, bool is16, bool path128)
{
	const int h = 32, frames = 16;
	const size_t n = static_cast<size_t>(w) * h;
	uint32_t rng = 1;
	int damaged = 0;
	for (int c = 0; c < frames; c++)
	{
		std::vector<BYTE> src(n * (is16 ? 6 : 4)), dst(src.size()), stream(n * 16);
		for (auto& b : src) { rng = rng * 1664525u + 1013904223u; b = static_cast<BYTE>((rng >> 24) & (c & 1 ? 63 : 255)); }
		const size_t first = is16 ? n * 4 + 1 : 3, step = is16 ? 2 : 4;
		if (is16) std::fill(src.begin() + static_cast<std::ptrdiff_t>(n * 4), src.end(), static_cast<BYTE>(255));
		else for (size_t i = first; i < src.size(); i += step) src[i] = 255;
		VMX_SIZE size = { w, h };
		VMX_INSTANCE* e = VMX_Create(size, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_INSTANCE* d = VMX_Create(size, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		if (!e || !d) return frames;
		if (path128) e->avx2 = d->avx2 = 0;
		VMX_SetQuality(e, 50 + c * 2);
		bool ok = (is16 ? VMX_EncodePA16(e, src.data(), w * 2, 0) : VMX_EncodeBGRA(e, src.data(), w * 4, 0)) == VMX_ERR_OK;
		const int len = ok ? VMX_SaveTo(e, stream.data(), static_cast<int>(stream.size())) : 0;
		ok = ok && len > 0 && VMX_LoadFrom(d, stream.data(), len) == VMX_ERR_OK
			&& (is16 ? VMX_DecodePA16(d, dst.data(), w * 2) : VMX_DecodeBGRA(d, dst.data(), w * 4)) == VMX_ERR_OK;
		for (size_t i = first; ok && i < dst.size(); i += step) ok = dst[i] >= 251;
		VMX_Destroy(e);
		VMX_Destroy(d);
		damaged += !ok;
	}
	if (damaged) printf("FAIL %d wide %s opaque alpha, 128-bit %d: %d of %d frames\n", w, is16 ? "PA16" : "BGRA", path128, damaged, frames);
	return damaged;
}

int main()
{
	const int w = VMX_MAX_WIDTH, h = 32, stride = w * 2;
	uint32_t rng = 1;
	auto next = [&] { rng = rng * 1664525u + 1013904223u; return static_cast<BYTE>(rng >> 24); };
	int cases = 0, failures = 0;
	for (int interlaced = 0; interlaced < 2; interlaced++)
		for (int path128 = 0; path128 < 2; path128++) // 0: default code path, 1: 128-bit path
			for (int c = 0; c < 64; c++)
			{
				// Textured luma in the first blocks of the slice's first block row, then flat to the end.
				// Chroma is a gentle ramp.
				const int textured = 8 + (c % 16) * 8;
				const auto isTextured = [&](int x, int y) { return x < textured && (interlaced ? y < 16 : (y & 15) < 8); };
				std::vector<BYTE> src(static_cast<size_t>(stride) * h), dst(src.size());
				for (int y = 0; y < h; y++)
					for (int x = 0; x < w; x++)
					{
						src[static_cast<size_t>(y) * stride + x * 2 + 1] = isTextured(x, y) ? next() : 100;
						src[static_cast<size_t>(y) * stride + x * 2] = static_cast<BYTE>(64 + x / 64);
					}
				VMX_SIZE size = { w, h };
				VMX_INSTANCE* e = VMX_Create(size, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
				VMX_INSTANCE* d = VMX_Create(size, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
				if (!e || !d) return 1;
				if (path128) e->avx2 = d->avx2 = 0;
				VMX_SetQuality(e, 60 + c % 30);
				std::vector<BYTE> stream(src.size() * 4);
				bool ok = VMX_EncodeUYVY(e, src.data(), stride, interlaced) == VMX_ERR_OK;
				const int len = ok ? VMX_SaveTo(e, stream.data(), static_cast<int>(stream.size())) : 0;
				ok = ok && len > 0 && VMX_LoadFrom(d, stream.data(), len) == VMX_ERR_OK && VMX_DecodeUYVY(d, dst.data(), stride) == VMX_ERR_OK;
				int worst = 0;
				for (int y = 0; ok && y < h; y++)
					for (int i = 0; i < stride; i++)
					{
						if ((i & 1) && isTextured(i / 2, y)) continue;
						const size_t k = static_cast<size_t>(y) * stride + i;
						worst = std::max(worst, std::abs(src[k] - dst[k]));
					}
				VMX_Destroy(e);
				VMX_Destroy(d);
				cases++;
				if (!ok || worst > 12)
				{
					if (failures++ < 5) printf("FAIL case %d interlaced %d 128-bit %d: ok %d, worst error %d\n", c, interlaced, path128, ok, worst);
				}
			}
	for (int w : { 4096, VMX_MAX_WIDTH })
		for (int is16 = 0; is16 < 2; is16++)
			for (int path128 = 0; path128 < 2; path128++)
			{
				cases += 16;
				failures += TestOpaqueAlpha(w, is16 != 0, path128 != 0);
			}
	printf("vmx_long_run: %d cases, %d failures\n", cases, failures);
	return failures != 0;
}
