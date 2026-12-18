// Bit-exactness test for frames made of flat 8x8 blocks.
//
// The encode loops can reuse the transform of the previous flat block (one sample value
// in all 64 positions) when the next flat block has the same value. This test builds
// frames from 16x8-pixel tiles, so every plane is made of 8x8 blocks that are flat or
// differ from flat in one sample, with values that repeat, alternate and change, and
// compares the bitstream and the decoded frame with hashes frozen from the x86 SSE build.
//
// Run with --print to regenerate the table.
#include "../src/vmxcodec.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

uint64_t Fnv(const BYTE* p, size_t n, uint64_t h = 1469598103934665603ull)
{
	for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
	return h;
}

struct Lcg
{
	uint32_t s;
	explicit Lcg(uint32_t seed) : s(seed) {}
	uint32_t Next() { s = s * 1664525u + 1013904223u; return s >> 8; }
};

enum class Fmt { BGRA, UYVY, P216, PA16 };

struct Case { const char* name; Fmt fmt; int quality; uint64_t stream; uint64_t out; };

const int kW = 256, kH = 64;

// One value index per 16x8 tile, and for some tiles one sample that breaks the flatness.
struct Tile { int value; int oddX; int oddY; };

std::vector<Tile> MakeTiles(uint32_t seed)
{
	Lcg rng(seed);
	std::vector<Tile> tiles;
	int current = 0;
	for (int i = 0; i < (kW / 16) * (kH / 8); ++i)
	{
		const uint32_t r = rng.Next();
		if ((r & 3) == 0) current = static_cast<int>((r >> 2) % 6); // runs of one value
		Tile t{ current, -1, -1 };
		if (((r >> 6) & 7) == 0) { t.oddX = static_cast<int>((r >> 9) & 15); t.oddY = static_cast<int>((r >> 13) & 7); }
		tiles.push_back(t);
	}
	return tiles;
}

void Fill8(std::vector<BYTE>& buf, Fmt fmt, uint32_t seed)
{
	static const BYTE kBgra[6][4] = {
		{ 24, 20, 32, 0 }, { 235, 235, 235, 255 }, { 16, 16, 16, 255 },
		{ 120, 60, 10, 230 }, { 30, 200, 240, 200 }, { 24, 20, 32, 255 } };
	static const BYTE kUyvy[6][4] = {
		{ 128, 16, 128, 16 }, { 128, 235, 128, 235 }, { 90, 81, 240, 81 },
		{ 54, 145, 34, 145 }, { 240, 41, 110, 41 }, { 0, 255, 255, 0 } };
	const std::vector<Tile> tiles = MakeTiles(seed);
	const int bpp = fmt == Fmt::BGRA ? 4 : 2;
	buf.assign(static_cast<size_t>(kW) * kH * bpp, 0);
	for (int y = 0; y < kH; ++y)
		for (int x = 0; x < kW; x += 2)
		{
			const Tile& t = tiles[(y / 8) * (kW / 16) + x / 16];
			BYTE* p = &buf[(static_cast<size_t>(y) * kW + x) * bpp];
			const bool odd = (t.oddY == (y & 7)) && ((t.oddX & ~1) == (x & 15));
			if (fmt == Fmt::BGRA)
			{
				memcpy(p, kBgra[t.value], 4);
				memcpy(p + 4, kBgra[t.value], 4);
				if (odd) p[(t.oddX & 1) * 4 + (t.oddY & 3)] ^= 0x40;
			}
			else
			{
				const BYTE* v = kUyvy[t.value];
				p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[1];
				if (odd) p[t.oddX & 3] ^= 0x21;
			}
		}
}

void Fill16(std::vector<BYTE>& buf, Fmt fmt, uint32_t seed)
{
	static const unsigned short kVal[6][4] = { // Y, U, V, A
		{ 4096, 32768, 32768, 0 }, { 60160, 32768, 32768, 65535 }, { 20800, 23104, 61440, 65535 },
		{ 37184, 13888, 28288, 58880 }, { 10560, 61440, 28160, 51200 }, { 64, 65472, 64, 65472 } };
	const std::vector<Tile> tiles = MakeTiles(seed);
	const size_t n = static_cast<size_t>(kW) * kH;
	buf.assign(n * 2 * (fmt == Fmt::PA16 ? 3 : 2), 0);
	unsigned short* yp = reinterpret_cast<unsigned short*>(buf.data());
	unsigned short* uv = yp + n;
	unsigned short* ap = yp + 2 * n;
	for (int y = 0; y < kH; ++y)
		for (int x = 0; x < kW; ++x)
		{
			const Tile& t = tiles[(y / 8) * (kW / 16) + x / 16];
			const unsigned short* v = kVal[t.value];
			const size_t i = static_cast<size_t>(y) * kW + x;
			const bool odd = t.oddY == (y & 7) && t.oddX == (x & 15);
			yp[i] = v[0];
			uv[i] = (x & 1) ? v[2] : v[1];
			if (fmt == Fmt::PA16) ap[i] = v[3];
			if (odd)
			{
				// Change one plane per odd sample; a step of 64 survives the >> 6 of the 16-bit path.
				const int which = (t.oddX + t.oddY) % (fmt == Fmt::PA16 ? 3 : 2);
				unsigned short* q = which == 0 ? &yp[i] : which == 1 ? &uv[i] : &ap[i];
				*q = static_cast<unsigned short>(*q ^ 0x0400);
			}
		}
}

void Run(const Case& c, uint64_t& stream, uint64_t& out)
{
	VMX_INSTANCE* inst = VMX_Create({ kW, kH }, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709);
	if (!inst) { std::fprintf(stderr, "create failed\n"); std::exit(2); }
	VMX_SetThreads(inst, 1);
	// Compare the 128-bit paths (SSE on x86, NEON on ARM). The x86 AVX2 decode rounds some
	// flat 10-bit blocks one step differently, so it would not match the ARM output here.
	inst->avx2 = 0;
	VMX_SetQuality(inst, c.quality);
	std::vector<BYTE> input, wire(static_cast<size_t>(kW) * kH * 16 + 65536);
	const int outBpp = c.fmt == Fmt::BGRA ? 4 : 2;
	const int outPlanes = c.fmt == Fmt::PA16 ? 3 : c.fmt == Fmt::P216 ? 2 : 1;
	std::vector<BYTE> dec(static_cast<size_t>(kW) * outBpp * kH * outPlanes);
	stream = out = 1469598103934665603ull;
	for (uint32_t frame = 0; frame < 4; ++frame)
	{
		const uint32_t seed = 0x5EED0000u + frame * 7919u + static_cast<uint32_t>(c.quality);
		VMX_ERR e = VMX_ERR_OK;
		switch (c.fmt)
		{
		case Fmt::BGRA: Fill8(input, c.fmt, seed); e = VMX_EncodeBGRA(inst, input.data(), kW * 4, 0); break;
		case Fmt::UYVY: Fill8(input, c.fmt, seed); e = VMX_EncodeUYVY(inst, input.data(), kW * 2, 0); break;
		case Fmt::P216: Fill16(input, c.fmt, seed); e = VMX_EncodeP216(inst, input.data(), kW * 2, 0); break;
		case Fmt::PA16: Fill16(input, c.fmt, seed); e = VMX_EncodePA16(inst, input.data(), kW * 2, 0); break;
		}
		const int len = VMX_SaveTo(inst, wire.data(), static_cast<int>(wire.size()));
		if (e != VMX_ERR_OK || len <= 0) { std::fprintf(stderr, "encode failed %s\n", c.name); std::exit(2); }
		stream = Fnv(wire.data(), static_cast<size_t>(len), stream);
		if (VMX_LoadFrom(inst, wire.data(), len) != VMX_ERR_OK) { std::fprintf(stderr, "load failed %s\n", c.name); std::exit(2); }
		switch (c.fmt)
		{
		case Fmt::BGRA: e = VMX_DecodeBGRA(inst, dec.data(), kW * 4); break;
		case Fmt::UYVY: e = VMX_DecodeUYVY(inst, dec.data(), kW * 2); break;
		case Fmt::P216: e = VMX_DecodeP216(inst, dec.data(), kW * 2); break;
		case Fmt::PA16: e = VMX_DecodePA16(inst, dec.data(), kW * 2); break;
		}
		if (e != VMX_ERR_OK) { std::fprintf(stderr, "decode failed %s\n", c.name); std::exit(2); }
		out = Fnv(dec.data(), dec.size(), out);
	}
	VMX_Destroy(inst);
}

Case kCases[] = {
	{ "bgra_q40", Fmt::BGRA, 40, 0x1fe22502b06d29eeull, 0xe787d81facbd9c83ull },
	{ "bgra_q85", Fmt::BGRA, 85, 0x876af85a3e991aeeull, 0x8c67a3fb47ef81bbull },
	{ "bgra_q100", Fmt::BGRA, 100, 0x63157a1878293150ull, 0x7946d3149d72bfd2ull },
	{ "uyvy_q40", Fmt::UYVY, 40, 0x977016cf741f4ffaull, 0xd432a49593146583ull },
	{ "uyvy_q85", Fmt::UYVY, 85, 0x77ec3964509a2416ull, 0x2fc30c42b9def8a3ull },
	{ "uyvy_q100", Fmt::UYVY, 100, 0xf1cf37048c28e45aull, 0x16d1fefbc1c6a767ull },
	{ "p216_q40", Fmt::P216, 40, 0xad325b86d6fbb423ull, 0x257c9a8d1457ff03ull },
	{ "p216_q85", Fmt::P216, 85, 0x6245e9b5b864d152ull, 0xf2f53e20ec18df83ull },
	{ "p216_q100", Fmt::P216, 100, 0x879cb5445145edfdull, 0xd2b9767d6252c203ull },
	{ "pa16_q40", Fmt::PA16, 40, 0x7143f474fa9a90e2ull, 0x68baf1c06441a983ull },
	{ "pa16_q85", Fmt::PA16, 85, 0xa53a96fe927ef9ebull, 0x5223ba2967e92183ull },
	{ "pa16_q100", Fmt::PA16, 100, 0x120f2b0629ae13f1ull, 0x42eb0ea2cca5d283ull },
};

} // namespace

int main(int argc, char** argv)
{
	const bool print = argc > 1 && std::strcmp(argv[1], "--print") == 0;
	int failures = 0;
	for (const Case& c : kCases)
	{
		uint64_t stream, out;
		Run(c, stream, out);
		if (print)
		{
			std::printf("\t{ \"%s\", Fmt::%s, %d, 0x%016llxull, 0x%016llxull },\n", c.name,
				c.fmt == Fmt::BGRA ? "BGRA" : c.fmt == Fmt::UYVY ? "UYVY" : c.fmt == Fmt::P216 ? "P216" : "PA16",
				c.quality, static_cast<unsigned long long>(stream), static_cast<unsigned long long>(out));
			continue;
		}
		if (stream != c.stream || out != c.out)
		{
			std::fprintf(stderr, "FAIL %s: stream %016llx (want %016llx), output %016llx (want %016llx)\n", c.name,
				static_cast<unsigned long long>(stream), static_cast<unsigned long long>(c.stream),
				static_cast<unsigned long long>(out), static_cast<unsigned long long>(c.out));
			++failures;
		}
	}
	if (!print) std::printf("%s: %d of %zu cases differ\n", failures ? "FAIL" : "ok", failures, sizeof(kCases) / sizeof(kCases[0]));
	return failures ? 1 : 0;
}
