/*
 * MIT License
 *
 * CPU encode/decode benchmark that builds against any libvmx version, stock included.
 *
 * It uses only the public API in vmxcodec.h, and the content and measurement of
 * tests/vulkan_e2e_bench.cpp ("Src in RAM: CPU" and "Dst in RAM: CPU"): the same four
 * generators, OMT_SQ, quality 85 set before every encode, encode + VMX_SaveTo timed
 * together, VMX_LoadFrom + decode timed together, median wall time, mean process CPU time.
 * It prints an FNV-1a hash of each bitstream and decoded frame, so versions can be checked
 * for identical output.
 *
 * A second table covers the 10-bit formats P216 and PA16 (the hybrid Vulkan path has no 16-bit input, so
 * these are CPU-only). Its frames are the same four contents, converted to BT.709 4:2:2 at 10-bit
 * precision and stored in the top 10 bits of 16-bit words, which is the part of a sample the codec keeps.
 * Stride is width * 2 bytes; a P216 frame is Y + interleaved UV (4 bytes per pixel), PA16 adds an alpha
 * plane (6 bytes per pixel).
 *
 * Usage: vmx_perf_cpu_bench [--res 1080|4k|all] [--threads N] [--iters N] [--content list] [--bits 8|10|all]
 */
#include "vmxcodec.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#else
#include <time.h>
#endif

namespace {

double NowMs()
{
	using clk = std::chrono::steady_clock;
	return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

#if defined(_WIN32)
double TscPerMs()
{
	static double rate = [] {
		const unsigned long long c0 = __rdtsc();
		const double t0 = NowMs();
		while (NowMs() - t0 < 50.0) {}
		const unsigned long long c1 = __rdtsc();
		return static_cast<double>(c1 - c0) / (NowMs() - t0);
	}();
	return rate;
}
double CpuMs()
{
	ULONG64 cycles = 0;
	if (!QueryProcessCycleTime(GetCurrentProcess(), &cycles)) return 0.0;
	return static_cast<double>(cycles) / TscPerMs();
}
#else
double CpuMs()
{
	timespec ts{};
	clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
	return ts.tv_sec * 1000.0 + ts.tv_nsec / 1.0e6;
}
#endif

uint64_t Fnv1a(const void* p, size_t n)
{
	const unsigned char* b = static_cast<const unsigned char*>(p);
	uint64_t h = 1469598103934665603ull;
	for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
	return h;
}

// Content generators: copied unchanged from tests/vulkan_e2e_bench.cpp.
inline BYTE Clamp8(int v) { return static_cast<BYTE>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

struct Lcg {
	uint32_t s;
	explicit Lcg(uint32_t seed) : s(seed) {}
	uint32_t Next() { s = s * 1664525u + 1013904223u; return s; }
};

void FillGraphics(std::vector<BYTE>& p, int w, int h, bool alpha)
{
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			BYTE* px = &p[(static_cast<size_t>(y) * w + x) * 4u];
			int b = 24, g = 20, r = 32, a = alpha ? 0 : 255;
			const bool lowerThird = y > h * 7 / 10 && y < h * 17 / 20 && x > w / 12 && x < w * 3 / 4;
			const bool bars = y < h / 10;
			const bool bug = x > w * 17 / 20 && x < w * 19 / 20 && y > h / 20 && y < h / 7;
			if (bars)
			{
				int bar = (x * 7) / w;
				b = (bar & 1) ? 235 : 16; g = (bar & 2) ? 235 : 16; r = (bar & 4) ? 235 : 16; a = 255;
			}
			else if (lowerThird)
			{
				b = 120; g = 60; r = 10; a = 230;
				int cx = x % 24, cy = (y - h * 7 / 10) % 40;
				if (cy > 8 && cy < 30 && (cx == 3 || cx == 4 || cy == 9 || cy == 19 || (cx + cy) % 17 == 0))
				{ b = 250; g = 250; r = 250; a = 255; }
			}
			else if (bug)
			{
				b = 30; g = 200; r = 240; a = 200;
			}
			px[0] = static_cast<BYTE>(b); px[1] = static_cast<BYTE>(g); px[2] = static_cast<BYTE>(r);
			px[3] = static_cast<BYTE>(alpha ? a : 255);
		}
}

void FillCamera(std::vector<BYTE>& p, int w, int h, bool alpha)
{
	Lcg rng(0xC0FFEEu);
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			BYTE* px = &p[(static_cast<size_t>(y) * w + x) * 4u];
			int n = static_cast<int>((rng.Next() >> 24) & 7) - 4;
			int fx = (x * 255) / w, fy = (y * 255) / h;
			int blob = ((x / 97) * 31 + (y / 71) * 17) & 63;
			px[0] = Clamp8(40 + fx / 2 + blob + n);
			px[1] = Clamp8(60 + fy / 2 + blob / 2 + n);
			px[2] = Clamp8(90 + (fx + fy) / 4 + n);
			px[3] = 255;
			(void)alpha;
		}
}

void FillMixed(std::vector<BYTE>& bgra, int w, int h, bool withAlphaVariation)
{
	uint32_t s = 0x12345678u;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
			if (y < h / 6)
			{
				int bar = (x * 8) / w;
				bgra[idx + 0] = static_cast<BYTE>((bar & 1) ? 220 : 20);
				bgra[idx + 1] = static_cast<BYTE>((bar & 2) ? 200 : 30);
				bgra[idx + 2] = static_cast<BYTE>((bar & 4) ? 235 : 16);
				bgra[idx + 3] = 255;
			}
			else if (y < h / 2)
			{
				bgra[idx + 0] = static_cast<BYTE>((x * 255) / w);
				bgra[idx + 1] = static_cast<BYTE>((y * 255) / h);
				bgra[idx + 2] = static_cast<BYTE>(((x + y) * 255) / (w + h));
				bgra[idx + 3] = withAlphaVariation ? static_cast<BYTE>((x ^ y) & 0xFF) : 255;
			}
			else
			{
				s = s * 1664525u + 1013904223u;
				int base = ((x >> 4) * 37 + (y >> 4) * 53) & 0xFF;
				int n = static_cast<int>((s >> 24) & 0x3F) - 32;
				bgra[idx + 0] = Clamp8(base + n);
				bgra[idx + 1] = Clamp8(((base * 3) & 0xFF) - n);
				bgra[idx + 2] = Clamp8((255 - base) + (n >> 1));
				bgra[idx + 3] = withAlphaVariation ? static_cast<BYTE>(200 + ((s >> 16) & 55)) : 255;
			}
		}
}

void FillNoise(std::vector<BYTE>& p, int w, int h, bool alpha)
{
	Lcg rng(0xBADC0DEu);
	for (size_t i = 0; i < static_cast<size_t>(w) * h; i++)
	{
		uint32_t v = rng.Next();
		p[i * 4 + 0] = static_cast<BYTE>(v >> 24);
		p[i * 4 + 1] = static_cast<BYTE>(v >> 16);
		p[i * 4 + 2] = static_cast<BYTE>(v >> 8);
		p[i * 4 + 3] = alpha ? static_cast<BYTE>(rng.Next() >> 24) : 255;
	}
}

struct Content {
	const char* name;
	void (*fill)(std::vector<BYTE>&, int, int, bool);
};
const Content kContents[] = {
	{ "graphics", FillGraphics },
	{ "camera",   FillCamera },
	{ "mixed",    FillMixed },
	{ "noise",    FillNoise },
};

// 10-bit frames. The 8-bit generators above give 256 levels, so the conversion works at 10-bit precision
// (values are scaled to 0..1023, not shifted) and every content except graphics gets 2 bits of
// deterministic dither on Y, the way sensor noise fills the low bits of a real 10-bit capture.
// Graphics stays flat, as it does in a real 10-bit graphics feed.
inline int To10(int v8) { return (v8 * 1023 + 127) / 255; }
inline int Clamp10(int v) { return v < 0 ? 0 : (v > 1023 ? 1023 : v); }

void ConvertToP216(const std::vector<BYTE>& bgra, int w, int h, bool dither, bool withAlpha, std::vector<uint16_t>& out)
{
	const size_t pixels = static_cast<size_t>(w) * h;
	out.assign(pixels * (withAlpha ? 3u : 2u), 0);
	uint16_t* yp = out.data();
	uint16_t* uvp = yp + pixels;
	uint16_t* ap = uvp + pixels;
	Lcg rng(0x10B17u);
	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x += 2)
		{
			int cb[2], cr[2];
			for (int k = 0; k < 2; k++)
			{
				const size_t i = static_cast<size_t>(y) * w + x + k;
				const BYTE* px = &bgra[i * 4];
				const int b = To10(px[0]), g = To10(px[1]), r = To10(px[2]);
				int yy = (r * 218 + g * 732 + b * 74 + 512) / 1024;
				if (dither) yy += static_cast<int>(rng.Next() >> 30);
				yy = Clamp10(yy);
				cb[k] = Clamp10(512 + ((b - yy) * 552 + 512) / 1024);
				cr[k] = Clamp10(512 + ((r - yy) * 650 + 512) / 1024);
				yp[i] = static_cast<uint16_t>(yy << 6);
				if (withAlpha) ap[i] = static_cast<uint16_t>(To10(px[3]) << 6);
			}
			const size_t c = static_cast<size_t>(y) * w + x;
			uvp[c] = static_cast<uint16_t>(((cb[0] + cb[1] + 1) >> 1) << 6);
			uvp[c + 1] = static_cast<uint16_t>(((cr[0] + cr[1] + 1) >> 1) << 6);
		}
	}
}

double Median(std::vector<double> v)
{
	if (v.empty()) return 0.0;
	std::sort(v.begin(), v.end());
	return v[v.size() / 2];
}

struct Series {
	std::vector<double> wall;
	double cpuSum = 0.0;
	template <class F> void Measure(F&& f)
	{
		const double c0 = CpuMs(), t0 = NowMs();
		f();
		wall.push_back(NowMs() - t0);
		cpuSum += CpuMs() - c0;
	}
	double W() const { return Median(wall); }
	double C() const { return wall.empty() ? 0.0 : cpuSum / static_cast<double>(wall.size()); }
};

bool RunCase(const char* res, int w, int h, bool hasAlpha, const Content& ct, int threads, int iters)
{
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	std::vector<BYTE> src(imgBytes), out(imgBytes);
	ct.fill(src, w, h, hasAlpha);

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* enc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* dec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	if (!enc || !dec) { printf("VMX_Create failed\n"); return false; }
	VMX_SetThreads(enc, threads);
	VMX_SetThreads(dec, threads);

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> stream(maxStream);
	int len = 0;
	bool ok = true;
	auto encode = [&] {
		VMX_SetQuality(enc, 85);
		const VMX_ERR e = hasAlpha ? VMX_EncodeBGRA(enc, src.data(), w * 4, 0) : VMX_EncodeBGRX(enc, src.data(), w * 4, 0);
		len = VMX_SaveTo(enc, stream.data(), maxStream);
		ok = ok && e == VMX_ERR_OK && len > 0;
	};
	auto decode = [&] {
		VMX_ERR e = VMX_LoadFrom(dec, stream.data(), len);
		const VMX_ERR d = hasAlpha ? VMX_DecodeBGRA(dec, out.data(), w * 4) : VMX_DecodeBGRX(dec, out.data(), w * 4);
		ok = ok && e == VMX_ERR_OK && d == VMX_ERR_OK;
	};

	for (int i = 0; i < 3; i++) { encode(); decode(); }
	const uint64_t streamHash = Fnv1a(stream.data(), static_cast<size_t>(len));
	const uint64_t outHash = Fnv1a(out.data(), out.size());
	const int firstLen = len;

	Series e, d;
	bool stable = true;
	for (int i = 0; i < iters; i++)
	{
		e.Measure(encode);
		d.Measure(decode);
		if (i == 0) stable = len == firstLen && Fnv1a(stream.data(), static_cast<size_t>(len)) == streamHash;
	}
	VMX_Destroy(enc);
	VMX_Destroy(dec);
	if (!ok) { printf("encode or decode failed: %s %s %s\n", res, ct.name, hasAlpha ? "BGRA" : "BGRX"); return false; }

	printf("| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %016llx | %016llx | %s |\n", res, ct.name,
	       hasAlpha ? "BGRA" : "BGRX", firstLen / (1024.0 * 1024.0), e.W(), e.C(), d.W(), d.C(),
	       static_cast<unsigned long long>(streamHash), static_cast<unsigned long long>(outHash), stable ? "yes" : "NO");
	return true;
}

// One 10-bit case: P216 (opaque source) or PA16 (the content's alpha as the A plane).
bool RunCase16(const char* res, int w, int h, bool pa16, const Content& ct, int threads, int iters)
{
	std::vector<BYTE> bgra(static_cast<size_t>(w) * h * 4u);
	ct.fill(bgra, w, h, pa16);
	std::vector<uint16_t> src;
	ConvertToP216(bgra, w, h, std::string(ct.name) != "graphics", pa16, src);
	const size_t frameBytes = src.size() * 2u;
	std::vector<uint16_t> out(src.size());

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* enc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* dec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	if (!enc || !dec) { printf("VMX_Create failed\n"); return false; }
	VMX_SetThreads(enc, threads);
	VMX_SetThreads(dec, threads);

	const int maxStream = static_cast<int>(static_cast<size_t>(w) * h * 8u + 65536u);
	std::vector<BYTE> stream(maxStream);
	int len = 0;
	bool ok = true;
	BYTE* srcBytes = reinterpret_cast<BYTE*>(src.data());
	BYTE* outBytes = reinterpret_cast<BYTE*>(out.data());
	auto encode = [&] {
		VMX_SetQuality(enc, 85);
		const VMX_ERR e = pa16 ? VMX_EncodePA16(enc, srcBytes, w * 2, 0) : VMX_EncodeP216(enc, srcBytes, w * 2, 0);
		len = VMX_SaveTo(enc, stream.data(), maxStream);
		ok = ok && e == VMX_ERR_OK && len > 0;
	};
	auto decode = [&] {
		const VMX_ERR e = VMX_LoadFrom(dec, stream.data(), len);
		const VMX_ERR d = pa16 ? VMX_DecodePA16(dec, outBytes, w * 2) : VMX_DecodeP216(dec, outBytes, w * 2);
		ok = ok && e == VMX_ERR_OK && d == VMX_ERR_OK;
	};

	for (int i = 0; i < 3; i++) { encode(); decode(); }
	const uint64_t streamHash = Fnv1a(stream.data(), static_cast<size_t>(len));
	const uint64_t outHash = Fnv1a(outBytes, frameBytes);
	const int firstLen = len;

	Series e, d;
	bool stable = true;
	for (int i = 0; i < iters; i++)
	{
		e.Measure(encode);
		d.Measure(decode);
		if (i == 0) stable = len == firstLen && Fnv1a(stream.data(), static_cast<size_t>(len)) == streamHash;
	}
	VMX_Destroy(enc);
	VMX_Destroy(dec);
	if (!ok) { printf("encode or decode failed: %s %s %s\n", res, ct.name, pa16 ? "PA16" : "P216"); return false; }

	printf("| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %016llx | %016llx | %s |\n", res, ct.name,
	       pa16 ? "PA16" : "P216", firstLen / (1024.0 * 1024.0), e.W(), e.C(), d.W(), d.C(),
	       static_cast<unsigned long long>(streamHash), static_cast<unsigned long long>(outHash), stable ? "yes" : "NO");
	return true;
}

} // namespace

int main(int argc, char** argv)
{
	int threads = 8, iters = 0;
	std::string res = "all", contents = "graphics,camera,mixed,noise", bits = "all";
	for (int i = 1; i < argc; i++)
	{
		std::string a = argv[i];
		auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
		if (a == "--res") res = next();
		else if (a == "--threads") threads = atoi(next().c_str());
		else if (a == "--iters") iters = atoi(next().c_str());
		else if (a == "--content") contents = next();
		else if (a == "--bits") bits = next();
		else { printf("usage: %s [--res 1080|4k|all] [--threads N] [--iters N] [--content list] [--bits 8|10|all]\n", argv[0]); return 2; }
	}

	struct Res { const char* name; int w, h; };
	const Res resList[] = { { "1080p", 1920, 1080 }, { "4K", 3840, 2160 } };
	printf("CPU threads per instance: %d, profile OMT_SQ, quality 85\n\n", threads);
	const char* tableHead = "| Size | Content | Fmt | Stream MB | Enc wall | Enc CPU | Dec wall | Dec CPU | Stream hash | Output hash | Repeatable |\n"
	                        "|---|---|---|---:|---:|---:|---:|---:|---|---|---|\n";
	auto wanted = [&](const Res& r, const Content& ct) {
		if (res != "all" && !((res == "1080" && r.w == 1920) || (res == "4k" && r.w == 3840))) return false;
		return ("," + contents + ",").find(std::string(",") + ct.name + ",") != std::string::npos;
	};
	if (bits != "10")
	{
		printf("## CPU codec, ms per frame (encode = encode + SaveTo, decode = LoadFrom + decode; wall median, CPU mean)\n\n%s", tableHead);
		for (const Res& r : resList)
			for (const Content& ct : kContents)
			{
				if (!wanted(r, ct)) continue;
				for (int alpha = 1; alpha >= 0; alpha--)
				{
					const int n = iters > 0 ? iters : (r.w > 1920 ? 21 : 41);
					if (!RunCase(r.name, r.w, r.h, alpha != 0, ct, threads, n)) return 1;
				}
			}
	}
	if (bits != "8")
	{
		printf("\n## 10-bit CPU codec (P216 and PA16, 10-bit samples in 16-bit words), ms per frame (same measurement as above)\n\n%s", tableHead);
		for (const Res& r : resList)
			for (const Content& ct : kContents)
			{
				if (!wanted(r, ct)) continue;
				for (int pa16 = 0; pa16 <= 1; pa16++)
				{
					const int n = iters > 0 ? iters : (r.w > 1920 ? 21 : 41);
					if (!RunCase16(r.name, r.w, r.h, pa16 != 0, ct, threads, n)) return 1;
				}
			}
	}
	return 0;
}
