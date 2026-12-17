/*
 * MIT License
 *
 * CPU-only test of the hybrid compact-block entropy path:
 *   VMX_DecodeToCompactBlocks -> VMX_EncodeFromCompactBlocks must give back the
 *   very bitstream that the CPU encoder wrote, whatever order the blocks' AC
 *   words sit in. Three layouts are checked:
 *     - ordered:  as VMX_DecodeToCompactBlocks writes them;
 *     - shuffled: each slice's blocks moved to a random order, as the Vulkan
 *                 encoder's per-block atomicAdd leaves them on a real GPU;
 *     - tight:    all words packed end to end with totalAcWords set to the exact
 *                 count, so the last blocks sit right at the end of the buffer.
 *
 * With --bench it also times entropy from ordered and shuffled layouts, cold.
 *
 * Usage: vmx_hybrid_compact [--bench] [--threads N] [--iters N]
 */
#include "vmxcodec.h"
#include "vmxcodec_hybrid.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

double NowMs()
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<uint64_t> g_evict;
volatile uint64_t g_sink = 0;
void EvictCaches()
{
	if (g_evict.empty()) g_evict.assign(512u * 1024u * 1024u / 8u, 1);
	uint64_t s = 0;
	for (size_t i = 0; i < g_evict.size(); i += 8) s += g_evict[i];
	g_sink += s;
}

void Fill(std::vector<BYTE>& p, int w, int h, bool alpha, int kind)
{
	uint32_t s = 0xBADC0DEu;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			BYTE* px = &p[(static_cast<size_t>(y) * w + x) * 4u];
			s = s * 1664525u + 1013904223u;
			if (kind == 0) // noise
			{
				px[0] = static_cast<BYTE>(s >> 24); px[1] = static_cast<BYTE>(s >> 16); px[2] = static_cast<BYTE>(s >> 8);
				px[3] = alpha ? static_cast<BYTE>(s) : 255;
			}
			else if (kind == 1) // flat graphics with a few edges
			{
				const bool box = y > h / 3 && y < h * 2 / 3 && x > w / 5 && x < w * 3 / 5;
				const bool line = box && (x % 23 == 0 || y % 17 == 0);
				px[0] = static_cast<BYTE>(line ? 250 : (box ? 120 : 24));
				px[1] = static_cast<BYTE>(line ? 250 : (box ? 60 : 20));
				px[2] = static_cast<BYTE>(line ? 250 : (box ? 10 : 32));
				px[3] = static_cast<BYTE>(alpha ? (box ? 230 : 0) : 255);
			}
			else // smooth gradient plus light grain
			{
				const int g = static_cast<int>((s >> 28) & 7) - 3;
				px[0] = static_cast<BYTE>(std::clamp(x * 255 / w + g, 0, 255));
				px[1] = static_cast<BYTE>(std::clamp(y * 255 / h + g, 0, 255));
				px[2] = static_cast<BYTE>(std::clamp((x + y) * 255 / (w + h) + g, 0, 255));
				px[3] = alpha ? static_cast<BYTE>((x ^ y) & 0xFF) : 255;
			}
		}
}

struct Compact {
	VMX_HYBRID_PLANE hp[4] = {};
	std::vector<VMX_HYBRID_BLOCK_HDR> hdr[4];
	std::vector<uint32_t> ac[4];
	void Bind(int planes)
	{
		for (int p = 0; p < planes; p++) { hp[p].blocks = hdr[p].data(); hp[p].acWords = ac[p].data(); }
	}
};

// Words a block occupies: its value count rounded up to whole words.
uint32_t BlockWords(const VMX_HYBRID_BLOCK_HDR& b)
{
	const uint64_t m = (static_cast<uint64_t>(b.maskHi) << 32) | (b.maskLo & ~1u);
	uint32_t n = 0;
	for (uint64_t t = m; t; t &= t - 1) n++;
	return (n + 1u) >> 1;
}

// Rebuild 'src' into 'dst' with each slice's blocks in the order given by 'order'
// (identity, shuffled) or packed end to end over the whole plane when tight is set.
void Relayout(const Compact& src, Compact& dst, int planes, std::mt19937* rng, bool tight)
{
	for (int p = 0; p < planes; p++)
	{
		const VMX_HYBRID_PLANE& sp = src.hp[p];
		dst.hp[p] = sp;
		dst.hdr[p] = src.hdr[p];
		dst.ac[p].assign(src.ac[p].size(), 0xDEADBEEFu);
		const uint32_t perSlice = sp.blockCols * 2u;
		const uint32_t slices = sp.blockRows / 2u;
		uint32_t tightCursor = 0;
		for (uint32_t s = 0; s < slices; s++)
		{
			std::vector<uint32_t> idx(perSlice);
			for (uint32_t i = 0; i < perSlice; i++) idx[i] = s * perSlice + i;
			if (rng) std::shuffle(idx.begin(), idx.end(), *rng);
			uint32_t cursor = tight ? tightCursor : s * sp.sliceAcWordStride;
			for (uint32_t bi : idx)
			{
				const VMX_HYBRID_BLOCK_HDR& b = src.hdr[p][bi];
				const uint32_t words = BlockWords(b);
				if (!words) continue;
				memcpy(&dst.ac[p][cursor], &src.ac[p][b.acWordOffset], words * 4u);
				dst.hdr[p][bi].acWordOffset = cursor;
				cursor += words;
			}
			if (tight) tightCursor = cursor;
		}
		if (tight)
		{
			dst.ac[p].resize(std::max(tightCursor, 1u)); // keep a valid pointer
			dst.ac[p].shrink_to_fit();
			dst.hp[p].totalAcWords = tightCursor;
		}
	}
	dst.Bind(planes);
}

bool RunCase(int w, int h, bool alpha, int kind, bool bench, int threads, int iters)
{
	static const char* kinds[] = { "noise", "graphics", "gradient" };
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	std::vector<BYTE> img(imgBytes);
	Fill(img, w, h, alpha, kind);

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* enc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* dec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* re = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	// Sizes whose bitrate table entry has a DC shift store the DC term in a form the
	// compact decode does not hand back for re-encoding, so run every size without
	// one. The AC path under test is the same either way.
	for (VMX_INSTANCE* i : { enc, dec, re })
	{
		VMX_SetThreads(i, threads);
		int fMin = 0, fMax = 0, minQ = 0, dcShift = 0;
		VMX_GetEncodingParameters(i, &fMin, &fMax, &minQ, &dcShift);
		VMX_SetEncodingParameters(i, fMin, fMax, minQ, 0);
	}
	VMX_SetQuality(enc, 85);

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> ref(maxStream), out(maxStream);
	if (alpha) VMX_EncodeBGRA(enc, img.data(), w * 4, 0); else VMX_EncodeBGRX(enc, img.data(), w * 4, 0);
	const int refLen = VMX_SaveTo(enc, ref.data(), maxStream);

	const int planes = alpha ? 4 : 3;
	Compact ordered;
	VMX_GetHybridLayout(dec, planes, ordered.hp);
	for (int p = 0; p < planes; p++)
	{
		ordered.hdr[p].resize(ordered.hp[p].totalBlocks);
		ordered.ac[p].resize(ordered.hp[p].totalAcWords);
	}
	ordered.Bind(planes);
	VMX_LoadFrom(dec, ref.data(), refLen);
	if (VMX_DecodeToCompactBlocks(dec, ordered.hp, planes) != VMX_ERR_OK) { printf("FAIL decode to compact\n"); return false; }

	std::mt19937 rng(1234u + static_cast<uint32_t>(w * 7 + h + kind));
	Compact shuffled, tight;
	Relayout(ordered, shuffled, planes, &rng, false);
	Relayout(ordered, tight, planes, nullptr, true);

	auto encodeFrom = [&](Compact& c) -> int {
		VMX_SetQuality(re, 85);
		if (VMX_EncodeFromCompactBlocks(re, c.hp, planes, 0) != VMX_ERR_OK) return -1;
		return VMX_SaveTo(re, out.data(), maxStream);
	};
	bool ok = true;
	const char* names[] = { "ordered", "shuffled", "tight" };
	Compact* layouts[] = { &ordered, &shuffled, &tight };
	for (int i = 0; i < 3; i++)
	{
		const int len = encodeFrom(*layouts[i]);
		if (len != refLen || memcmp(out.data(), ref.data(), refLen) != 0)
		{
			printf("FAIL %dx%d %s %s %s: %d vs %d bytes\n", w, h, kinds[kind], alpha ? "BGRA" : "BGRX", names[i], len, refLen);
			ok = false;
		}
	}
	// Slice streams coded elsewhere: split the reference frame into its slice streams, lay them out at
	// the instance's per-slice capacity as a GPU entropy coder does, and write the frame again.
	if (ok)
	{
		uint32_t dcCap = 0, acCap = 0;
		VMX_HYBRID_QUANT_PARAMS qp{};
		VMX_GetHybridQuantParams(re, &qp);
		const int slices = qp.sliceCount;
		if (VMX_GetSliceStreamCapacity(re, &dcCap, &acCap) != VMX_ERR_OK || dcCap == 0 || acCap == 0 || slices <= 0)
		{
			printf("FAIL %dx%d slice stream capacity\n", w, h);
			ok = false;
		}
		else
		{
			std::vector<BYTE> dcs((size_t)slices * dcCap), acs((size_t)slices * acCap);
			std::vector<uint32_t> lens((size_t)slices * 2u);
			const BYTE* b = ref.data() + 3; // no DC shift in these cases: 3-byte frame header
			bool parsed = ref[2] == slices;
			for (int pass = 0; pass < 2 && parsed; pass++)
				for (int i = 0; i < slices && parsed; i++)
				{
					uint32_t len = 0;
					memcpy(&len, b, 4);
					b += 4;
					if (len > (pass ? acCap : dcCap) || b + len > ref.data() + refLen) { parsed = false; break; }
					memcpy((pass ? acs.data() + (size_t)i * acCap : dcs.data() + (size_t)i * dcCap), b, len);
					lens[2 * i + pass] = len;
					b += len;
				}
			VMX_SetQuality(re, 85);
			const int len = parsed ? VMX_SaveFromSliceStreams(re, planes, 0, dcs.data(), dcCap, acs.data(), acCap,
			                                                   lens.data(), out.data(), maxStream) : -1;
			if (len != refLen || memcmp(out.data(), ref.data(), refLen) != 0)
			{
				printf("FAIL %dx%d %s %s slice streams: %d vs %d bytes\n", w, h, kinds[kind], alpha ? "BGRA" : "BGRX", len, refLen);
				ok = false;
			}
			// In place: the streams already at their final positions behind a 5-byte header reserve,
			// as a host application's output node lays them out; only the header and lengths are written.
			if (parsed)
			{
				int fmin = 0, fmax = 0, minq = 0, dcShift = 0;
				VMX_GetEncodingParameters(re, &fmin, &fmax, &minq, &dcShift);
				const size_t hdr = dcShift > 0 ? 5 : 3, reserve = 5;
				std::vector<BYTE> inpl((size_t)maxStream + reserve, 0xAA);
				size_t pos = reserve;
				for (int pass = 0; pass < 2; pass++)
					for (int i = 0; i < slices; i++)
					{
						const uint32_t n = lens[2 * i + pass];
						pos += 4;
						memcpy(inpl.data() + pos, pass ? acs.data() + (size_t)i * acCap : dcs.data() + (size_t)i * dcCap, n);
						pos += n;
					}
				VMX_SetQuality(re, 85);
				BYTE* frame = inpl.data() + (reserve - hdr);
				const int ilen = VMX_SaveFromSliceStreams(re, planes, 0, nullptr, 0, nullptr, 0, lens.data(), frame,
				                                          maxStream);
				if (ilen != refLen || memcmp(frame, ref.data(), refLen) != 0)
				{
					printf("FAIL %dx%d %s %s slice streams in place: %d vs %d bytes\n", w, h, kinds[kind],
					       alpha ? "BGRA" : "BGRX", ilen, refLen);
					ok = false;
				}
				// Only one of the two stream pointers is an error.
				if (VMX_SaveFromSliceStreams(re, planes, 0, dcs.data(), dcCap, nullptr, 0, lens.data(), out.data(),
				                             maxStream) != 0)
				{
					printf("FAIL %dx%d slice streams with one null pointer accepted\n", w, h);
					ok = false;
				}
			}
			// A stream one byte past the capacity is refused, as the CPU encoder refuses it.
			lens[1] = acCap + 1u;
			if (parsed && VMX_SaveFromSliceStreams(re, planes, 0, dcs.data(), dcCap, acs.data(), acCap,
			                                       lens.data(), out.data(), maxStream) != 0)
			{
				printf("FAIL %dx%d slice stream over capacity accepted\n", w, h);
				ok = false;
			}
		}
	}
	if (ok) printf("PASS %dx%d %-8s %s (ordered, shuffled, tight, slice streams bit-exact, in place)\n", w, h, kinds[kind], alpha ? "BGRA" : "BGRX");

	if (ok && bench)
	{
		std::vector<double> tOrd, tShuf, tDec;
		for (int it = 0; it < iters; it++)
		{
			EvictCaches();
			double t0 = NowMs(); encodeFrom(ordered); tOrd.push_back(NowMs() - t0);
			EvictCaches();
			t0 = NowMs(); encodeFrom(shuffled); tShuf.push_back(NowMs() - t0);
			EvictCaches();
			t0 = NowMs();
			VMX_LoadFrom(dec, ref.data(), refLen);
			VMX_DecodeToCompactBlocks(dec, ordered.hp, planes);
			tDec.push_back(NowMs() - t0);
		}
		std::sort(tOrd.begin(), tOrd.end());
		std::sort(tShuf.begin(), tShuf.end());
		std::sort(tDec.begin(), tDec.end());
		printf("     ms (median, cold): encode entropy ordered %.2f, shuffled %.2f; decode entropy %.2f\n",
		       tOrd[tOrd.size() / 2], tShuf[tShuf.size() / 2], tDec[tDec.size() / 2]);
	}

	VMX_Destroy(enc); VMX_Destroy(dec); VMX_Destroy(re);
	return ok;
}

} // namespace

int main(int argc, char** argv)
{
	bool bench = false;
	int threads = 4, iters = 9;
	for (int i = 1; i < argc; i++)
	{
		const std::string a = argv[i];
		if (a == "--bench") bench = true;
		else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
		else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
	}
	bool ok = true;
	if (bench)
	{
		for (bool alpha : { false, true })
			for (int kind : { 0, 1 }) ok &= RunCase(3840, 2160, alpha, kind, true, threads, iters);
	}
	else
	{
		const int sizes[][2] = { { 1920, 1080 }, { 720, 576 }, { 1288, 724 }, { 3840, 2160 } };
		for (auto& s : sizes)
			for (bool alpha : { false, true })
				for (int kind : { 0, 1, 2 }) ok &= RunCase(s[0], s[1], alpha, kind, false, threads, iters);
	}
	printf(ok ? "ALL HYBRID COMPACT TESTS PASSED!\n" : "HYBRID COMPACT TESTS FAILED\n");
	return ok ? 0 : 1;
}
