// Experimental NV12 (Android camera input) encode benchmark. Not for merging.
// Usage: vmx_nv12_bench [--threads N] [--iters N] [--rc] [--content camera|clean|graphics] [--fmt nv12|nv21|uyvy|bgra]
#include "vmxcodec.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double NowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint64_t Fnv(const BYTE* p, size_t n) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; } return h; }
static BYTE C8(int v) { return (BYTE)(v < 0 ? 0 : v > 255 ? 255 : v); }

// BGRA content -> planes
// 1/f value noise: a stand-in for natural camera texture (foliage, fabric, faces).
static float Lattice(int x, int y, int oct) { uint32_t v = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)oct * 2246822519u; v = (v ^ (v >> 13)) * 1274126177u; return (float)((v ^ (v >> 16)) & 1023) / 1023.0f - 0.5f; }
static float ValueNoise(float x, float y, int oct) {
	int xi = (int)x, yi = (int)y; float fx = x - xi, fy = y - yi; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
	float a = Lattice(xi, yi, oct), b = Lattice(xi + 1, yi, oct), c = Lattice(xi, yi + 1, oct), d = Lattice(xi + 1, yi + 1, oct);
	return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}
static void MakeNatural(std::vector<BYTE>& p, int w, int h) {
	uint32_t s = 0x1234567u;
	for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
		float l = 0, c1 = 0, amp = 1.0f, f = 1.0f / 256.0f;
		for (int o = 0; o < 7; o++) { l += amp * ValueNoise(x * f, y * f, o); c1 += amp * ValueNoise(x * f, y * f, o + 11); amp *= 0.62f; f *= 2.0f; }
		float cx = x - w * 0.6f, cy = y - h * 0.45f; bool disc = cx * cx + cy * cy < (h * 0.2f) * (h * 0.2f);
		int L = (int)(128 + 150 * l) + (disc ? 40 : 0);
		s = s * 1664525u + 1013904223u; int n = (int)((s >> 24) % 5) - 2;
		BYTE* px = &p[((size_t)y * w + x) * 4];
		px[0] = C8(L + (int)(60 * c1) + n); px[1] = C8(L + n); px[2] = C8(L - (int)(60 * c1) + (disc ? 30 : 0) + n); px[3] = 255;
	}
}

static void MakeBgra(std::vector<BYTE>& p, int w, int h, const std::string& content) {
	p.resize((size_t)w * h * 4);
	if (content == "natural") { MakeNatural(p, w, h); return; }
	uint32_t s = 0xC0FFEEu;
	for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
		BYTE* px = &p[((size_t)y * w + x) * 4];
		s = s * 1664525u + 1013904223u;
		if (content == "noise") { px[0] = (BYTE)(s >> 8); px[1] = (BYTE)(s >> 16); px[2] = (BYTE)(s >> 24); px[3] = 255; continue; }
		if (content == "graphics") {
			int b = 24, g = 20, r = 32;
			if (y < h / 10) { int bar = (x * 7) / w; b = (bar & 1) ? 235 : 16; g = (bar & 2) ? 235 : 16; r = (bar & 4) ? 235 : 16; }
			else if (y > h * 7 / 10 && y < h * 17 / 20 && x > w / 12 && x < w * 3 / 4) { b = 120; g = 60; r = 10; }
			px[0] = (BYTE)b; px[1] = (BYTE)g; px[2] = (BYTE)r; px[3] = 255;
			continue;
		}
		int amp = content == "clean" ? 1 : 4;
		int n = (int)((s >> 24) % (2 * amp + 1)) - amp;
		int fx = (x * 255) / w, fy = (y * 255) / h;
		int blob = ((x / 97) * 31 + (y / 71) * 17) & 63;
		px[0] = C8(40 + fx / 2 + blob + n); px[1] = C8(60 + fy / 2 + blob / 2 + n); px[2] = C8(90 + (fx + fy) / 4 + n); px[3] = 255;
	}
}

int main(int argc, char** argv) {
	int threads = 1, iters = 60, fixq = 85, gapUs = 0; bool rc = false; std::string content = "camera", fmt = "nv12"; int w = 1920, h = 1080;
	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		if (a == "--threads") threads = atoi(argv[++i]);
		else if (a == "--iters") iters = atoi(argv[++i]);
		else if (a == "--q") fixq = atoi(argv[++i]);
		else if (a == "--rc") rc = true;
		else if (a == "--content") content = argv[++i];
		else if (a == "--fmt") fmt = argv[++i];
		else if (a == "--4k") { w = 3840; h = 2160; }
		else if (a == "--gap") gapUs = atoi(argv[++i]);
	}
	std::vector<BYTE> bgra;
	if (content.rfind("file:", 0) == 0) {
		bgra.resize((size_t)w * h * 4);
		FILE* f = fopen(content.c_str() + 5, "rb");
		if (!f || fread(bgra.data(), 1, bgra.size(), f) != bgra.size()) { printf("cannot read %s\n", content.c_str() + 5); return 1; }
		fclose(f);
	}
	else MakeBgra(bgra, w, h, content);
	// BT.709 limited-range conversion to NV12 / UYVY
	std::vector<BYTE> Y((size_t)w * h), UV((size_t)w * h / 2), uyvy((size_t)w * h * 2);
	auto toYuv = [&](int x, int y, int& yy, int& u, int& v) {
		const BYTE* px = &bgra[((size_t)y * w + x) * 4];
		int r = px[2], g = px[1], b = px[0];
		yy = (47 * r + 157 * g + 16 * b + 128) / 256 + 16;
		u = (-26 * r - 87 * g + 112 * b + 128) / 256 + 128;
		v = (112 * r - 102 * g - 10 * b + 128) / 256 + 128;
	};
	for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
		int yy, u, v; toYuv(x, y, yy, u, v); Y[(size_t)y * w + x] = C8(yy);
		if (!(x & 1)) { uyvy[((size_t)y * w + x) * 2] = C8(u); uyvy[((size_t)y * w + x) * 2 + 2] = C8(v); }
		uyvy[((size_t)y * w + x) * 2 + 1] = C8(yy);
		if (!(x & 1) && !(y & 1)) { UV[(size_t)(y / 2) * w + x] = C8(fmt == "nv21" ? v : u); UV[(size_t)(y / 2) * w + x + 1] = C8(fmt == "nv21" ? u : v); }
	}
	VMX_INSTANCE* inst = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_SetThreads(inst, threads);
	std::vector<BYTE> out((size_t)w * h * 4);
	std::vector<double> t, te, ts; int n = 0; uint64_t hash = 0;
	for (int i = 0; i < iters + 5; i++) {
		if (!rc) VMX_SetQuality(inst, fixq);
		if (gapUs) std::this_thread::sleep_for(std::chrono::microseconds(gapUs));
		double t0 = NowMs();
		VMX_ERR e;
		if (fmt == "nv12") e = VMX_EncodeNV12(inst, Y.data(), w, UV.data(), w, 0);
		else if (fmt == "nv21") e = VMX_EncodeNV21(inst, Y.data(), w, UV.data(), w, 0);
		else if (fmt == "uyvy") e = VMX_EncodeUYVY(inst, uyvy.data(), w * 2, 0);
		else e = VMX_EncodeBGRA(inst, bgra.data(), w * 4, 0);
		double t1 = NowMs();
		n = VMX_SaveTo(inst, out.data(), (int)out.size());
		double dt = NowMs() - t0;
		if (i >= 5) { te.push_back(t1 - t0); ts.push_back(NowMs() - t1); }
		if (e != VMX_ERR_OK || n <= 0) { printf("encode failed\n"); return 1; }
		if (i >= 5) t.push_back(dt);
		if (i == 4) hash = Fnv(out.data(), n);
	}
	std::sort(t.begin(), t.end()); std::sort(te.begin(), te.end()); std::sort(ts.begin(), ts.end());
	printf("split enc %.3f save %.3f (medians)\n", te[te.size() / 2], ts[ts.size() / 2]);
	printf("| %s | %s | %dx%d | T%d | %s | %.3f | %.3f | q%d | %d KB | %016llx |\n", fmt.c_str(), content.c_str(), w, h, threads, rc ? "rc" : "q85",
		t[t.size() / 2], t[0], VMX_GetQuality(inst), n / 1024, (unsigned long long)hash);
	VMX_Destroy(inst);
	return 0;
}
