/*
 * MIT License
 *
 * End-to-end benchmark for the libvmx hybrid Vulkan path versus the CPU path.
 *
 * The existing vulkan_hybrid_test --bench measures only the "GPU-resident"
 * case (source pixels already in a device-local buffer, decoded pixels wanted
 * in a device-local buffer) on one synthetic frame. This tool adds:
 *
 *   - Four content types: graphics (flat fills, text-like edges), camera-like
 *     (smooth gradients with mild sensor noise), mixed (the hybrid test frame)
 *     and noise (worst-case high entropy).
 *   - Both data placements:
 *       gpu  : pixels live on the GPU (render engine output / texture input).
 *              CPU path pays a full-frame readback (encode) or upload (decode).
 *       host : pixels live in system RAM (capture card, file, CPU renderer).
 *              Hybrid path pays a full-frame upload (encode) or readback (decode).
 *   - Wall time and process CPU time per frame (median), so the table shows
 *     both latency and how much CPU each path keeps busy.
 *   - The Vulkan submit + fence round trip for an empty-sized copy, which is the
 *     fixed sync cost every hybrid frame pays.
 *   - A bit-exactness check per content type (hybrid bitstream == CPU bitstream).
 *
 * Timings from a software Vulkan device (llvmpipe/lavapipe, SwiftShader) are not
 * GPU speed; the tool prints a warning in that case.
 *
 * The hybrid encode codes the entropy on the GPU by default (VMX_VulkanSetGpuEntropy);
 * --cpu-entropy measures the hybrid encode with the CPU entropy path instead. With GPU
 * entropy, the encode "Entropy" column is the CPU writing the frame from the GPU's streams.
 *
 * A last table gives the GPU execution time of each compute pass from Vulkan timestamp
 * queries (DCT/quantization, GPU entropy, IDCT), which a busy GPU or the submit round trip
 * does not hide. "-" means the queue has no timestamps.
 *
 * Usage: vmx_vulkan_e2e_bench [--res 1080|4k|all] [--threads N] [--iters N]
 *                             [--content graphics,camera,mixed,noise] [--device N]
 *                             [--cpu-entropy]
 */
#include "vmxcodec.h"
#include "vmxcodec_hybrid.h"
#include "../vulkan/vmx_vulkan.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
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

// Process CPU time (all threads, user + kernel) in milliseconds.
#if defined(_WIN32)
// GetProcessTimes() only advances in 15.625 ms ticks, far coarser than a frame.
// QueryProcessCycleTime() counts TSC cycles exactly; convert with a TSC rate
// calibrated against the steady clock once.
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

inline BYTE Clamp8(int v) { return static_cast<BYTE>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

struct Lcg {
	uint32_t s;
	explicit Lcg(uint32_t seed) : s(seed) {}
	uint32_t Next() { s = s * 1664525u + 1013904223u; return s; }
};

// Broadcast graphics: dark flat background, a lower-third box with soft alpha,
// text-like 1-2 px strokes, a logo bug and colour bars. Mostly flat 8x8 blocks.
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
				// "Text": thin strokes on a character grid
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

// Camera-like: large smooth gradients with mild per-pixel sensor noise.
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

// The mixed frame from vulkan_hybrid_test.cpp (bars, gradients, textured noise).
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

// Worst case: uniform random pixels.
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

double Median(std::vector<double> v)
{
	if (v.empty()) return 0.0;
	std::sort(v.begin(), v.end());
	return v[v.size() / 2];
}

struct Sample { double wall = 0.0, cpu = 0.0; };
// Wall time is a median per frame; CPU time is the mean over all iterations.
struct Series {
	std::vector<double> wall;
	double cpuSum = 0.0;
	void Add(const Sample& s) { wall.push_back(s.wall); cpuSum += s.cpu; }
	double W() const { return Median(wall); }
	double C() const { return wall.empty() ? 0.0 : cpuSum / static_cast<double>(wall.size()); }
};

template <class F>
Sample Measure(F&& f)
{
	const double c0 = CpuMs(), t0 = NowMs();
	f();
	return { NowMs() - t0, CpuMs() - c0 };
}

struct Row {
	std::string res, content, fmt;
	double streamMB = 0.0;
	bool bitExact = false;
	// encode
	double encCpuGpuSrc = 0, encHybGpuSrc = 0, encCpuHostSrc = 0, encHybHostSrc = 0;
	double encCpuGpuSrcCpu = 0, encHybGpuSrcCpu = 0, encCpuHostSrcCpu = 0, encHybHostSrcCpu = 0;
	double encGpuWait = 0, encEntropy = 0, encUpload = 0, encReadback = 0;
	double encShader = -1, encEntShader = -1; // GPU timestamps, -1 if none
	// decode
	double decCpuGpuDst = 0, decHybGpuDst = 0, decCpuHostDst = 0, decHybHostDst = 0;
	double decCpuGpuDstCpu = 0, decHybGpuDstCpu = 0, decCpuHostDstCpu = 0, decHybHostDstCpu = 0;
	double decGpuWait = 0, decEntropy = 0, decUpload = 0, decReadback = 0;
	double decShader = -1;
};

bool RunCase(VMX_VulkanContext* vk, int w, int h, bool hasAlpha, const Content& ct,
             int threads, int iters, Row& row)
{
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	std::vector<BYTE> src(imgBytes);
	ct.fill(src, w, h, hasAlpha);

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* cpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* cpuDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	for (VMX_INSTANCE* i : { cpuEnc, gpuEnc, cpuDec, gpuDec }) VMX_SetThreads(i, threads);

	VkDevice dev = VMX_VulkanGetDevice(vk);
	VkBuffer devIn = VK_NULL_HANDLE, devOut = VK_NULL_HANDLE, stage = VK_NULL_HANDLE;
	VkDeviceMemory mDevIn = VK_NULL_HANDLE, mDevOut = VK_NULL_HANDLE, mStage = VK_NULL_HANDLE;
	const VkBufferUsageFlags devUse = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	bool ok = VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devIn, &mDevIn)
	       && VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devOut, &mDevOut)
	       && (VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
	                                  &stage, &mStage) ||
	           VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	                                  &stage, &mStage));
	if (!ok) { printf("buffer allocation failed\n"); return false; }

	void* stagePtr = nullptr;
	vkMapMemory(dev, mStage, 0, imgBytes, 0, &stagePtr);
	BYTE* stageBytes = static_cast<BYTE*>(stagePtr);
	memcpy(stageBytes, src.data(), imgBytes);
	VMX_VulkanCopyBufferSync(vk, stage, devIn, imgBytes);

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> cpuStream(maxStream), gpuStream(maxStream), cpuOut(imgBytes);
	int cpuLen = 0, gpuLen = 0;

	auto cpuEncode = [&](const BYTE* pixels) {
		VMX_SetQuality(cpuEnc, 85);
		if (hasAlpha) VMX_EncodeBGRA(cpuEnc, const_cast<BYTE*>(pixels), w * 4, 0);
		else          VMX_EncodeBGRX(cpuEnc, const_cast<BYTE*>(pixels), w * 4, 0);
		cpuLen = VMX_SaveTo(cpuEnc, cpuStream.data(), maxStream);
	};
	VMX_VulkanTiming et{}, dt{};
	auto hybEncode = [&]() {
		VMX_SetQuality(gpuEnc, 85);
		gpuLen = VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, static_cast<uint32_t>(w), hasAlpha,
		                                          gpuStream.data(), maxStream, nullptr, &et);
	};
	auto cpuDecode = [&](BYTE* dst) {
		VMX_LoadFrom(cpuDec, cpuStream.data(), cpuLen);
		if (hasAlpha) VMX_DecodeBGRA(cpuDec, dst, w * 4);
		else          VMX_DecodeBGRX(cpuDec, dst, w * 4);
	};
	auto hybDecode = [&]() {
		VMX_VulkanDecodeToDeviceBuffer(vk, gpuDec, cpuStream.data(), cpuLen, devOut, static_cast<uint32_t>(w), hasAlpha, &dt);
	};

	// Warm up and bit-exactness check.
	for (int i = 0; i < 3; i++) { cpuEncode(src.data()); hybEncode(); hybDecode(); cpuDecode(cpuOut.data()); }
	row.bitExact = (cpuLen == gpuLen && cpuLen > 0 && memcmp(cpuStream.data(), gpuStream.data(), cpuLen) == 0);
	VMX_VulkanCopyBufferSync(vk, devOut, stage, imgBytes);
	row.bitExact = row.bitExact && memcmp(stageBytes, cpuOut.data(), imgBytes) == 0;
	row.streamMB = cpuLen / (1024.0 * 1024.0);

	Series eCG, eHG, eCH, eHH, dCG, dHG, dCH, dHH;
	std::vector<double> eWait, eEnt, eUp, eRb, dWait, dEnt, dUp, dRb, eSh, eEntSh, dSh;
	for (int i = 0; i < iters; i++)
	{
		// Restore the source frame in RAM (later steps reuse the staging buffer). Not timed.
		memcpy(stageBytes, src.data(), imgBytes);

		// --- Encode, source in system RAM (here: the mapped staging buffer) ---
		// CPU: encode straight from RAM.
		eCH.Add(Measure([&] { cpuEncode(stageBytes); }));
		// Hybrid: upload the full frame, then hybrid encode.
		{
			double up = 0;
			eHH.Add(Measure([&] {
				const double t = NowMs();
				VMX_VulkanCopyBufferSync(vk, stage, devIn, imgBytes);
				up = NowMs() - t;
				hybEncode();
			}));
			eUp.push_back(up);
		}

		// --- Encode, source on the GPU (devIn) ---
		// CPU: read the full frame back, then encode.
		{
			double rb = 0;
			eCG.Add(Measure([&] {
				const double t = NowMs();
				VMX_VulkanCopyBufferSync(vk, devIn, stage, imgBytes);
				rb = NowMs() - t;
				cpuEncode(stageBytes);
			}));
			eRb.push_back(rb);
		}
		// Hybrid: compact blocks come back over PCIe inside the GPU wait.
		eHG.Add(Measure([&] { hybEncode(); }));
		eWait.push_back(et.gpuSubmitWaitMs);
		eEnt.push_back(et.cpuEntropyMs);
		if (et.gpuShaderMs >= 0) eSh.push_back(et.gpuShaderMs);
		if (et.gpuEntropyShaderMs >= 0) eEntSh.push_back(et.gpuEntropyShaderMs);

		// --- Decode, destination on the GPU (devOut) ---
		{
			double up = 0;
			dCG.Add(Measure([&] {
				cpuDecode(stageBytes);
				const double t = NowMs();
				VMX_VulkanCopyBufferSync(vk, stage, devOut, imgBytes);
				up = NowMs() - t;
			}));
			dUp.push_back(up);
		}
		dHG.Add(Measure([&] { hybDecode(); }));
		dWait.push_back(dt.gpuSubmitWaitMs);
		dEnt.push_back(dt.cpuEntropyMs);
		if (dt.gpuShaderMs >= 0) dSh.push_back(dt.gpuShaderMs);

		// --- Decode, destination in system RAM ---
		dCH.Add(Measure([&] { cpuDecode(cpuOut.data()); }));
		{
			double rb = 0;
			dHH.Add(Measure([&] {
				hybDecode();
				const double t = NowMs();
				VMX_VulkanCopyBufferSync(vk, devOut, stage, imgBytes);
				rb = NowMs() - t;
			}));
			dRb.push_back(rb);
		}
	}

	row.encCpuGpuSrc = eCG.W(); row.encHybGpuSrc = eHG.W(); row.encCpuHostSrc = eCH.W(); row.encHybHostSrc = eHH.W();
	row.encCpuGpuSrcCpu = eCG.C(); row.encHybGpuSrcCpu = eHG.C(); row.encCpuHostSrcCpu = eCH.C(); row.encHybHostSrcCpu = eHH.C();
	row.encGpuWait = Median(eWait); row.encEntropy = Median(eEnt); row.encUpload = Median(eUp); row.encReadback = Median(eRb);
	row.decCpuGpuDst = dCG.W(); row.decHybGpuDst = dHG.W(); row.decCpuHostDst = dCH.W(); row.decHybHostDst = dHH.W();
	row.decCpuGpuDstCpu = dCG.C(); row.decHybGpuDstCpu = dHG.C(); row.decCpuHostDstCpu = dCH.C(); row.decHybHostDstCpu = dHH.C();
	row.decGpuWait = Median(dWait); row.decEntropy = Median(dEnt); row.decUpload = Median(dUp); row.decReadback = Median(dRb);
	if (!eSh.empty()) row.encShader = Median(eSh);
	if (!eEntSh.empty()) row.encEntShader = Median(eEntSh);
	if (!dSh.empty()) row.decShader = Median(dSh);

	vkUnmapMemory(dev, mStage);
	vkDestroyBuffer(dev, devIn, nullptr); vkFreeMemory(dev, mDevIn, nullptr);
	vkDestroyBuffer(dev, devOut, nullptr); vkFreeMemory(dev, mDevOut, nullptr);
	vkDestroyBuffer(dev, stage, nullptr); vkFreeMemory(dev, mStage, nullptr);
	VMX_Destroy(cpuEnc); VMX_Destroy(gpuEnc); VMX_Destroy(cpuDec); VMX_Destroy(gpuDec);
	return true;
}

double SyncRoundTripMs(VMX_VulkanContext* vk, int iters)
{
	VkBuffer a = VK_NULL_HANDLE, b = VK_NULL_HANDLE;
	VkDeviceMemory ma = VK_NULL_HANDLE, mb = VK_NULL_HANDLE;
	const VkBufferUsageFlags use = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	if (!VMX_VulkanCreateBuffer(vk, 256, use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a, &ma) ||
	    !VMX_VulkanCreateBuffer(vk, 256, use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &b, &mb))
		return -1.0;
	std::vector<double> t;
	for (int i = 0; i < iters + 5; i++)
	{
		const double t0 = NowMs();
		VMX_VulkanCopyBufferSync(vk, a, b, 4);
		if (i >= 5) t.push_back(NowMs() - t0);
	}
	VkDevice dev = VMX_VulkanGetDevice(vk);
	vkDestroyBuffer(dev, a, nullptr); vkFreeMemory(dev, ma, nullptr);
	vkDestroyBuffer(dev, b, nullptr); vkFreeMemory(dev, mb, nullptr);
	return Median(t);
}

bool IsSoftwareDevice(const char* name)
{
	std::string n(name ? name : "");
	for (auto& c : n) c = static_cast<char>(tolower(static_cast<unsigned char>(c)));
	return n.find("llvmpipe") != std::string::npos || n.find("lavapipe") != std::string::npos ||
	       n.find("swiftshader") != std::string::npos || n.find("software") != std::string::npos;
}

} // namespace

int main(int argc, char** argv)
{
	std::string res = "all", contents = "graphics,camera,mixed,noise";
	int threads = 8, iters = 0, device = -1;
	bool cpuEntropy = false;
	for (int i = 1; i < argc; i++)
	{
		std::string a = argv[i];
		auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
		if (a == "--res") res = next();
		else if (a == "--threads") threads = atoi(next().c_str());
		else if (a == "--iters") iters = atoi(next().c_str());
		else if (a == "--content") contents = next();
		else if (a == "--device") device = atoi(next().c_str());
		else if (a == "--cpu-entropy") cpuEntropy = true;
		else { printf("usage: %s [--res 1080|4k|all] [--threads N] [--iters N] [--content list] [--device N] [--cpu-entropy]\n", argv[0]); return 2; }
	}

	VMX_VulkanContext* vk = VMX_VulkanCreateStandalone(device);
	if (!vk) { printf("SKIP: no Vulkan compute device available\n"); return 0; }
	const char* devName = VMX_VulkanDeviceName(vk);
	const bool software = IsSoftwareDevice(devName);
	printf("Vulkan device: %s\n", devName);
	if (software)
		printf("WARNING: software Vulkan device. GPU and transfer timings below are NOT GPU speed;\n"
		       "         only the CPU-side columns (entropy, CPU-only path) mean anything here.\n");
	VMX_VulkanSetGpuEntropy(vk, !cpuEntropy);
	printf("CPU threads per instance: %d, profile OMT_SQ, quality 85 (adaptive bitrate reset each frame)\n", threads);
	printf("Hybrid encode entropy: %s\n", cpuEntropy ? "CPU (--cpu-entropy)" : "GPU (default)");
	printf("Vulkan submit+fence round trip (4-byte copy): %.3f ms\n", SyncRoundTripMs(vk, 50));

	struct Res { const char* name; int w, h; };
	std::vector<Res> resList;
	if (res == "1080" || res == "all") resList.push_back({ "1080p", 1920, 1080 });
	if (res == "4k" || res == "all")   resList.push_back({ "4K", 3840, 2160 });

	std::vector<Row> rows;
	bool allExact = true;
	for (const Res& r : resList)
		for (const Content& ct : kContents)
		{
			if (("," + contents + ",").find(std::string(",") + ct.name + ",") == std::string::npos) continue;
			for (int alpha = 1; alpha >= 0; alpha--)
			{
				Row row;
				row.res = r.name; row.content = ct.name; row.fmt = alpha ? "BGRA" : "BGRX";
				const int n = iters > 0 ? iters : (r.w > 1920 ? 21 : 41);
				if (!RunCase(vk, r.w, r.h, alpha != 0, ct, threads, n, row)) { VMX_VulkanDestroy(vk); return 1; }
				allExact = allExact && row.bitExact;
				printf(".");
				fflush(stdout);
				rows.push_back(row);
			}
		}
	printf("\n\n");

	auto x = [](double cpu, double hyb) { return hyb > 0 ? cpu / hyb : 0.0; };

	printf("## Encode, wall ms per frame (speedup = CPU / hybrid; >1 means GPU path wins)\n\n");
	printf("| Size | Content | Fmt | Stream MB | Src on GPU: CPU | Hybrid | x | Src in RAM: CPU | Hybrid | x | GPU wait | Entropy | Readback (CPU path) | Upload (hybrid) |\n");
	printf("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
	for (const Row& r : rows)
		printf("| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
		       r.res.c_str(), r.content.c_str(), r.fmt.c_str(), r.streamMB,
		       r.encCpuGpuSrc, r.encHybGpuSrc, x(r.encCpuGpuSrc, r.encHybGpuSrc),
		       r.encCpuHostSrc, r.encHybHostSrc, x(r.encCpuHostSrc, r.encHybHostSrc),
		       r.encGpuWait, r.encEntropy, r.encReadback, r.encUpload);

	printf("\n## Decode, wall ms per frame\n\n");
	printf("| Size | Content | Fmt | Dst on GPU: CPU | Hybrid | x | Dst in RAM: CPU | Hybrid | x | GPU wait | Entropy | Upload (CPU path) | Readback (hybrid) |\n");
	printf("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
	for (const Row& r : rows)
		printf("| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
		       r.res.c_str(), r.content.c_str(), r.fmt.c_str(),
		       r.decCpuGpuDst, r.decHybGpuDst, x(r.decCpuGpuDst, r.decHybGpuDst),
		       r.decCpuHostDst, r.decHybHostDst, x(r.decCpuHostDst, r.decHybHostDst),
		       r.decGpuWait, r.decEntropy, r.decUpload, r.decReadback);

	printf("\n## Process CPU time per frame, ms (all threads, mean over iterations; how much CPU each path keeps busy)\n\n");
	printf("| Size | Content | Fmt | Enc GPU-src: CPU | Hybrid | Enc RAM-src: CPU | Hybrid | Dec GPU-dst: CPU | Hybrid | Dec RAM-dst: CPU | Hybrid |\n");
	printf("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
	for (const Row& r : rows)
		printf("| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
		       r.res.c_str(), r.content.c_str(), r.fmt.c_str(),
		       r.encCpuGpuSrcCpu, r.encHybGpuSrcCpu, r.encCpuHostSrcCpu, r.encHybHostSrcCpu,
		       r.decCpuGpuDstCpu, r.decHybGpuDstCpu, r.decCpuHostDstCpu, r.decHybHostDstCpu);

	printf("\n## GPU execution time per frame, ms (timestamp queries, median; \"-\" = not available)\n\n");
	printf("| Size | Content | Fmt | Encode: DCT/quant pass | Entropy pass | Decode: IDCT pass |\n");
	printf("|---|---|---|---:|---:|---:|\n");
	for (const Row& r : rows)
	{
		char a[32], b[32], c[32];
		auto f = [](char* buf, double v) { if (v < 0) snprintf(buf, 32, "-"); else snprintf(buf, 32, "%.3f", v); };
		f(a, r.encShader); f(b, r.encEntShader); f(c, r.decShader);
		printf("| %s | %s | %s | %s | %s | %s |\n", r.res.c_str(), r.content.c_str(), r.fmt.c_str(), a, b, c);
	}

	printf("\nBit-exact (hybrid encode == CPU encode, hybrid decode == CPU decode) for every case: %s\n", allExact ? "yes" : "NO");
	for (const Row& r : rows)
		if (!r.bitExact) printf("  mismatch: %s %s %s\n", r.res.c_str(), r.content.c_str(), r.fmt.c_str());
	if (software) printf("\nReminder: software Vulkan device, GPU timings are not meaningful.\n");

	VMX_VulkanDestroy(vk);
	return allExact ? 0 : 1;
}
