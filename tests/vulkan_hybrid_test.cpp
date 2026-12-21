/*
 * MIT License — Bit-exactness verification and GPU-resident benchmark for
 * libvmx Hybrid Vulkan Compute + CPU Entropy backend.
 */
#include "vmxcodec.h"
#include "vmxcodec_hybrid.h"
#include "../vulkan/vmx_vulkan.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

static double NowMs()
{
	using clk = std::chrono::steady_clock;
	return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

enum class Pattern {
	Mixed,
	// No AC coefficients at all: every Y (and alpha) slice plane is one zero run of 16 * width.
	Flat,
	// Flat, except the last 64 pixels of each slice's lower block row: a long zero run that ends
	// in a nonzero coefficient instead of at the end of the plane.
	FlatRightEdge,
};

static void FillTestFrame(std::vector<BYTE>& bgra, int w, int h, bool withAlphaVariation,
                          Pattern pattern = Pattern::Mixed)
{
	bgra.resize(static_cast<size_t>(w) * h * 4u);
	if (pattern != Pattern::Mixed)
	{
		for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				BYTE* px = bgra.data() + (static_cast<size_t>(y) * w + x) * 4u;
				const bool textured = pattern == Pattern::FlatRightEdge && (y & 15) >= 8 && x >= w - 64;
				px[0] = px[1] = px[2] = static_cast<BYTE>((textured && ((x ^ y) & 1)) ? 255 : 0);
				px[3] = withAlphaVariation ? 128 : 255;
			}
		return;
	}
	uint32_t s = 0x12345678u;
	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
			// Mix flat bands, smooth gradients, sharp edges, and textured noise
			if (y < h / 6)
			{
				// Flat color bars
				int bar = (x * 8) / w;
				bgra[idx + 0] = static_cast<BYTE>((bar & 1) ? 220 : 20);
				bgra[idx + 1] = static_cast<BYTE>((bar & 2) ? 200 : 30);
				bgra[idx + 2] = static_cast<BYTE>((bar & 4) ? 235 : 16);
				bgra[idx + 3] = 255;
			}
			else if (y < h / 2)
			{
				// Smooth gradients + diagonal edge
				bgra[idx + 0] = static_cast<BYTE>((x * 255) / w);
				bgra[idx + 1] = static_cast<BYTE>((y * 255) / h);
				bgra[idx + 2] = static_cast<BYTE>(((x + y) * 255) / (w + h));
				bgra[idx + 3] = withAlphaVariation ? static_cast<BYTE>((x ^ y) & 0xFF) : 255;
			}
			else
			{
				// Textured LCG noise + blocks
				s = s * 1664525u + 1013904223u;
				int base = ((x >> 4) * 37 + (y >> 4) * 53) & 0xFF;
				int n = static_cast<int>((s >> 24) & 0x3F) - 32;
				auto clamp8 = [](int v) -> BYTE { return static_cast<BYTE>(v < 0 ? 0 : (v > 255 ? 255 : v)); };
				bgra[idx + 0] = clamp8(base + n);
				bgra[idx + 1] = clamp8(((base * 3) & 0xFF) - n);
				bgra[idx + 2] = clamp8((255 - base) + (n >> 1));
				bgra[idx + 3] = withAlphaVariation ? static_cast<BYTE>(200 + ((s >> 16) & 55)) : 255;
			}
		}
	}
}

struct CaseSpec {
	const char* name;
	int w, h;
	VMX_PROFILE profile;
	VMX_COLORSPACE cs;
	bool hasAlpha;
	int quality;
	bool scalar = false; // force the non-AVX2 entropy path (ARM64/Android, x86 without AVX2/BMI2)
	Pattern pattern = Pattern::Mixed;
};

static bool VerifyCase(VMX_VulkanContext* vk, const CaseSpec& tc)
{
	const size_t imgBytes = static_cast<size_t>(tc.w) * tc.h * 4u;
	std::vector<BYTE> src(imgBytes);
	FillTestFrame(src, tc.w, tc.h, tc.hasAlpha, tc.pattern);

	VMX_SIZE sz{ tc.w, tc.h };
	VMX_INSTANCE* cpuEnc = VMX_Create(sz, tc.profile, tc.cs);
	VMX_INSTANCE* gpuEnc = VMX_Create(sz, tc.profile, tc.cs);
	VMX_INSTANCE* cpuDec = VMX_Create(sz, tc.profile, tc.cs);
	VMX_INSTANCE* gpuDec = VMX_Create(sz, tc.profile, tc.cs);
	VMX_SetQuality(cpuEnc, tc.quality);
	VMX_SetQuality(gpuEnc, tc.quality);
	if (tc.scalar) { cpuEnc->avx2 = 0; gpuEnc->avx2 = 0; cpuDec->avx2 = 0; gpuDec->avx2 = 0; }

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> cpuStream(maxStream), gpuStream(maxStream);

	// 1. CPU reference encode
	VMX_ERR err = tc.hasAlpha
		? VMX_EncodeBGRA(cpuEnc, src.data(), tc.w * 4, 0)
		: VMX_EncodeBGRX(cpuEnc, src.data(), tc.w * 4, 0);
	if (err != VMX_ERR_OK) { printf("FAIL %s: cpu encode err=%d\n", tc.name, err); return false; }
	int cpuLen = VMX_SaveTo(cpuEnc, cpuStream.data(), maxStream);
	if (cpuLen <= 0) { printf("FAIL %s: cpu SaveTo=%d\n", tc.name, cpuLen); return false; }

	// 2. Upload src to GPU device-local buffer
	VkBuffer stageIn = VK_NULL_HANDLE, devIn = VK_NULL_HANDLE, devOut = VK_NULL_HANDLE, stageOut = VK_NULL_HANDLE;
	VkDeviceMemory mStageIn = VK_NULL_HANDLE, mDevIn = VK_NULL_HANDLE, mDevOut = VK_NULL_HANDLE, mStageOut = VK_NULL_HANDLE;
	VkDevice dev = VMX_VulkanGetDevice(vk);

	bool ok = VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stageIn, &mStageIn)
	       && VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devIn, &mDevIn)
	       && VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devOut, &mDevOut)
	       && VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stageOut, &mStageOut);
	if (!ok) { printf("FAIL %s: vk buffer alloc\n", tc.name); return false; }

	void* p = nullptr;
	vkMapMemory(dev, mStageIn, 0, imgBytes, 0, &p);
	memcpy(p, src.data(), imgBytes);
	vkUnmapMemory(dev, mStageIn);
	VMX_VulkanCopyBufferSync(vk, stageIn, devIn, imgBytes);

	// 3. GPU Hybrid Encode
	bool nonOpaque = false;
	VMX_VulkanTiming et{};
	int gpuLen = VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, static_cast<uint32_t>(tc.w),
	                                              tc.hasAlpha, gpuStream.data(), maxStream, &nonOpaque, &et);
	if (et.gpuEntropy != VMX_VulkanGetGpuEntropy(vk))
	{
		printf("FAIL %s: entropy ran on the %s\n", tc.name, et.gpuEntropy ? "GPU" : "CPU");
		return false;
	}
	if (gpuLen != cpuLen || memcmp(cpuStream.data(), gpuStream.data(), static_cast<size_t>(cpuLen)) != 0)
	{
		size_t firstDiff = 0;
		size_t minLen = std::min(cpuLen, gpuLen);
		while (firstDiff < minLen && cpuStream[firstDiff] == gpuStream[firstDiff]) firstDiff++;
		printf("FAIL %s: ENCODE MISMATCH cpuLen=%d gpuLen=%d firstDiff=%zu (cpu=0x%02x gpu=0x%02x)\n",
		       tc.name, cpuLen, gpuLen, firstDiff,
		       firstDiff < (size_t)cpuLen ? cpuStream[firstDiff] : 0,
		       firstDiff < (size_t)gpuLen ? gpuStream[firstDiff] : 0);
		return false;
	}
	if (tc.hasAlpha && !nonOpaque)
	{
		printf("FAIL %s: expected nonOpaque=true\n", tc.name);
		return false;
	}

	// 4. CPU reference decode
	std::vector<BYTE> cpuOut(imgBytes, 0xCC);
	if (VMX_LoadFrom(cpuDec, cpuStream.data(), cpuLen) != VMX_ERR_OK) { printf("FAIL %s: cpu LoadFrom\n", tc.name); return false; }
	err = tc.hasAlpha
		? VMX_DecodeBGRA(cpuDec, cpuOut.data(), tc.w * 4)
		: VMX_DecodeBGRX(cpuDec, cpuOut.data(), tc.w * 4);
	if (err != VMX_ERR_OK) { printf("FAIL %s: cpu decode\n", tc.name); return false; }

	// 5. GPU Hybrid Decode
	err = VMX_VulkanDecodeToDeviceBuffer(vk, gpuDec, cpuStream.data(), cpuLen, devOut, static_cast<uint32_t>(tc.w), tc.hasAlpha);
	if (err != VMX_ERR_OK) { printf("FAIL %s: gpu decode err=%d\n", tc.name, err); return false; }

	VMX_VulkanCopyBufferSync(vk, devOut, stageOut, imgBytes);
	std::vector<BYTE> gpuOut(imgBytes);
	vkMapMemory(dev, mStageOut, 0, imgBytes, 0, &p);
	memcpy(gpuOut.data(), p, imgBytes);
	vkUnmapMemory(dev, mStageOut);

	if (memcmp(cpuOut.data(), gpuOut.data(), imgBytes) != 0)
	{
		size_t diffCount = 0;
		size_t firstIdx = 0;
		int maxErr = 0;
		for (size_t i = 0; i < imgBytes; i++)
		{
			if (cpuOut[i] != gpuOut[i])
			{
				if (diffCount == 0) firstIdx = i;
				diffCount++;
				int d = std::abs((int)cpuOut[i] - (int)gpuOut[i]);
				if (d > maxErr) maxErr = d;
			}
		}
		printf("FAIL %s: DECODE MISMATCH diffBytes=%zu maxErr=%d firstIdx=%zu (px=%zu,%zu ch=%zu cpu=%u gpu=%u)\n",
		       tc.name, diffCount, maxErr, firstIdx,
		       (firstIdx / 4) % tc.w, (firstIdx / 4) / tc.w, firstIdx % 4,
		       cpuOut[firstIdx], gpuOut[firstIdx]);
		size_t px = (firstIdx / 4) % tc.w, py = (firstIdx / 4) / tc.w;
		printf("  CPU planes at (%zu,%zu): Y=%u U=%u V=%u A=%u | CPU BGRA=(%u,%u,%u,%u) GPU BGRA=(%u,%u,%u,%u)\n",
		       px, py,
		       cpuDec->Planes[0].Data[py * cpuDec->Planes[0].Stride + px],
		       cpuDec->Planes[1].Data[py * cpuDec->Planes[1].Stride + (px >> 1)],
		       cpuDec->Planes[2].Data[py * cpuDec->Planes[2].Stride + (px >> 1)],
		       cpuDec->Planes[3].Data[py * cpuDec->Planes[3].Stride + px],
		       cpuOut[(py * tc.w + px)*4 + 0], cpuOut[(py * tc.w + px)*4 + 1], cpuOut[(py * tc.w + px)*4 + 2], cpuOut[(py * tc.w + px)*4 + 3],
		       gpuOut[(py * tc.w + px)*4 + 0], gpuOut[(py * tc.w + px)*4 + 1], gpuOut[(py * tc.w + px)*4 + 2], gpuOut[(py * tc.w + px)*4 + 3]);
		// Print compact block header for Y, U, V at (px/8, py/8)
		VMX_HYBRID_PLANE hp[4] = {};
		VMX_GetHybridLayout(cpuDec, 4, hp);
		std::vector<VMX_HYBRID_BLOCK_HDR> hb[4];
		std::vector<uint32_t> ha[4];
		for (int p2 = 0; p2 < 4; p2++) { hb[p2].resize(hp[p2].totalBlocks); ha[p2].resize(hp[p2].totalAcWords); hp[p2].blocks = hb[p2].data(); hp[p2].acWords = ha[p2].data(); }
		VMX_LoadFrom(cpuDec, cpuStream.data(), cpuLen);
		VMX_DecodeToCompactBlocks(cpuDec, hp, 4);
		for (int p2 = 0; p2 < 4; p2++) {
			uint32_t bx = static_cast<uint32_t>((p2 == 0 || p2 == 3) ? (px / 8) : (px / 16));
			uint32_t by = static_cast<uint32_t>(py / 8);
			auto h = hp[p2].blocks[by * hp[p2].blockCols + bx];
			printf("  plane %d blk(%u,%u): dc=%d maskLo=0x%08x maskHi=0x%08x acOff=%u", p2, bx, by, h.dc, h.maskLo, h.maskHi, h.acWordOffset);
			if (h.maskLo | h.maskHi) {
				auto* ac16 = reinterpret_cast<int16_t*>(hp[p2].acWords + h.acWordOffset);
				printf(" ac[0..3]=%d,%d,%d,%d", ac16[0], ac16[1], ac16[2], ac16[3]);
			}
			printf("\n");
		}
		return false;
	}

	printf("PASS %-28s %dx%d stream=%d B (0 bit diffs, 0 pixel diffs)\n", tc.name, tc.w, tc.h, cpuLen);

	vkDestroyBuffer(dev, stageIn, nullptr); vkFreeMemory(dev, mStageIn, nullptr);
	vkDestroyBuffer(dev, devIn, nullptr); vkFreeMemory(dev, mDevIn, nullptr);
	vkDestroyBuffer(dev, devOut, nullptr); vkFreeMemory(dev, mDevOut, nullptr);
	vkDestroyBuffer(dev, stageOut, nullptr); vkFreeMemory(dev, mStageOut, nullptr);
	VMX_Destroy(cpuEnc); VMX_Destroy(gpuEnc); VMX_Destroy(cpuDec); VMX_Destroy(gpuDec);
	return true;
}

static void* MapBenchmarkStage(VMX_VulkanContext* vk, VkDeviceSize bytes, VkBuffer* buf, VkDeviceMemory* mem)
{
	// Some integrated GPUs expose cached memory only on non-coherent heaps.
	constexpr auto usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	constexpr auto props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	void* mapped = nullptr;
	if ((!VMX_VulkanCreateBuffer(vk, bytes, usage, props | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, buf, mem) &&
	     !VMX_VulkanCreateBuffer(vk, bytes, usage, props, buf, mem)) ||
	    vkMapMemory(VMX_VulkanGetDevice(vk), *mem, 0, bytes, 0, &mapped) != VK_SUCCESS)
	{
		fprintf(stderr, "FAIL: cannot allocate or map benchmark staging buffer\n");
		std::exit(EXIT_FAILURE);
	}
	return mapped;
}

static void BenchRes(VMX_VulkanContext* vk, int w, int h, bool hasAlpha, int threads, int iters)
{
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	std::vector<BYTE> src(imgBytes);
	FillTestFrame(src, w, h, hasAlpha);

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* cpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* cpuDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_SetThreads(cpuEnc, threads);
	VMX_SetThreads(gpuEnc, threads);
	VMX_SetThreads(cpuDec, threads);
	VMX_SetThreads(gpuDec, threads);
	VMX_SetQuality(cpuEnc, 85);
	VMX_SetQuality(gpuEnc, 85);

	VkDevice dev = VMX_VulkanGetDevice(vk);
	VkBuffer devIn = VK_NULL_HANDLE, devOut = VK_NULL_HANDLE, hostStage = VK_NULL_HANDLE;
	VkDeviceMemory mDevIn = VK_NULL_HANDLE, mDevOut = VK_NULL_HANDLE, mHostStage = VK_NULL_HANDLE;
	VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devIn, &mDevIn);
	VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devOut, &mDevOut);
	void* hostPtr = MapBenchmarkStage(vk, imgBytes, &hostStage, &mHostStage);
	memcpy(hostPtr, src.data(), imgBytes);
	VMX_VulkanCopyBufferSync(vk, hostStage, devIn, imgBytes);

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> stream(maxStream), cpuOut(imgBytes);
	int streamLen = 0;

	// Warmup
	for (int i = 0; i < 3; i++)
	{
		VMX_SetQuality(gpuEnc, 85);
		streamLen = VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, (uint32_t)w, hasAlpha, stream.data(), maxStream);
		VMX_VulkanDecodeToDeviceBuffer(vk, gpuDec, stream.data(), streamLen, devOut, (uint32_t)w, hasAlpha);
	}

	auto median = [](std::vector<double> v) {
		std::sort(v.begin(), v.end());
		return v[v.size() / 2];
	};

	std::vector<double> cpuEncOnly, cpuEncWithRb, hybEncTot, hybEncGpu, hybEncCpu;
	std::vector<double> cpuDecOnly, cpuDecWithUp, hybDecTot, hybDecCpu, hybDecGpu;
	size_t compactEncBytes = 0;

	for (int i = 0; i < iters; i++)
	{
		// CPU Encode (with device->host readback)
		VMX_SetQuality(cpuEnc, 85);
		double t0 = NowMs();
		VMX_VulkanCopyBufferSync(vk, devIn, hostStage, imgBytes);
		double t1 = NowMs();
		if (hasAlpha) VMX_EncodeBGRA(cpuEnc, static_cast<BYTE*>(hostPtr), w * 4, 0);
		else          VMX_EncodeBGRX(cpuEnc, static_cast<BYTE*>(hostPtr), w * 4, 0);
		streamLen = VMX_SaveTo(cpuEnc, stream.data(), maxStream);
		double t2 = NowMs();
		cpuEncOnly.push_back(t2 - t1);
		cpuEncWithRb.push_back(t2 - t0);

		// Hybrid Encode
		VMX_SetQuality(gpuEnc, 85);
		VMX_VulkanTiming ht{};
		VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, (uint32_t)w, hasAlpha, stream.data(), maxStream, nullptr, &ht);
		hybEncTot.push_back(ht.totalMs);
		hybEncGpu.push_back(ht.gpuSubmitWaitMs);
		hybEncCpu.push_back(ht.cpuEntropyMs);
		compactEncBytes = ht.compactReadOrWriteBytes;

		// CPU Decode (with staging copy + host->device upload)
		double d0 = NowMs();
		VMX_LoadFrom(cpuDec, stream.data(), streamLen);
		if (hasAlpha) VMX_DecodeBGRA(cpuDec, cpuOut.data(), w * 4);
		else          VMX_DecodeBGRX(cpuDec, cpuOut.data(), w * 4);
		double d1 = NowMs();
		memcpy(hostPtr, cpuOut.data(), imgBytes);
		VMX_VulkanCopyBufferSync(vk, hostStage, devOut, imgBytes);
		double d2 = NowMs();
		cpuDecOnly.push_back(d1 - d0);
		cpuDecWithUp.push_back(d2 - d0);

		// Hybrid Decode
		VMX_VulkanTiming dt{};
		VMX_VulkanDecodeToDeviceBuffer(vk, gpuDec, stream.data(), streamLen, devOut, (uint32_t)w, hasAlpha, &dt);
		hybDecTot.push_back(dt.totalMs);
		hybDecCpu.push_back(dt.cpuEntropyMs);
		hybDecGpu.push_back(dt.gpuSubmitWaitMs);
	}

	double ce = median(cpuEncWithRb), ceOnly = median(cpuEncOnly), he = median(hybEncTot);
	double cd = median(cpuDecWithUp), cdOnly = median(cpuDecOnly), hd = median(hybDecTot);

	printf("\n=== BENCH %dx%d %s T=%d (stream=%.2f MB, raw=%.2f MB, compactEnc=%.2f MB) ===\n",
	       w, h, hasAlpha ? "BGRA" : "BGRX", threads,
	       streamLen / (1024.0 * 1024.0), imgBytes / (1024.0 * 1024.0), compactEncBytes / (1024.0 * 1024.0));
	printf("  ENCODE: CPU(rb+enc)=%.3f ms (cpu=%.3f) | Hybrid=%.3f ms (gpu=%.3f + cpuEnt=%.3f) -> x%.2f total (x%.2f CPU savings)\n",
	       ce, ceOnly, he, median(hybEncGpu), median(hybEncCpu), ce / he, ceOnly / median(hybEncCpu));
	printf("  DECODE: CPU(dec+up)=%.3f ms (cpu=%.3f) | Hybrid=%.3f ms (cpuEnt=%.3f + gpu=%.3f) -> x%.2f total (x%.2f CPU savings)\n",
	       cd, cdOnly, hd, median(hybDecCpu), median(hybDecGpu), cd / hd, cdOnly / median(hybDecCpu));

	vkUnmapMemory(dev, mHostStage);
	vkDestroyBuffer(dev, devIn, nullptr); vkFreeMemory(dev, mDevIn, nullptr);
	vkDestroyBuffer(dev, devOut, nullptr); vkFreeMemory(dev, mDevOut, nullptr);
	vkDestroyBuffer(dev, hostStage, nullptr); vkFreeMemory(dev, mHostStage, nullptr);
	VMX_Destroy(cpuEnc); VMX_Destroy(gpuEnc); VMX_Destroy(cpuDec); VMX_Destroy(gpuDec);
}

struct Nv12CaseSpec {
	const char* name;
	int w, h;
	VMX_PROFILE profile;
	int quality;
	uint32_t stridePadY;
	uint32_t stridePadUV;
	uint32_t extraUvGap;
	bool scalar;
	bool nv21 = false; // chroma pairs stored V,U (Android camera layout)
};

static bool VerifyNV12Case(VMX_VulkanContext* vk, const Nv12CaseSpec& tc)
{
	const uint32_t strideY = static_cast<uint32_t>(tc.w) + tc.stridePadY;
	const uint32_t strideUV = static_cast<uint32_t>(tc.w) + tc.stridePadUV;
	const uint32_t uvOffset = strideY * static_cast<uint32_t>(tc.h) + tc.extraUvGap;
	const size_t totalBytes = static_cast<size_t>(uvOffset) + static_cast<size_t>(strideUV) * static_cast<size_t>(tc.h >> 1);
	const size_t allocBytes = (totalBytes + 3u) & ~size_t(3u);

	std::vector<BYTE> nv12(allocBytes, 0xA5);
	uint32_t rng = 0x13572468u ^ static_cast<uint32_t>(tc.w * 31 + tc.h * 17 + tc.quality);
	auto nextRnd = [&]() -> uint32_t {
		rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
		return rng;
	};
	for (int y = 0; y < tc.h; y++)
	{
		for (int x = 0; x < tc.w; x++)
		{
			uint32_t v = static_cast<uint32_t>((x * 219) / tc.w + 16);
			if (((x >> 4) + (y >> 4)) & 1) v ^= (nextRnd() & 31u);
			nv12[static_cast<size_t>(y) * strideY + x] = static_cast<BYTE>(v & 0xFFu);
		}
	}
	for (int y = 0; y < (tc.h >> 1); y++)
	{
		for (int cx = 0; cx < (tc.w >> 1); cx++)
		{
			size_t o = static_cast<size_t>(uvOffset) + static_cast<size_t>(y) * strideUV + cx * 2u;
			nv12[o + 0] = static_cast<BYTE>(16 + ((cx * 224) / (tc.w >> 1)) ^ (nextRnd() & 15u));
			nv12[o + 1] = static_cast<BYTE>(16 + ((y * 224) / (tc.h >> 1)) ^ (nextRnd() & 15u));
		}
	}

	VMX_SIZE sz = { tc.w, tc.h };
	VMX_INSTANCE* cpuEnc = VMX_Create(sz, tc.profile, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuEnc = VMX_Create(sz, tc.profile, VMX_COLORSPACE_BT709);
	VMX_SetQuality(cpuEnc, tc.quality);
	VMX_SetQuality(gpuEnc, tc.quality);
	if (tc.scalar) { cpuEnc->avx2 = 0; gpuEnc->avx2 = 0; }

	const int maxStream = tc.w * tc.h * 4 + 1024 * 1024;
	std::vector<BYTE> cpuStream(maxStream), gpuStream(maxStream);

	const VMX_ERR cpuErr = tc.nv21
		? VMX_EncodeNV21(cpuEnc, nv12.data(), static_cast<int>(strideY), nv12.data() + uvOffset, static_cast<int>(strideUV), 0)
		: VMX_EncodeNV12(cpuEnc, nv12.data(), static_cast<int>(strideY), nv12.data() + uvOffset, static_cast<int>(strideUV), 0);
	if (cpuErr != VMX_ERR_OK)
	{
		printf("FAIL [%s]: CPU VMX_Encode%s failed\n", tc.name, tc.nv21 ? "NV21" : "NV12");
		return false;
	}
	int cpuLen = VMX_SaveTo(cpuEnc, cpuStream.data(), maxStream);

	VkDevice dev = VMX_VulkanGetDevice(vk);
	VkBuffer hostBuf = VK_NULL_HANDLE, devBuf = VK_NULL_HANDLE;
	VkDeviceMemory hostMem = VK_NULL_HANDLE, devMem = VK_NULL_HANDLE;
	VMX_VulkanCreateBuffer(vk, allocBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &hostBuf, &hostMem);
	VMX_VulkanCreateBuffer(vk, allocBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBuf, &devMem);
	void* p = nullptr;
	vkMapMemory(dev, hostMem, 0, allocBytes, 0, &p);
	memcpy(p, nv12.data(), allocBytes);
	vkUnmapMemory(dev, hostMem);
	VMX_VulkanCopyBufferSync(vk, hostBuf, devBuf, allocBytes);

	VMX_VulkanTiming et{};
	int gpuLen = tc.nv21
		? VMX_VulkanEncodeNV21FromDeviceBuffer(vk, gpuEnc, devBuf, strideY, strideUV, uvOffset, gpuStream.data(), maxStream, &et)
		: VMX_VulkanEncodeNV12FromDeviceBuffer(vk, gpuEnc, devBuf, strideY, strideUV, uvOffset, gpuStream.data(), maxStream, &et);

	bool ok = true;
	if (et.gpuEntropy != VMX_VulkanGetGpuEntropy(vk))
	{
		printf("FAIL [%s]: entropy ran on the %s\n", tc.name, et.gpuEntropy ? "GPU" : "CPU");
		ok = false;
	}
	if (gpuLen != cpuLen || gpuLen <= 0 || memcmp(cpuStream.data(), gpuStream.data(), cpuLen) != 0)
	{
		int firstDiff = -1;
		int minLen = (cpuLen < gpuLen) ? cpuLen : gpuLen;
		for (int i = 0; i < minLen; i++)
			if (cpuStream[i] != gpuStream[i]) { firstDiff = i; break; }
		printf("FAIL [%s]: NV12 BITSTREAM MISMATCH! cpuLen=%d gpuLen=%d firstDiff=%d\n",
			tc.name, cpuLen, gpuLen, firstDiff);
		ok = false;
	}
	else
	{
		printf("PASS %-32s %dx%d stream=%d B (0 bit diffs, %s)\n", tc.name, tc.w, tc.h, cpuLen, tc.nv21 ? "NV21" : "NV12");
	}

	if (VMX_VulkanGetGpuEntropy(vk))
	{
		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, gpuEnc, false, 2, true);
		if (!ring) ok = false;
		else
		{
			// A small chroma offset must not hide a luma plane that exceeds the mapped slot.
			if (VMX_VulkanEncodeRingSubmitNV12Host(ring, gpuEnc, 0, nullptr, UINT32_MAX, strideUV, uvOffset, tc.nv21))
			{
				printf("FAIL [%s]: accepted invalid mapped luma stride\n", tc.name);
				ok = false;
			}
			// Keep device and copied inputs in flight together, then reuse slot 0 for mapped input.
			auto checkSlot = [&](int slot, const char* mode) {
				VMX_VulkanTiming timing{};
				int len = VMX_VulkanEncodeRingWait(ring, gpuEnc, slot, gpuStream.data(), maxStream, nullptr, &timing);
				if (len != cpuLen || len <= 0 || memcmp(cpuStream.data(), gpuStream.data(), len) != 0 || !timing.gpuEntropy)
				{
					printf("FAIL [%s]: NV ring %s len=%d expected=%d\n", tc.name, mode, len, cpuLen);
					ok = false;
				}
			};
			// SaveTo adjusts quality after each frame. Match the single-frame reference.
			VMX_SetQuality(gpuEnc, tc.quality);
			bool device = VMX_VulkanEncodeRingSubmitNV12DeviceBuffer(ring, gpuEnc, 0, devBuf, strideY, strideUV, uvOffset, tc.nv21);
			bool copied = VMX_VulkanEncodeRingSubmitNV12Host(ring, gpuEnc, 1, nv12.data(), strideY, strideUV, uvOffset, tc.nv21);
			if (device) checkSlot(0, "device");
			if (copied) checkSlot(1, "copied");
			VMX_SetQuality(gpuEnc, tc.quality);
			BYTE* mapped = VMX_VulkanEncodeRingMapHostInput(ring, 0);
			bool fits = mapped && allocBytes <= static_cast<size_t>(tc.w) * tc.h * 4u;
			if (fits) memcpy(mapped, nv12.data(), allocBytes);
			bool direct = fits && VMX_VulkanEncodeRingSubmitNV12Host(ring, gpuEnc, 0, nullptr, strideY, strideUV, uvOffset, tc.nv21);
			if (direct) checkSlot(0, "mapped");
			if (!device || !copied || !direct)
			{
				printf("FAIL [%s]: NV ring submit device=%d copied=%d mapped=%d\n", tc.name, device, copied, direct);
				ok = false;
			}
			VMX_VulkanDestroyEncodeRing(ring);
		}
	}
	vkDestroyBuffer(dev, hostBuf, nullptr); vkFreeMemory(dev, hostMem, nullptr);
	vkDestroyBuffer(dev, devBuf, nullptr); vkFreeMemory(dev, devMem, nullptr);
	VMX_Destroy(cpuEnc); VMX_Destroy(gpuEnc);
	return ok;
}

static bool VerifyEncodeRing(VMX_VulkanContext* vk)
{
	if (!VMX_VulkanGetGpuEntropy(vk))
	{
		printf("SKIP [encode_ring]: GPU entropy not supported on this device\n");
		return true;
	}

	auto runSingleRingCase = [&](const char* name, int w, int h, bool hasAlpha, Pattern pattern,
	                             int depth, bool hostStaging, bool zeroCopy, uint32_t stridePadBytes) -> bool {
		const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
		const int numFrames = depth + 4;
		std::vector<std::vector<BYTE>> frames(4);
		std::vector<std::vector<BYTE>> refs(4);

		VMX_INSTANCE* refVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_INSTANCE* ringVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		if (!refVmx || !ringVmx) return false;
		const int maxStream = static_cast<int>(imgBytes) + (1 << 20);
		std::vector<BYTE> tmpOut(maxStream);

		for (int f = 0; f < 4; f++)
		{
			FillTestFrame(frames[f], w, h, hasAlpha && (f != 2), pattern);
			// Perturb a few pixels per frame index so every rotating frame is distinct
			for (int k = 0; k < 16 && k * 128 < static_cast<int>(imgBytes); k++)
				frames[f][static_cast<size_t>(k) * 128u] ^= static_cast<BYTE>((f + 1) * 37);
			VMX_SetQuality(refVmx, 85);
			VMX_ERR err = hasAlpha
				? VMX_EncodeBGRA(refVmx, frames[f].data(), w * 4, 0)
				: VMX_EncodeBGRX(refVmx, frames[f].data(), w * 4, 0);
			if (err != VMX_ERR_OK) return false;
			int len = VMX_SaveTo(refVmx, tmpOut.data(), maxStream);
			refs[f].assign(tmpOut.data(), tmpOut.data() + len);
		}

		VMX_SetQuality(ringVmx, 85);
		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, ringVmx, hasAlpha, depth, hostStaging);
		if (!ring || VMX_VulkanEncodeRingDepth(ring) != depth)
		{
			printf("FAIL [%s]: VMX_VulkanCreateEncodeRing failed\n", name);
			VMX_VulkanDestroyEncodeRing(ring);
			VMX_Destroy(refVmx); VMX_Destroy(ringVmx);
			return false;
		}

		// Optional device buffers for GPU-resident path
		VkDevice dev = VMX_VulkanGetDevice(vk);
		std::vector<VkBuffer> devBufs(4, VK_NULL_HANDLE);
		std::vector<VkDeviceMemory> devMems(4, VK_NULL_HANDLE);
		if (!hostStaging)
		{
			VkBuffer stageBuf = VK_NULL_HANDLE;
			VkDeviceMemory stageMem = VK_NULL_HANDLE;
			VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			                       &stageBuf, &stageMem);
			void* sp = nullptr;
			vkMapMemory(dev, stageMem, 0, imgBytes, 0, &sp);
			for (int f = 0; f < 4; f++)
			{
				VMX_VulkanCreateBuffer(vk, imgBytes,
				                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBufs[f], &devMems[f]);
				memcpy(sp, frames[f].data(), imgBytes);
				VMX_VulkanCopyBufferSync(vk, stageBuf, devBufs[f], imgBytes);
			}
			vkUnmapMemory(dev, stageMem);
			vkDestroyBuffer(dev, stageBuf, nullptr);
			vkFreeMemory(dev, stageMem, nullptr);
		}

		// Padded host copies when stridePadBytes > 0
		const uint32_t rowBytes = static_cast<uint32_t>(w) * 4u;
		const uint32_t paddedStride = rowBytes + stridePadBytes;
		std::vector<std::vector<BYTE>> paddedFrames;
		if (hostStaging && stridePadBytes > 0)
		{
			paddedFrames.resize(4);
			for (int f = 0; f < 4; f++)
			{
				paddedFrames[f].assign(static_cast<size_t>(paddedStride) * h, 0xCC);
				for (int y = 0; y < h; y++)
					memcpy(paddedFrames[f].data() + static_cast<size_t>(y) * paddedStride,
					       frames[f].data() + static_cast<size_t>(y) * rowBytes, rowBytes);
			}
		}

		bool ok = true;
		std::vector<int> slotFrame(depth, -1);
		std::vector<BYTE> outBuf(maxStream);
		auto checkWait = [&](int slot) {
			if (slotFrame[slot] < 0) return;
			bool nonOpaque = false;
			VMX_VulkanTiming tm{};
			int len = VMX_VulkanEncodeRingWait(ring, ringVmx, slot, outBuf.data(), maxStream, &nonOpaque, &tm);
			const int f = slotFrame[slot];
			slotFrame[slot] = -1;
			if (len != static_cast<int>(refs[f].size()) || memcmp(outBuf.data(), refs[f].data(), len) != 0)
			{
				printf("FAIL [%s]: slot=%d frame=%d bitstream mismatch (got=%d exp=%zu)\n", name, slot, f, len, refs[f].size());
				ok = false;
			}
			if (!tm.gpuEntropy)
			{
				printf("FAIL [%s]: slot=%d expected gpuEntropy=true\n", name, slot);
				ok = false;
			}
			if (hasAlpha)
			{
				const bool expNonOpaque = (f != 2);
				if (nonOpaque != expNonOpaque)
				{
					printf("FAIL [%s]: slot=%d nonOpaque=%d expected=%d\n", name, slot, nonOpaque ? 1 : 0, expNonOpaque ? 1 : 0);
					ok = false;
				}
			}
		};

		for (int i = 0; i < numFrames && ok; i++)
		{
			const int slot = i % depth;
			checkWait(slot);
			const int f = i & 3;
			VMX_SetQuality(ringVmx, 85);
			bool sub = false;
			if (!hostStaging)
			{
				sub = VMX_VulkanEncodeRingSubmitDeviceBuffer(ring, ringVmx, slot, devBufs[f], static_cast<uint32_t>(w));
			}
			else if (zeroCopy)
			{
				BYTE* mapped = VMX_VulkanEncodeRingMapHostInput(ring, slot);
				if (!mapped) { printf("FAIL [%s]: MapHostInput returned null\n", name); ok = false; break; }
				memcpy(mapped, frames[f].data(), imgBytes);
				sub = VMX_VulkanEncodeRingSubmitHost(ring, ringVmx, slot, nullptr, 0);
			}
			else if (stridePadBytes > 0)
			{
				sub = VMX_VulkanEncodeRingSubmitHost(ring, ringVmx, slot, paddedFrames[f].data(), paddedStride);
			}
			else
			{
				sub = VMX_VulkanEncodeRingSubmitHost(ring, ringVmx, slot, frames[f].data(), 0);
			}
			if (!sub) { printf("FAIL [%s]: submit failed at i=%d\n", name, i); ok = false; break; }
			slotFrame[slot] = f;
		}
		for (int i = 0; i < depth; i++) checkWait((numFrames + i) % depth);

		VMX_VulkanDestroyEncodeRing(ring);
		for (int f = 0; f < 4; f++)
		{
			if (devBufs[f]) vkDestroyBuffer(dev, devBufs[f], nullptr);
			if (devMems[f]) vkFreeMemory(dev, devMems[f], nullptr);
		}
		VMX_Destroy(refVmx);
		VMX_Destroy(ringVmx);
		if (ok) printf("PASS %-32s %dx%d depth=%d (%d frames, 0 bit diffs)\n", name, w, h, depth, numFrames);
		return ok;
	};

	if (!runSingleRingCase("Ring_GPU_1080p_BGRA_d3",    1920, 1080, true,  Pattern::Mixed, 3, false, false, 0)) return false;
	if (!runSingleRingCase("Ring_GPU_4096_ZeroRun_d2",  4096,  128, true,  Pattern::Flat,  2, false, false, 0)) return false;
	if (!runSingleRingCase("Ring_Host_1080p_BGRX_d3",   1920, 1080, false, Pattern::Mixed, 3, true,  false, 0)) return false;
	if (!runSingleRingCase("Ring_Host_Padded_1080p_d3", 1920, 1080, true,  Pattern::Mixed, 3, true,  false, 64)) return false;
	if (!runSingleRingCase("Ring_Host_ZeroCopy_d3",     1920, 1080, true,  Pattern::Mixed, 3, true,  true,  0)) return false;

	// Adaptive quality sync test: submit 6 frames without resetting VMX_SetQuality and verify every frame decodes cleanly
	{
		const int w = 1280, h = 720, depth = 3;
		std::vector<BYTE> src;
		FillTestFrame(src, w, h, true, Pattern::Mixed);
		VMX_INSTANCE* enc = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_INSTANCE* dec = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, true, depth, true);
		if (!ring) { VMX_Destroy(enc); VMX_Destroy(dec); return false; }

		std::vector<BYTE> out(static_cast<size_t>(w) * h * 4u + (1 << 20));
		std::vector<BYTE> decBgra(static_cast<size_t>(w) * h * 4u);
		std::vector<int> slotSubmittedQ(depth, -1);
		bool ok = true;
		auto verifyAdaptiveWait = [&](int slot) {
			if (slotSubmittedQ[slot] < 0) return;
			const int expectedQ = slotSubmittedQ[slot];
			slotSubmittedQ[slot] = -1;
			int len = VMX_VulkanEncodeRingWait(ring, enc, slot, out.data(), static_cast<int>(out.size()));
			if (len <= 0 || VMX_LoadFrom(dec, out.data(), len) != VMX_ERR_OK)
			{
				printf("FAIL [Ring_AdaptiveQuality]: invalid bitstream len=%d\n", len);
				ok = false;
				return;
			}
			if (VMX_GetQuality(dec) != expectedQ)
			{
				printf("FAIL [Ring_AdaptiveQuality]: header Q=%d != submitted Q=%d\n", VMX_GetQuality(dec), expectedQ);
				ok = false;
				return;
			}
			if (VMX_DecodeBGRA(dec, decBgra.data(), w * 4) != VMX_ERR_OK)
			{
				printf("FAIL [Ring_AdaptiveQuality]: VMX_DecodeBGRA failed\n");
				ok = false;
			}
		};
		for (int i = 0; i < 6 && ok; i++)
		{
			const int slot = i % depth;
			verifyAdaptiveWait(slot);
			slotSubmittedQ[slot] = VMX_GetQuality(enc);
			if (!VMX_VulkanEncodeRingSubmitHost(ring, enc, slot, src.data(), 0)) { ok = false; break; }
		}
		for (int i = 0; i < depth; i++) verifyAdaptiveWait((6 + i) % depth);
		VMX_VulkanDestroyEncodeRing(ring);
		VMX_Destroy(enc); VMX_Destroy(dec);
		if (!ok) return false;
		printf("PASS %-32s %dx%d depth=%d (6 adaptive frames decoded cleanly)\n", "Ring_AdaptiveQuality_d3", w, h, depth);
	}

	// A stream carries the quality and DC shift its frame was submitted with, and the settings the caller
	// has on the instance are left as they were by VMX_VulkanEncodeRingWait.
	{
		const int w = 1280, h = 720;
		const int kMinQuality = 10;
		std::vector<BYTE> src;
		FillTestFrame(src, w, h, true, Pattern::Mixed);
		const int maxStream = w * h * 4 + (1 << 20);

		// Every instance here gets the same explicit settings, so a stream can be compared with the CPU codec's.
		auto makeInstance = [&](int quality, int shift, int frameMin, int frameMax) {
			VMX_INSTANCE* inst = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
			VMX_SetEncodingParameters(inst, frameMin, frameMax, kMinQuality, shift);
			VMX_SetQuality(inst, quality);
			return inst;
		};
		auto setShift = [&](VMX_INSTANCE* inst, int shift) {
			int fMin = 0, fMax = 0, minQ = 0, oldShift = 0;
			VMX_GetEncodingParameters(inst, &fMin, &fMax, &minQ, &oldShift);
			VMX_SetEncodingParameters(inst, fMin, fMax, minQ, shift);
		};
		auto getShift = [&](VMX_INSTANCE* inst) {
			int fMin = 0, fMax = 0, minQ = 0, shift = 0;
			VMX_GetEncodingParameters(inst, &fMin, &fMax, &minQ, &shift);
			return shift;
		};
		// The CPU codec's stream and resulting quality for the same frame; frameMin/frameMax 0 means no rate control.
		auto cpuRef = [&](int quality, int shift, int frameMin, int frameMax, int* qualityAfter) {
			VMX_INSTANCE* ref = makeInstance(quality, shift, frameMin, frameMax);
			VMX_EncodeBGRA(ref, src.data(), w * 4, 0);
			std::vector<BYTE> out(maxStream);
			const int len = VMX_SaveTo(ref, out.data(), maxStream);
			out.resize(len > 0 ? len : 0);
			if (qualityAfter) *qualityAfter = VMX_GetQuality(ref);
			VMX_Destroy(ref);
			return out;
		};
		std::vector<BYTE> out(maxStream);
		bool ok = true;
		auto expectStream = [&](const char* what, int len, const std::vector<BYTE>& ref) {
			if (len != static_cast<int>(ref.size()) || memcmp(out.data(), ref.data(), ref.size()) != 0)
			{
				printf("FAIL [Ring_Params]: %s: stream differs from the CPU codec (got=%d exp=%zu)\n", what, len, ref.size());
				ok = false;
			}
		};

		// 1. DC shift changed on the instance between two submits to the same slot, quality unchanged.
		{
			VMX_INSTANCE* enc = makeInstance(85, 0, 0, 0);
			VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, true, 1, true);
			if (!ring) { VMX_Destroy(enc); return false; }
			for (int shift : { 0, 2, 0 })
			{
				setShift(enc, shift);
				VMX_SetQuality(enc, 85);
				if (!VMX_VulkanEncodeRingSubmitHost(ring, enc, 0, src.data(), 0)) { ok = false; break; }
				const int len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream);
				expectStream("DC shift change between submits", len, cpuRef(85, shift, 0, 0, nullptr));
			}
			VMX_VulkanDestroyEncodeRing(ring);
			VMX_Destroy(enc);
		}

		// 2. DC shift and quality changed on the instance after the submit and before the Wait.
		{
			VMX_INSTANCE* enc = makeInstance(85, 2, 0, 0);
			VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, true, 2, true);
			if (!ring) { VMX_Destroy(enc); return false; }
			if (!VMX_VulkanEncodeRingSubmitHost(ring, enc, 0, src.data(), 0)) ok = false;
			setShift(enc, 0);
			VMX_SetQuality(enc, 60);
			const int callerQ = VMX_GetQuality(enc);
			const int len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream);
			expectStream("settings changed between submit and Wait", len, cpuRef(85, 2, 0, 0, nullptr));
			if (getShift(enc) != 0 || VMX_GetQuality(enc) != callerQ)
			{
				printf("FAIL [Ring_Params]: Wait changed the caller's settings (shift=%d quality=%d, expected 0 and %d)\n",
				       getShift(enc), VMX_GetQuality(enc), callerQ);
				ok = false;
			}
			VMX_VulkanDestroyEncodeRing(ring);
			VMX_Destroy(enc);
		}

		// 3. The caller lowers the quality while frames are in flight: later Waits keep that quality, and
		//    each frame still carries the quality it was submitted with.
		{
			VMX_INSTANCE* enc = makeInstance(85, 0, 0, 0);
			VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, true, 3, true);
			if (!ring) { VMX_Destroy(enc); return false; }
			if (!VMX_VulkanEncodeRingSubmitHost(ring, enc, 0, src.data(), 0)) ok = false;
			if (!VMX_VulkanEncodeRingSubmitHost(ring, enc, 1, src.data(), 0)) ok = false;
			int len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream);
			expectStream("slot 0 at quality 85", len, cpuRef(85, 0, 0, 0, nullptr));
			VMX_SetQuality(enc, 50);
			const int loweredQ = VMX_GetQuality(enc);
			if (!VMX_VulkanEncodeRingSubmitHost(ring, enc, 2, src.data(), 0)) ok = false;
			len = VMX_VulkanEncodeRingWait(ring, enc, 1, out.data(), maxStream);
			expectStream("slot 1 at quality 85", len, cpuRef(85, 0, 0, 0, nullptr));
			if (VMX_GetQuality(enc) != loweredQ)
			{
				printf("FAIL [Ring_Params]: Wait reset the caller's quality to %d, expected %d\n", VMX_GetQuality(enc), loweredQ);
				ok = false;
			}
			len = VMX_VulkanEncodeRingWait(ring, enc, 2, out.data(), maxStream);
			expectStream("slot 2 at the lowered quality", len, cpuRef(loweredQ, 0, 0, 0, nullptr));
			VMX_VulkanDestroyEncodeRing(ring);
			VMX_Destroy(enc);
		}

		// 4. Rate control follows the caller's quality, not the quality of the frame that just finished.
		{
			const int frameMin = 1, frameMax = 2; // every frame is above the target range
			VMX_INSTANCE* enc = makeInstance(85, 0, frameMin, frameMax);
			VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, true, 2, true);
			if (!ring) { VMX_Destroy(enc); return false; }
			if (!VMX_VulkanEncodeRingSubmitHost(ring, enc, 0, src.data(), 0)) ok = false;
			VMX_SetQuality(enc, 50);
			const int callerQ = VMX_GetQuality(enc);
			int expectedQ = 0;
			cpuRef(callerQ, 0, frameMin, frameMax, &expectedQ);
			const int len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream);
			expectStream("rate control frame", len, cpuRef(85, 0, frameMin, frameMax, nullptr));
			if (VMX_GetQuality(enc) != expectedQ)
			{
				printf("FAIL [Ring_Params]: quality after Wait is %d, expected %d (the step from the caller's %d)\n",
				       VMX_GetQuality(enc), expectedQ, callerQ);
				ok = false;
			}
			VMX_VulkanDestroyEncodeRing(ring);
			VMX_Destroy(enc);
		}

		if (!ok) return false;
		printf("PASS %-32s %dx%d (DC shift, quality and rate control follow the submit)\n", "Ring_Params", w, h);
	}

	// Multi-thread concurrent rings sharing one VMX_VulkanContext
	{
		const int w = 1280, h = 720, nThreads = 4, depth = 2, framesPerThread = 12;
		const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
		std::vector<BYTE> src;
		FillTestFrame(src, w, h, true, Pattern::Mixed);

		VMX_INSTANCE* refVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetQuality(refVmx, 85);
		VMX_EncodeBGRA(refVmx, src.data(), w * 4, 0);
		std::vector<BYTE> refStream(imgBytes + (1 << 20));
		int refLen = VMX_SaveTo(refVmx, refStream.data(), static_cast<int>(refStream.size()));
		refStream.resize(refLen);
		VMX_Destroy(refVmx);

		std::atomic<bool> allOk{ true };
		std::vector<std::thread> workers;
		for (int t = 0; t < nThreads; t++)
		{
			workers.emplace_back([&, t]() {
				VMX_INSTANCE* vmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
				VMX_SetThreads(vmx, 1);
				VMX_SetQuality(vmx, 85);
				VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, vmx, true, depth, true);
				if (!ring) { allOk.store(false); VMX_Destroy(vmx); return; }
				std::vector<BYTE> out(imgBytes + (1 << 20));
				std::vector<bool> active(depth, false);
				for (int i = 0; i < framesPerThread; i++)
				{
					const int slot = i % depth;
					if (active[slot])
					{
						int len = VMX_VulkanEncodeRingWait(ring, vmx, slot, out.data(), static_cast<int>(out.size()));
						active[slot] = false;
						if (len != refLen || memcmp(out.data(), refStream.data(), refLen) != 0) allOk.store(false);
					}
					VMX_SetQuality(vmx, 85);
					if (!VMX_VulkanEncodeRingSubmitHost(ring, vmx, slot, src.data(), 0)) { allOk.store(false); break; }
					active[slot] = true;
				}
				for (int i = 0; i < depth; i++)
				{
					const int slot = (framesPerThread + i) % depth;
					if (active[slot])
					{
						int len = VMX_VulkanEncodeRingWait(ring, vmx, slot, out.data(), static_cast<int>(out.size()));
						if (len != refLen || memcmp(out.data(), refStream.data(), refLen) != 0) allOk.store(false);
					}
				}
				VMX_VulkanDestroyEncodeRing(ring);
				VMX_Destroy(vmx);
			});
		}
		for (auto& th : workers) th.join();
		if (!allOk.load())
		{
			printf("FAIL [Ring_MultiThread_4x]: concurrent ring mismatch or failure\n");
			return false;
		}
		printf("PASS %-32s %dx%d %d threads x %d frames (0 bit diffs)\n",
		       "Ring_MultiThread_4x", w, h, nThreads, framesPerThread);
	}
	return true;
}

enum class P216Pattern {
	AllZero,
	AllMax,
	Checkerboard,
	Gradient,
	FullNoise,
	MixedAlpha,
};

static void FillP216Frame(std::vector<BYTE>& buf, int w, int h, bool hasAlpha, uint32_t strideBytes,
                          P216Pattern pat, uint32_t seed = 1)
{
	const size_t planeBytes = static_cast<size_t>(strideBytes) * static_cast<size_t>(h);
	const size_t totalBytes = planeBytes * (hasAlpha ? 3u : 2u);
	buf.assign(totalBytes, 0x5A);

	uint32_t rng = 0x9E3779B9u ^ (seed * 2654435761u) ^ static_cast<uint32_t>(w * 31 + h * 17);
	auto nextRnd = [&]() -> uint32_t {
		rng = rng * 1664525u + 1013904223u;
		return rng;
	};
	auto put16 = [&](size_t off, uint16_t v) {
		buf[off + 0] = static_cast<BYTE>(v & 0xFFu);
		buf[off + 1] = static_cast<BYTE>((v >> 8) & 0xFFu);
	};

	for (int y = 0; y < h; y++)
	{
		const size_t yRow = static_cast<size_t>(y) * strideBytes;
		const size_t uvRow = planeBytes + static_cast<size_t>(y) * strideBytes;
		const size_t aRow = planeBytes * 2u + static_cast<size_t>(y) * strideBytes;
		for (int x = 0; x < w; x++)
		{
			uint16_t y10 = 0, a10 = 1023;
			uint32_t lowJunk = nextRnd() & 63u; // exercise >> 6 ignoring bottom 6 bits
			if (pat == P216Pattern::AllZero)
			{
				y10 = 0; a10 = 0; lowJunk = 0;
			}
			else if (pat == P216Pattern::AllMax)
			{
				y10 = 1023; a10 = 1023; lowJunk = 0;
			}
			else if (pat == P216Pattern::Checkerboard)
			{
				bool hi = ((x ^ y) & 1) != 0;
				y10 = hi ? 1023 : 0;
				a10 = hi ? 0 : 1023;
				lowJunk = 0;
			}
			else if (pat == P216Pattern::Gradient)
			{
				y10 = static_cast<uint16_t>(((x + y) * 1023) / (w + h));
				a10 = static_cast<uint16_t>((x * 1023) / w);
			}
			else if (pat == P216Pattern::FullNoise)
			{
				y10 = static_cast<uint16_t>(nextRnd() >> 22);
				a10 = static_cast<uint16_t>(nextRnd() >> 22);
			}
			else // MixedAlpha
			{
				if (y < h / 4)
				{
					int bar = (x * 8) / w;
					y10 = static_cast<uint16_t>((bar & 1) ? 940 : 64);
					a10 = 1023;
				}
				else if (y < h / 2)
				{
					y10 = static_cast<uint16_t>((x * 1023) / w);
					a10 = static_cast<uint16_t>((y * 1023) / h);
				}
				else
				{
					y10 = static_cast<uint16_t>(nextRnd() >> 22);
					a10 = static_cast<uint16_t>(512 + ((nextRnd() >> 23) & 511u));
				}
			}
			put16(yRow + static_cast<size_t>(x) * 2u, static_cast<uint16_t>((y10 << 6) | lowJunk));
			if (hasAlpha)
				put16(aRow + static_cast<size_t>(x) * 2u, static_cast<uint16_t>((a10 << 6) | (nextRnd() & 63u)));
		}
		for (int cx = 0; cx < (w >> 1); cx++)
		{
			uint16_t u10 = 512, v10 = 512;
			uint32_t lj = nextRnd() & 63u;
			if (pat == P216Pattern::AllZero) { u10 = 0; v10 = 0; lj = 0; }
			else if (pat == P216Pattern::AllMax) { u10 = 1023; v10 = 1023; lj = 0; }
			else if (pat == P216Pattern::Checkerboard)
			{
				bool hi = ((cx ^ y) & 1) != 0;
				u10 = hi ? 1023 : 0;
				v10 = hi ? 0 : 1023;
				lj = 0;
			}
			else if (pat == P216Pattern::Gradient)
			{
				u10 = static_cast<uint16_t>((cx * 1023) / (w >> 1));
				v10 = static_cast<uint16_t>((y * 1023) / h);
			}
			else if (pat == P216Pattern::FullNoise)
			{
				u10 = static_cast<uint16_t>(nextRnd() >> 22);
				v10 = static_cast<uint16_t>(nextRnd() >> 22);
			}
			else
			{
				u10 = static_cast<uint16_t>(64 + ((cx * 896) / (w >> 1)));
				v10 = static_cast<uint16_t>(64 + ((y * 896) / h));
				if (y >= h / 2) { u10 ^= static_cast<uint16_t>(nextRnd() >> 25); v10 ^= static_cast<uint16_t>(nextRnd() >> 25); }
			}
			put16(uvRow + static_cast<size_t>(cx) * 4u + 0u, static_cast<uint16_t>((u10 << 6) | lj));
			put16(uvRow + static_cast<size_t>(cx) * 4u + 2u, static_cast<uint16_t>((v10 << 6) | (nextRnd() & 63u)));
		}
	}
}

struct P216CaseSpec {
	const char* name;
	int w, h;
	VMX_PROFILE profile;
	bool hasAlpha;
	int quality;
	int dcShift; // -1 = profile default
	uint32_t stridePadBytes;
	P216Pattern pat;
	bool scalar = false;
};

static bool VerifyP216Case(VMX_VulkanContext* vk, const P216CaseSpec& tc)
{
	const uint32_t strideBytes = static_cast<uint32_t>(tc.w) * 2u + tc.stridePadBytes;
	std::vector<BYTE> src;
	FillP216Frame(src, tc.w, tc.h, tc.hasAlpha, strideBytes, tc.pat);
	const size_t allocBytes = (src.size() + 3u) & ~size_t(3u);
	src.resize(allocBytes, 0);

	VMX_INSTANCE* cpuEnc = VMX_Create({ tc.w, tc.h }, tc.profile, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuEnc = VMX_Create({ tc.w, tc.h }, tc.profile, VMX_COLORSPACE_BT709);
	if (tc.dcShift >= 0)
	{
		int fmin = 0, fmax = 0, minq = 0, curShift = 0;
		VMX_GetEncodingParameters(cpuEnc, &fmin, &fmax, &minq, &curShift);
		VMX_SetEncodingParameters(cpuEnc, fmin, fmax, minq, tc.dcShift);
		VMX_SetEncodingParameters(gpuEnc, fmin, fmax, minq, tc.dcShift);
	}
	VMX_SetQuality(cpuEnc, tc.quality);
	VMX_SetQuality(gpuEnc, tc.quality);
	if (tc.scalar) { cpuEnc->avx2 = 0; gpuEnc->avx2 = 0; }

	const int maxStream = static_cast<int>(src.size()) + (2 << 20);
	std::vector<BYTE> cpuStream(maxStream), gpuStream(maxStream);

	const VMX_ERR cpuErr = tc.hasAlpha
		? VMX_EncodePA16(cpuEnc, src.data(), static_cast<int>(strideBytes), 0)
		: VMX_EncodeP216(cpuEnc, src.data(), static_cast<int>(strideBytes), 0);
	if (cpuErr != VMX_ERR_OK)
	{
		printf("FAIL [%s]: CPU VMX_Encode%s failed\n", tc.name, tc.hasAlpha ? "PA16" : "P216");
		VMX_Destroy(cpuEnc); VMX_Destroy(gpuEnc);
		return false;
	}
	const int cpuLen = VMX_SaveTo(cpuEnc, cpuStream.data(), maxStream);

	VkDevice dev = VMX_VulkanGetDevice(vk);
	VkBuffer hostBuf = VK_NULL_HANDLE, devBuf = VK_NULL_HANDLE;
	VkDeviceMemory hostMem = VK_NULL_HANDLE, devMem = VK_NULL_HANDLE;
	VMX_VulkanCreateBuffer(vk, allocBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &hostBuf, &hostMem);
	VMX_VulkanCreateBuffer(vk, allocBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBuf, &devMem);
	void* p = nullptr;
	vkMapMemory(dev, hostMem, 0, allocBytes, 0, &p);
	memcpy(p, src.data(), allocBytes);
	vkUnmapMemory(dev, hostMem);
	VMX_VulkanCopyBufferSync(vk, hostBuf, devBuf, allocBytes);

	VMX_VulkanTiming et{};
	bool nonOpaque = false;
	const int gpuLen = tc.hasAlpha
		? VMX_VulkanEncodePA16FromDeviceBuffer(vk, gpuEnc, devBuf, strideBytes, gpuStream.data(), maxStream, &nonOpaque, &et)
		: VMX_VulkanEncodeP216FromDeviceBuffer(vk, gpuEnc, devBuf, strideBytes, gpuStream.data(), maxStream, &et);

	bool ok = true;
	if (et.gpuEntropy != VMX_VulkanGetGpuEntropy(vk))
	{
		printf("FAIL [%s]: entropy ran on the %s\n", tc.name, et.gpuEntropy ? "GPU" : "CPU");
		ok = false;
	}
	if (tc.hasAlpha && (tc.pat == P216Pattern::AllMax) && nonOpaque)
	{
		printf("FAIL [%s]: expected nonOpaque=false for AllMax PA16\n", tc.name);
		ok = false;
	}
	if (tc.hasAlpha && (tc.pat == P216Pattern::AllZero || tc.pat == P216Pattern::Checkerboard) && !nonOpaque)
	{
		printf("FAIL [%s]: expected nonOpaque=true\n", tc.name);
		ok = false;
	}
	if (gpuLen != cpuLen || gpuLen <= 0 || memcmp(cpuStream.data(), gpuStream.data(), cpuLen) != 0)
	{
		int firstDiff = -1;
		int minLen = (cpuLen < gpuLen) ? cpuLen : gpuLen;
		for (int i = 0; i < minLen; i++)
			if (cpuStream[i] != gpuStream[i]) { firstDiff = i; break; }
		printf("FAIL [%s]: %s ENCODE BITSTREAM MISMATCH! cpuLen=%d gpuLen=%d firstDiff=%d\n",
			tc.name, tc.hasAlpha ? "PA16" : "P216", cpuLen, gpuLen, firstDiff);
		ok = false;
	}

	// Verify 10-bit P216/PA16 Decode bit-exactness against CPU VMX_DecodeP216/VMX_DecodePA16
	if (ok)
	{
		VMX_INSTANCE* cpuDec = VMX_Create({ tc.w, tc.h }, tc.profile, VMX_COLORSPACE_BT709);
		VMX_INSTANCE* gpuDec = VMX_Create({ tc.w, tc.h }, tc.profile, VMX_COLORSPACE_BT709);
		if (tc.scalar) { cpuDec->avx2 = 0; gpuDec->avx2 = 0; }

		std::vector<BYTE> cpuDst(allocBytes, 0xA5);
		std::vector<BYTE> gpuDst(allocBytes, 0xA5);

		VMX_ERR dErr = VMX_LoadFrom(cpuDec, cpuStream.data(), cpuLen);
		if (dErr == VMX_ERR_OK)
			dErr = tc.hasAlpha
				? VMX_DecodePA16(cpuDec, cpuDst.data(), static_cast<int>(strideBytes))
				: VMX_DecodeP216(cpuDec, cpuDst.data(), static_cast<int>(strideBytes));

		VkBuffer dstHostBuf = VK_NULL_HANDLE, dstDevBuf = VK_NULL_HANDLE;
		VkDeviceMemory dstHostMem = VK_NULL_HANDLE, dstDevMem = VK_NULL_HANDLE;
		VMX_VulkanCreateBuffer(vk, allocBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &dstHostBuf, &dstHostMem);
		VMX_VulkanCreateBuffer(vk, allocBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dstDevBuf, &dstDevMem);
		void* dp = nullptr;
		vkMapMemory(dev, dstHostMem, 0, allocBytes, 0, &dp);
		memset(dp, 0xA5, allocBytes);
		VMX_VulkanCopyBufferSync(vk, dstHostBuf, dstDevBuf, allocBytes);

		VMX_VulkanTiming dt{};
		VMX_ERR gdErr = tc.hasAlpha
			? VMX_VulkanDecodePA16ToDeviceBuffer(vk, gpuDec, cpuStream.data(), cpuLen, dstDevBuf, strideBytes, &dt)
			: VMX_VulkanDecodeP216ToDeviceBuffer(vk, gpuDec, cpuStream.data(), cpuLen, dstDevBuf, strideBytes, &dt);
		VMX_VulkanCopyBufferSync(vk, dstDevBuf, dstHostBuf, allocBytes);
		memcpy(gpuDst.data(), dp, allocBytes);
		vkUnmapMemory(dev, dstHostMem);

		if (dErr != VMX_ERR_OK || gdErr != VMX_ERR_OK)
		{
			printf("FAIL [%s]: %s DECODE FAILED (cpu=%d gpu=%d)\n",
				tc.name, tc.hasAlpha ? "PA16" : "P216", static_cast<int>(dErr), static_cast<int>(gdErr));
			ok = false;
		}
		else
		{
			const int numPlanes = tc.hasAlpha ? 3 : 2;
			const size_t planeBytes = static_cast<size_t>(strideBytes) * static_cast<size_t>(tc.h);
			const size_t rowBytes = static_cast<size_t>(tc.w) * 2u;
			int diffCount = 0;
			int firstP = -1, firstY = -1, firstX = -1;
			uint16_t expVal = 0, gotVal = 0;
			for (int pl = 0; pl < numPlanes; pl++)
			{
				for (int y = 0; y < tc.h; y++)
				{
					const size_t rowOff = static_cast<size_t>(pl) * planeBytes + static_cast<size_t>(y) * strideBytes;
					if (memcmp(cpuDst.data() + rowOff, gpuDst.data() + rowOff, rowBytes) != 0)
					{
						for (int x = 0; x < tc.w; x++)
						{
							const size_t o = rowOff + static_cast<size_t>(x) * 2u;
							uint16_t c = static_cast<uint16_t>(cpuDst[o] | (cpuDst[o + 1] << 8));
							uint16_t g = static_cast<uint16_t>(gpuDst[o] | (gpuDst[o + 1] << 8));
							if (c != g)
							{
								if (firstP < 0) { firstP = pl; firstY = y; firstX = x; expVal = c; gotVal = g; }
								diffCount++;
							}
						}
					}
					for (size_t b = rowBytes; b < strideBytes; b++)
					{
						if (gpuDst[rowOff + b] != 0xA5)
						{
							if (firstP < 0) { firstP = pl; firstY = y; firstX = static_cast<int>(b / 2); expVal = 0xA5A5; gotVal = gpuDst[rowOff + b]; }
							diffCount++;
							break;
						}
					}
				}
			}
			if (diffCount > 0)
			{
				printf("FAIL [%s]: %s DECODE MISMATCH! %d diffs (first plane=%d y=%d x=%d cpu=0x%04x(%u) gpu=0x%04x(%u))\n",
					tc.name, tc.hasAlpha ? "PA16" : "P216", diffCount, firstP, firstY, firstX,
					expVal, expVal >> 6, gotVal, gotVal >> 6);
				ok = false;
			}
			else
			{
				printf("PASS %-34s %dx%d stream=%d B (enc+dec 0 bit diffs, %s)\n",
					tc.name, tc.w, tc.h, cpuLen, tc.hasAlpha ? "PA16" : "P216");
			}
		}

		vkDestroyBuffer(dev, dstHostBuf, nullptr); vkFreeMemory(dev, dstHostMem, nullptr);
		vkDestroyBuffer(dev, dstDevBuf, nullptr); vkFreeMemory(dev, dstDevMem, nullptr);
		VMX_Destroy(cpuDec); VMX_Destroy(gpuDec);
	}

	vkDestroyBuffer(dev, hostBuf, nullptr); vkFreeMemory(dev, hostMem, nullptr);
	vkDestroyBuffer(dev, devBuf, nullptr); vkFreeMemory(dev, devMem, nullptr);
	VMX_Destroy(cpuEnc); VMX_Destroy(gpuEnc);
	return ok;
}

static bool VerifyP216Ring(VMX_VulkanContext* vk)
{
	if (!VMX_VulkanGetGpuEntropy(vk)) return true;

	for (int hasAlphaInt = 0; hasAlphaInt <= 1; hasAlphaInt++)
	{
		const bool hasAlpha = (hasAlphaInt != 0);
		for (int depth : { 1, 3 })
		{
			const int w = 1920, h = 1080;
			const uint32_t strideBytes = static_cast<uint32_t>(w) * 2u;
			const int numFrames = depth + 3;
			std::vector<std::vector<BYTE>> frames(4), refs(4);
			VMX_INSTANCE* refVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
			VMX_INSTANCE* ringVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
			const int maxStream = static_cast<int>(static_cast<size_t>(strideBytes) * h * (hasAlpha ? 3u : 2u)) + (2 << 20);
			std::vector<BYTE> tmpOut(maxStream);
			const P216Pattern pats[4] = { P216Pattern::MixedAlpha, P216Pattern::Gradient, P216Pattern::FullNoise, P216Pattern::Checkerboard };
			for (int f = 0; f < 4; f++)
			{
				FillP216Frame(frames[f], w, h, hasAlpha, strideBytes, pats[f], static_cast<uint32_t>(f + 1));
				VMX_SetQuality(refVmx, 85);
				if (hasAlpha) VMX_EncodePA16(refVmx, frames[f].data(), static_cast<int>(strideBytes), 0);
				else VMX_EncodeP216(refVmx, frames[f].data(), static_cast<int>(strideBytes), 0);
				int len = VMX_SaveTo(refVmx, tmpOut.data(), maxStream);
				refs[f].assign(tmpOut.data(), tmpOut.data() + len);
			}

			VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, ringVmx, hasAlpha, depth, false);
			if (!ring) { VMX_Destroy(refVmx); VMX_Destroy(ringVmx); return false; }

			VkDevice dev = VMX_VulkanGetDevice(vk);
			const size_t imgBytes = frames[0].size();
			std::vector<VkBuffer> devBufs(4, VK_NULL_HANDLE);
			std::vector<VkDeviceMemory> devMems(4, VK_NULL_HANDLE);
			VkBuffer stageBuf = VK_NULL_HANDLE;
			VkDeviceMemory stageMem = VK_NULL_HANDLE;
			VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stageBuf, &stageMem);
			void* sp = nullptr;
			vkMapMemory(dev, stageMem, 0, imgBytes, 0, &sp);
			for (int f = 0; f < 4; f++)
			{
				VMX_VulkanCreateBuffer(vk, imgBytes,
					VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
					VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBufs[f], &devMems[f]);
				memcpy(sp, frames[f].data(), imgBytes);
				VMX_VulkanCopyBufferSync(vk, stageBuf, devBufs[f], imgBytes);
			}
			vkUnmapMemory(dev, stageMem);
			vkDestroyBuffer(dev, stageBuf, nullptr);
			vkFreeMemory(dev, stageMem, nullptr);

			bool ok = true;
			std::vector<int> slotFrame(depth, -1);
			auto waitSlot = [&](int slot) {
				if (slotFrame[slot] < 0) return;
				const int f = slotFrame[slot];
				slotFrame[slot] = -1;
				VMX_VulkanTiming tm{};
				int len = VMX_VulkanEncodeRingWait(ring, ringVmx, slot, tmpOut.data(), maxStream, nullptr, &tm);
				if (len != static_cast<int>(refs[f].size()) || memcmp(tmpOut.data(), refs[f].data(), len) != 0 || !tm.gpuEntropy)
				{
					printf("FAIL [Ring_%s_d%d]: frame=%d mismatch (got=%d exp=%zu gpuEnt=%d)\n",
						hasAlpha ? "PA16" : "P216", depth, f, len, refs[f].size(), tm.gpuEntropy ? 1 : 0);
					ok = false;
				}
			};
			for (int i = 0; i < numFrames && ok; i++)
			{
				const int slot = i % depth;
				waitSlot(slot);
				VMX_SetQuality(ringVmx, 85);
				if (!VMX_VulkanEncodeRingSubmitP216DeviceBuffer(ring, ringVmx, slot, devBufs[i & 3], strideBytes))
				{
					ok = false;
					break;
				}
				slotFrame[slot] = i & 3;
			}
			for (int i = 0; i < depth; i++) waitSlot((numFrames + i) % depth);

			VMX_VulkanDestroyEncodeRing(ring);
			for (int f = 0; f < 4; f++) { vkDestroyBuffer(dev, devBufs[f], nullptr); vkFreeMemory(dev, devMems[f], nullptr); }
			VMX_Destroy(refVmx); VMX_Destroy(ringVmx);
			if (!ok) return false;
			printf("PASS Ring_%-4s_1080p_d%-2d               1920x1080 (%d frames, 0 bit diffs)\n",
				hasAlpha ? "PA16" : "P216", depth, numFrames);
		}
	}
	return true;
}

static void BenchP216Suite(VMX_VulkanContext* vk)
{
	const int w = 3840, h = 2160, threads = 8, iters = 15;
	const struct { const char* name; P216Pattern pat; } contents[] = {
		{ "graphics", P216Pattern::AllMax },
		{ "camera",   P216Pattern::Gradient },
		{ "mixed",    P216Pattern::MixedAlpha },
		{ "noise",    P216Pattern::FullNoise },
	};
	printf("\n## 10-bit P216 / PA16 4K Encode Benchmark (OMT_SQ Q85, T=%d, median of %d, ms/frame)\n\n", threads, iters);
	printf("| Format | Content | CPU only | CPU+Readback | Hybrid GPU-Res (d=1) | Ring GPU-Res (d=3) | Hybrid Host-Staged | GPU Shader / Entropy | Exact |\n");
	printf("|---|---|---:|---:|---:|---:|---:|---|---|\n");

	VkDevice dev = VMX_VulkanGetDevice(vk);
	for (int alphaInt = 0; alphaInt <= 1; alphaInt++)
	{
		const bool hasAlpha = (alphaInt != 0);
		const uint32_t strideBytes = static_cast<uint32_t>(w) * 2u;
		const size_t imgBytes = static_cast<size_t>(strideBytes) * h * (hasAlpha ? 3u : 2u);
		const int maxStream = static_cast<int>(imgBytes) + (4 << 20);

		VMX_INSTANCE* cpuVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_INSTANCE* gpuVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetThreads(cpuVmx, threads);
		VMX_SetThreads(gpuVmx, threads);
		std::vector<BYTE> outCpu(maxStream), outGpu(maxStream);

		VkBuffer devBuf = VK_NULL_HANDLE, stageBuf = VK_NULL_HANDLE;
		VkDeviceMemory devMem = VK_NULL_HANDLE, stageMem = VK_NULL_HANDLE;
		VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBuf, &devMem);
		void* sp = MapBenchmarkStage(vk, imgBytes, &stageBuf, &stageMem);

		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, gpuVmx, hasAlpha, 3, false);

		for (const auto& cc : contents)
		{
			std::vector<BYTE> src;
			FillP216Frame(src, w, h, hasAlpha, strideBytes, cc.pat, 7);
			memcpy(sp, src.data(), imgBytes);
			VMX_VulkanCopyBufferSync(vk, stageBuf, devBuf, imgBytes);

			// Verify bit-exact once
			VMX_SetQuality(cpuVmx, 85);
			if (hasAlpha) VMX_EncodePA16(cpuVmx, src.data(), static_cast<int>(strideBytes), 0);
			else VMX_EncodeP216(cpuVmx, src.data(), static_cast<int>(strideBytes), 0);
			int cpuLen = VMX_SaveTo(cpuVmx, outCpu.data(), maxStream);

			VMX_SetQuality(gpuVmx, 85);
			VMX_VulkanTiming tm{};
			int gpuLen = hasAlpha
				? VMX_VulkanEncodePA16FromDeviceBuffer(vk, gpuVmx, devBuf, strideBytes, outGpu.data(), maxStream, nullptr, &tm)
				: VMX_VulkanEncodeP216FromDeviceBuffer(vk, gpuVmx, devBuf, strideBytes, outGpu.data(), maxStream, &tm);
			bool exact = (gpuLen == cpuLen && memcmp(outCpu.data(), outGpu.data(), cpuLen) == 0);

			auto median = [](std::vector<double> v) {
				std::sort(v.begin(), v.end());
				return v[v.size() / 2];
			};
			std::vector<double> tCpuOnly, tCpuRb, tHybGpu, tHybHost, tShad, tEnt;
			for (int it = 0; it < iters; it++)
			{
				double t0 = NowMs();
				VMX_SetQuality(cpuVmx, 85);
				if (hasAlpha) VMX_EncodePA16(cpuVmx, src.data(), static_cast<int>(strideBytes), 0);
				else VMX_EncodeP216(cpuVmx, src.data(), static_cast<int>(strideBytes), 0);
				VMX_SaveTo(cpuVmx, outCpu.data(), maxStream);
				tCpuOnly.push_back(NowMs() - t0);

				t0 = NowMs();
				VMX_VulkanCopyBufferSync(vk, devBuf, stageBuf, imgBytes);
				VMX_SetQuality(cpuVmx, 85);
				if (hasAlpha) VMX_EncodePA16(cpuVmx, static_cast<BYTE*>(sp), static_cast<int>(strideBytes), 0);
				else VMX_EncodeP216(cpuVmx, static_cast<BYTE*>(sp), static_cast<int>(strideBytes), 0);
				VMX_SaveTo(cpuVmx, outCpu.data(), maxStream);
				tCpuRb.push_back(NowMs() - t0);

				VMX_SetQuality(gpuVmx, 85);
				t0 = NowMs();
				if (hasAlpha) VMX_VulkanEncodePA16FromDeviceBuffer(vk, gpuVmx, devBuf, strideBytes, outGpu.data(), maxStream, nullptr, &tm);
				else VMX_VulkanEncodeP216FromDeviceBuffer(vk, gpuVmx, devBuf, strideBytes, outGpu.data(), maxStream, &tm);
				tHybGpu.push_back(NowMs() - t0);
				tShad.push_back(tm.gpuShaderMs);
				tEnt.push_back(tm.gpuEntropyShaderMs);

				VMX_SetQuality(gpuVmx, 85);
				t0 = NowMs();
				VMX_VulkanCopyBufferSync(vk, stageBuf, devBuf, imgBytes);
				if (hasAlpha) VMX_VulkanEncodePA16FromDeviceBuffer(vk, gpuVmx, devBuf, strideBytes, outGpu.data(), maxStream, nullptr, nullptr);
				else VMX_VulkanEncodeP216FromDeviceBuffer(vk, gpuVmx, devBuf, strideBytes, outGpu.data(), maxStream, nullptr);
				tHybHost.push_back(NowMs() - t0);
			}

			double ringMs = -1.0;
			if (ring)
			{
				const int rFrames = 30;
				for (int i = 0; i < 6; i++)
				{
					int slot = i % 3;
					if (i >= 3) VMX_VulkanEncodeRingWait(ring, gpuVmx, slot, outGpu.data(), maxStream);
					VMX_SetQuality(gpuVmx, 85);
					VMX_VulkanEncodeRingSubmitP216DeviceBuffer(ring, gpuVmx, slot, devBuf, strideBytes);
				}
				for (int i = 0; i < 3; i++) VMX_VulkanEncodeRingWait(ring, gpuVmx, (6 + i) % 3, outGpu.data(), maxStream);

				double t0 = NowMs();
				for (int i = 0; i < rFrames; i++)
				{
					int slot = i % 3;
					if (i >= 3) VMX_VulkanEncodeRingWait(ring, gpuVmx, slot, outGpu.data(), maxStream);
					VMX_SetQuality(gpuVmx, 85);
					VMX_VulkanEncodeRingSubmitP216DeviceBuffer(ring, gpuVmx, slot, devBuf, strideBytes);
				}
				for (int i = 0; i < 3; i++) VMX_VulkanEncodeRingWait(ring, gpuVmx, (rFrames + i) % 3, outGpu.data(), maxStream);
				ringMs = (NowMs() - t0) / rFrames;
			}

			printf("| %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f / %.2f | %s |\n",
				hasAlpha ? "PA16" : "P216", cc.name,
				median(tCpuOnly), median(tCpuRb), median(tHybGpu), ringMs, median(tHybHost),
				median(tShad), median(tEnt), exact ? "yes" : "FAIL");
			fflush(stdout);
		}

		VMX_VulkanDestroyEncodeRing(ring);
		vkUnmapMemory(dev, stageMem);
		vkDestroyBuffer(dev, devBuf, nullptr); vkFreeMemory(dev, devMem, nullptr);
		vkDestroyBuffer(dev, stageBuf, nullptr); vkFreeMemory(dev, stageMem, nullptr);
		VMX_Destroy(cpuVmx); VMX_Destroy(gpuVmx);
	}

	printf("\n## 10-bit P216 / PA16 4K Decode Benchmark (OMT_SQ Q85, T=%d, median of %d, ms/frame)\n\n", threads, iters);
	printf("| Format | Content | CPU only | CPU+Upload | Hybrid GPU-Res | Hybrid Host-Staged | CPU Ent / GPU IDCT | Exact |\n");
	printf("|---|---|---:|---:|---:|---:|---|---|\n");

	for (int alphaInt = 0; alphaInt <= 1; alphaInt++)
	{
		const bool hasAlpha = (alphaInt != 0);
		const uint32_t strideBytes = static_cast<uint32_t>(w) * 2u;
		const size_t imgBytes = static_cast<size_t>(strideBytes) * h * (hasAlpha ? 3u : 2u);
		const int maxStream = static_cast<int>(imgBytes) + (4 << 20);

		VMX_INSTANCE* encVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_INSTANCE* cpuVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_INSTANCE* gpuVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetThreads(encVmx, threads);
		VMX_SetThreads(cpuVmx, threads);
		VMX_SetThreads(gpuVmx, threads);
		std::vector<BYTE> stream(maxStream), cpuDst(imgBytes);

		VkBuffer devBuf = VK_NULL_HANDLE, stageBuf = VK_NULL_HANDLE;
		VkDeviceMemory devMem = VK_NULL_HANDLE, stageMem = VK_NULL_HANDLE;
		VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBuf, &devMem);
		void* sp = MapBenchmarkStage(vk, imgBytes, &stageBuf, &stageMem);

		for (const auto& cc : contents)
		{
			std::vector<BYTE> src;
			FillP216Frame(src, w, h, hasAlpha, strideBytes, cc.pat, 7);
			VMX_SetQuality(encVmx, 85);
			if (hasAlpha) VMX_EncodePA16(encVmx, src.data(), static_cast<int>(strideBytes), 0);
			else VMX_EncodeP216(encVmx, src.data(), static_cast<int>(strideBytes), 0);
			int streamLen = VMX_SaveTo(encVmx, stream.data(), maxStream);

			// Verify bit-exact once
			VMX_LoadFrom(cpuVmx, stream.data(), streamLen);
			if (hasAlpha) VMX_DecodePA16(cpuVmx, cpuDst.data(), static_cast<int>(strideBytes));
			else VMX_DecodeP216(cpuVmx, cpuDst.data(), static_cast<int>(strideBytes));

			VMX_VulkanTiming tm{};
			if (hasAlpha) VMX_VulkanDecodePA16ToDeviceBuffer(vk, gpuVmx, stream.data(), streamLen, devBuf, strideBytes, &tm);
			else VMX_VulkanDecodeP216ToDeviceBuffer(vk, gpuVmx, stream.data(), streamLen, devBuf, strideBytes, &tm);
			VMX_VulkanCopyBufferSync(vk, devBuf, stageBuf, imgBytes);
			bool exact = (memcmp(cpuDst.data(), sp, imgBytes) == 0);

			auto median = [](std::vector<double> v) {
				std::sort(v.begin(), v.end());
				return v[v.size() / 2];
			};
			std::vector<double> tCpuOnly, tCpuUp, tHybGpu, tHybHost, tEnt, tShad;
			for (int it = 0; it < iters; it++)
			{
				double t0 = NowMs();
				VMX_LoadFrom(cpuVmx, stream.data(), streamLen);
				if (hasAlpha) VMX_DecodePA16(cpuVmx, cpuDst.data(), static_cast<int>(strideBytes));
				else VMX_DecodeP216(cpuVmx, cpuDst.data(), static_cast<int>(strideBytes));
				tCpuOnly.push_back(NowMs() - t0);

				t0 = NowMs();
				VMX_LoadFrom(cpuVmx, stream.data(), streamLen);
				if (hasAlpha) VMX_DecodePA16(cpuVmx, static_cast<BYTE*>(sp), static_cast<int>(strideBytes));
				else VMX_DecodeP216(cpuVmx, static_cast<BYTE*>(sp), static_cast<int>(strideBytes));
				VMX_VulkanCopyBufferSync(vk, stageBuf, devBuf, imgBytes);
				tCpuUp.push_back(NowMs() - t0);

				t0 = NowMs();
				if (hasAlpha) VMX_VulkanDecodePA16ToDeviceBuffer(vk, gpuVmx, stream.data(), streamLen, devBuf, strideBytes, &tm);
				else VMX_VulkanDecodeP216ToDeviceBuffer(vk, gpuVmx, stream.data(), streamLen, devBuf, strideBytes, &tm);
				tHybGpu.push_back(NowMs() - t0);
				tEnt.push_back(tm.cpuEntropyMs);
				tShad.push_back(tm.gpuShaderMs);

				t0 = NowMs();
				if (hasAlpha) VMX_VulkanDecodePA16ToDeviceBuffer(vk, gpuVmx, stream.data(), streamLen, devBuf, strideBytes, nullptr);
				else VMX_VulkanDecodeP216ToDeviceBuffer(vk, gpuVmx, stream.data(), streamLen, devBuf, strideBytes, nullptr);
				VMX_VulkanCopyBufferSync(vk, devBuf, stageBuf, imgBytes);
				tHybHost.push_back(NowMs() - t0);
			}

			printf("| %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f / %.2f | %s |\n",
				hasAlpha ? "PA16" : "P216", cc.name,
				median(tCpuOnly), median(tCpuUp), median(tHybGpu), median(tHybHost),
				median(tEnt), median(tShad), exact ? "yes" : "FAIL");
			fflush(stdout);
		}

		vkUnmapMemory(dev, stageMem);
		vkDestroyBuffer(dev, devBuf, nullptr); vkFreeMemory(dev, devMem, nullptr);
		vkDestroyBuffer(dev, stageBuf, nullptr); vkFreeMemory(dev, stageMem, nullptr);
		VMX_Destroy(encVmx); VMX_Destroy(cpuVmx); VMX_Destroy(gpuVmx);
	}
}

} // namespace

int main(int argc, char** argv)
{
	bool benchOnly = (argc > 1 && strcmp(argv[1], "--bench") == 0);
	bool bench10Only = (argc > 1 && strcmp(argv[1], "--bench-10bit") == 0);
	VMX_VulkanContext* vk = VMX_VulkanCreateStandalone();
	if (!vk)
	{
		printf("SKIP: no Vulkan compute device available\n");
		return 0;
	}
	printf("Vulkan device: %s\n", VMX_VulkanDeviceName(vk));
	if (bench10Only)
	{
		BenchP216Suite(vk);
		VMX_VulkanDestroy(vk);
		return 0;
	}

	if (!benchOnly)
	{
		const CaseSpec cases[] = {
			{ "1080p_BGRA_709_HQ_Q85",  1920, 1080, VMX_PROFILE_HQ,     VMX_COLORSPACE_BT709, true,  85 },
			{ "1080p_BGRX_709_SQ_Q75",  1920, 1080, VMX_PROFILE_SQ,     VMX_COLORSPACE_BT709, false, 75 },
			{ "1080p_BGRA_601_LQ_Q65",  1920, 1080, VMX_PROFILE_LQ,     VMX_COLORSPACE_BT601, true,  65 },
			{ "4K_BGRA_709_OMT_SQ_Q85", 3840, 2160, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709, true,  85 },
			{ "4K_BGRX_709_OMT_HQ_Q90", 3840, 2160, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT709, false, 90 },
			// Scalar entropy path (what ARM64/Android and non-AVX2 x86 use).
			{ "1080p_BGRA_709_HQ_Q85_scalar", 1920, 1080, VMX_PROFILE_HQ,     VMX_COLORSPACE_BT709, true,  85, true },
			{ "1080p_BGRX_601_OMT_HQ_Q50_scalar", 1920, 1080, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT601, false, 50, true },
			{ "720p_BGRA_601_OMT_HQ_Q50_scalar", 1280, 720, VMX_PROFILE_OMT_HQ, VMX_COLORSPACE_BT601, true, 50, true },
			// SD: UV width 360 is not a multiple of 16, so VMX_Create picks the scalar path by itself.
			{ "576p_BGRA_601_SQ_Q85",   720,  576, VMX_PROFILE_SQ,     VMX_COLORSPACE_BT601, true,  85 },
			// From width 4096 a zero run can reach 65536, whose code is longer than 32 bits.
			{ "4096_BGRA_zero_run_to_end",  4096, 128, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709, true,  85, false, Pattern::Flat },
			{ "7680_BGRX_zero_run_to_coef", 7680, 128, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709, false, 85, false, Pattern::FlatRightEdge },
		};
		// Every case runs with the encode entropy on the GPU (the default) and on the CPU.
		for (int gpuEntropy = 1; gpuEntropy >= 0; gpuEntropy--)
		{
			VMX_VulkanSetGpuEntropy(vk, gpuEntropy != 0);
			printf("-- encode entropy on the %s --\n", gpuEntropy ? "GPU" : "CPU");
			for (const auto& tc : cases)
			{
				if (!VerifyCase(vk, tc))
				{
					VMX_VulkanDestroy(vk);
					return 1;
				}
			}
		}
		const Nv12CaseSpec nv12Cases[] = {
			{ "1080p_NV12_OMT_SQ_Q85",        1920, 1080, VMX_PROFILE_OMT_SQ, 85, 0,  0,  0, false },
			{ "4K_NV12_OMT_HQ_Q90",           3840, 2160, VMX_PROFILE_OMT_HQ, 90, 0,  0,  0, false },
			{ "1080p_NV12_padded_scalar",     1920, 1080, VMX_PROFILE_SQ,     75, 6, 10,  3, true  },
			{ "576p_NV12_SD_scalar",           720,  576, VMX_PROFILE_OMT_SQ, 80, 0,  0,  0, false },
			{ "1080p_NV21_OMT_SQ_Q85",        1920, 1080, VMX_PROFILE_OMT_SQ, 85, 0,  0,  0, false, true },
			{ "1080p_NV21_padded_scalar",     1920, 1080, VMX_PROFILE_SQ,     75, 6, 10,  3, true,  true },
		};
		for (int gpuEntropy = 1; gpuEntropy >= 0; gpuEntropy--)
		{
			VMX_VulkanSetGpuEntropy(vk, gpuEntropy != 0);
			printf("-- NV12/NV21 encode entropy on the %s --\n", gpuEntropy ? "GPU" : "CPU");
			for (const auto& tc : nv12Cases)
			{
				if (!VerifyNV12Case(vk, tc))
				{
					VMX_VulkanDestroy(vk);
					return 1;
				}
			}
		}
		VMX_VulkanSetGpuEntropy(vk, true);
		printf("-- pipelined encode ring (depth 2..3, host staging, adaptive Q, 4 threads) --\n");
		if (!VerifyEncodeRing(vk))
		{
			VMX_VulkanDestroy(vk);
			return 1;
		}
		const P216CaseSpec p216Cases[] = {
			{ "1080p_P216_AllZero_Q85",       1920, 1080, VMX_PROFILE_OMT_SQ, false, 85, -1,  0, P216Pattern::AllZero },
			{ "1080p_P216_AllMax_Q85",        1920, 1080, VMX_PROFILE_OMT_SQ, false, 85, -1,  0, P216Pattern::AllMax },
			{ "1080p_P216_Checkerboard_Q90",  1920, 1080, VMX_PROFILE_HQ,     false, 90,  0,  0, P216Pattern::Checkerboard },
			{ "1080p_P216_FullNoise_Q85",     1920, 1080, VMX_PROFILE_OMT_SQ, false, 85, -1,  0, P216Pattern::FullNoise },
			{ "1080p_PA16_MixedAlpha_Q85",    1920, 1080, VMX_PROFILE_OMT_SQ, true,  85,  3,  0, P216Pattern::MixedAlpha },
			{ "1080p_PA16_AllMax_padded64",   1920, 1080, VMX_PROFILE_SQ,     true,  75,  3, 64, P216Pattern::AllMax },
			{ "1080p_PA16_Checkerboard_Q50",  1920, 1080, VMX_PROFILE_OMT_HQ, true,  50,  0,  0, P216Pattern::Checkerboard, true },
			{ "576p_P216_non32w_Gradient",     720,  576, VMX_PROFILE_SQ,     false, 80,  3, 16, P216Pattern::Gradient },
			{ "4K_P216_FullNoise_Q85",        3840, 2160, VMX_PROFILE_OMT_SQ, false, 85, -1,  0, P216Pattern::FullNoise },
			{ "4K_PA16_MixedAlpha_Q90",       3840, 2160, VMX_PROFILE_OMT_HQ, true,  90,  0,  0, P216Pattern::MixedAlpha },
			{ "4096_PA16_ZeroRun_AllZero",    4096,  128, VMX_PROFILE_OMT_SQ, true,  85, -1,  0, P216Pattern::AllZero },
		};
		for (int gpuEntropy = 1; gpuEntropy >= 0; gpuEntropy--)
		{
			VMX_VulkanSetGpuEntropy(vk, gpuEntropy != 0);
			printf("-- 10-bit P216/PA16 encode entropy on the %s --\n", gpuEntropy ? "GPU" : "CPU");
			for (const auto& tc : p216Cases)
			{
				if (!VerifyP216Case(vk, tc))
				{
					VMX_VulkanDestroy(vk);
					return 1;
				}
			}
		}
		VMX_VulkanSetGpuEntropy(vk, true);
		printf("-- 10-bit P216/PA16 pipelined encode ring (depth 1 & 3) --\n");
		if (!VerifyP216Ring(vk))
		{
			VMX_VulkanDestroy(vk);
			return 1;
		}
		printf("ALL VULKAN HYBRID BIT-EXACT TESTS PASSED!\n");
	}

	BenchRes(vk, 1920, 1080, true,  1, 15);
	BenchRes(vk, 1920, 1080, true,  8, 15);
	BenchRes(vk, 1920, 1080, false, 8, 15);
	BenchRes(vk, 3840, 2160, true,  8, 11);
	BenchRes(vk, 3840, 2160, false, 8, 11);

	VMX_VulkanDestroy(vk);
	return 0;
}
