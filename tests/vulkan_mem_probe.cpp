/*
 * MIT License
 *
 * Diagnostic for the hybrid Vulkan path: is the CPU entropy stage slow because
 * of the memory the GPU writes into (encode) or the CPU writes into (decode)?
 *
 * On RTX A6000 and RTX 5090 (Windows), hybrid encode's CPU entropy stage on
 * noise content took longer than the whole CPU encode, while on a software
 * device it did not. This tool:
 *   1. lists the device's memory types and which one each compact buffer got;
 *   2. measures cold read bandwidth of the mapped compact buffer vs plain RAM;
 *   3. times the same entropy work straight from the mapped buffer (what the
 *      library does) and from a private RAM copy of the same data, and checks
 *      both give the same bitstream; likewise for decode into mapped vs RAM.
 *
 * It compiles vmx_vulkan.cpp into itself to reach the context's buffers; it is
 * a test tool, not part of the library.
 *
 * Usage: vmx_vulkan_mem_probe [--threads N] [--iters N] [--device N]
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "../vulkan/vmx_vulkan.cpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace probe {

double Median(std::vector<double> v)
{
	if (v.empty()) return 0.0;
	std::sort(v.begin(), v.end());
	return v[v.size() / 2];
}

std::string Flags(VkMemoryPropertyFlags f)
{
	std::string s;
	if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) s += "DEVICE_LOCAL ";
	if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) s += "HOST_VISIBLE ";
	if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) s += "HOST_COHERENT ";
	if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) s += "HOST_CACHED ";
	if (f & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) s += "LAZY ";
	if (s.empty()) s = "(none) ";
	return s;
}

// The memory type index this buffer would get, with the same rule as AllocBuf.
uint32_t ChosenType(VMX_VulkanContext* ctx, VkBuffer buf, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer)
{
	VkMemoryRequirements mr{};
	vkGetBufferMemoryRequirements(ctx->device, buf, &mr);
	return FindMemoryType(ctx->physDev, mr.memoryTypeBits, want, prefer);
}

// Read a large scratch buffer so earlier data leaves the CPU caches (incl. a 96 MB X3D L3).
std::vector<uint64_t> g_evict(512u * 1024u * 1024u / 8u, 1);
volatile uint64_t g_sink = 0;
void EvictCaches()
{
	uint64_t s = 0;
	for (size_t i = 0; i < g_evict.size(); i += 8) s += g_evict[i];
	g_sink += s;
}

double ReadGBs(const void* src, void* dst, size_t bytes, double& ms)
{
	const double t0 = NowMs();
	memcpy(dst, src, bytes);
	ms = NowMs() - t0;
	return ms > 0 ? (bytes / 1.0e6) / ms : 0.0;
}

void FillNoise(std::vector<BYTE>& p, int w, int h, bool alpha)
{
	uint32_t s = 0xBADC0DEu;
	for (size_t i = 0; i < static_cast<size_t>(w) * h; i++)
	{
		s = s * 1664525u + 1013904223u;
		p[i * 4 + 0] = static_cast<BYTE>(s >> 24);
		p[i * 4 + 1] = static_cast<BYTE>(s >> 16);
		p[i * 4 + 2] = static_cast<BYTE>(s >> 8);
		s = s * 1664525u + 1013904223u;
		p[i * 4 + 3] = alpha ? static_cast<BYTE>(s >> 24) : 255;
	}
}

void FillGraphics(std::vector<BYTE>& p, int w, int h, bool alpha)
{
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			BYTE* px = &p[(static_cast<size_t>(y) * w + x) * 4u];
			const bool box = y > h * 7 / 10 && y < h * 17 / 20 && x > w / 12 && x < w * 3 / 4;
			int cx = x % 24, cy = y % 40;
			const bool stroke = box && cy > 8 && cy < 30 && (cx == 3 || cx == 4 || cy == 9 || cy == 19);
			px[0] = static_cast<BYTE>(stroke ? 250 : (box ? 120 : 24));
			px[1] = static_cast<BYTE>(stroke ? 250 : (box ? 60 : 20));
			px[2] = static_cast<BYTE>(stroke ? 250 : (box ? 10 : 32));
			px[3] = static_cast<BYTE>(alpha ? (box ? 230 : 0) : 255);
		}
}

struct Result {
	double cpuEnc = 0, entMapped = 0, entPriv = 0, readMapped = 0, readPriv = 0, readMappedMs = 0;
	double cpuDec = 0, decMapped = 0, decPriv = 0;
	double usedMB = 0;
	bool same = true;
};

bool RunCase(VMX_VulkanContext* vk, int w, int h, bool alpha, bool noise, int threads, int iters, Result& r)
{
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	std::vector<BYTE> src(imgBytes);
	if (noise) FillNoise(src, w, h, alpha); else FillGraphics(src, w, h, alpha);

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* cpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* privEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* cpuDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* privDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	for (VMX_INSTANCE* i : { cpuEnc, gpuEnc, privEnc, cpuDec, gpuDec, privDec }) VMX_SetThreads(i, threads);

	VkBuffer devIn = VK_NULL_HANDLE, devOut = VK_NULL_HANDLE, stage = VK_NULL_HANDLE;
	VkDeviceMemory mDevIn = VK_NULL_HANDLE, mDevOut = VK_NULL_HANDLE, mStage = VK_NULL_HANDLE;
	const VkBufferUsageFlags devUse = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	if (!VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devIn, &mDevIn) ||
	    !VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devOut, &mDevOut) ||
	    !VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stage, &mStage))
	{ printf("buffer allocation failed\n"); return false; }
	void* sp = nullptr;
	vkMapMemory(vk->device, mStage, 0, imgBytes, 0, &sp);
	memcpy(sp, src.data(), imgBytes);
	VMX_VulkanCopyBufferSync(vk, stage, devIn, imgBytes);
	vkUnmapMemory(vk->device, mStage);

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> sCpu(maxStream), sGpu(maxStream), sPriv(maxStream), pix(imgBytes);
	const int planes = alpha ? 4 : 3;

	// Warm up and size the buffers.
	VMX_SetQuality(gpuEnc, 85);
	if (VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, static_cast<uint32_t>(w), alpha, sGpu.data(), maxStream) <= 0)
	{ printf("hybrid encode failed\n"); return false; }

	const size_t hdrBytes = static_cast<size_t>(vk->totalHdrBlocks) * sizeof(VMX_HYBRID_BLOCK_HDR);
	const size_t acBytes = static_cast<size_t>(vk->totalAcWords) * sizeof(uint32_t);
	std::vector<uint8_t> privHdr(hdrBytes), privAc(acBytes), plainSrc(acBytes, 7);
	std::vector<uint8_t> privDecHdr(hdrBytes), privDecAc(acBytes);

	std::vector<double> tCpu, tEntMap, tEntPriv, gbMap, gbPriv, msMap, tCpuDec, tDecMap, tDecPriv;
	for (int it = 0; it < iters; it++)
	{
		// Full CPU encode from RAM, cold.
		memcpy(pix.data(), src.data(), imgBytes);
		EvictCaches();
		VMX_SetQuality(cpuEnc, 85);
		double t0 = NowMs();
		if (alpha) VMX_EncodeBGRA(cpuEnc, pix.data(), w * 4, 0); else VMX_EncodeBGRX(cpuEnc, pix.data(), w * 4, 0);
		const int cpuLen = VMX_SaveTo(cpuEnc, sCpu.data(), maxStream);
		tCpu.push_back(NowMs() - t0);

		// Hybrid encode: entropy reads the mapped buffers the GPU just wrote (cold).
		EvictCaches();
		VMX_SetQuality(gpuEnc, 85);
		VMX_VulkanTiming et{};
		const int gpuLen = VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, static_cast<uint32_t>(w), alpha,
		                                                    sGpu.data(), maxStream, nullptr, &et);
		tEntMap.push_back(et.cpuEntropyMs);

		// Cold read bandwidth: mapped AC buffer vs plain RAM of the same size.
		EvictCaches();
		double ms = 0;
		gbMap.push_back(ReadGBs(vk->encAcBuf.mapped, privAc.data(), acBytes, ms));
		msMap.push_back(ms);
		memcpy(privHdr.data(), vk->encHdrBuf.mapped, hdrBytes);
		EvictCaches();
		gbPriv.push_back(ReadGBs(plainSrc.data(), privDecAc.data(), acBytes, ms));

		// Same entropy work from the private RAM copy (cold).
		VMX_HYBRID_PLANE hp[4] = {};
		for (int p = 0; p < planes; p++)
		{
			hp[p] = vk->layout[p];
			hp[p].blocks = reinterpret_cast<VMX_HYBRID_BLOCK_HDR*>(privHdr.data()) + vk->hdrBase[p];
			hp[p].acWords = reinterpret_cast<uint32_t*>(privAc.data()) + vk->acBase[p];
		}
		EvictCaches();
		VMX_SetQuality(privEnc, 85);
		t0 = NowMs();
		VMX_EncodeFromCompactBlocks(privEnc, hp, planes, 0);
		const int privLen = VMX_SaveTo(privEnc, sPriv.data(), maxStream);
		tEntPriv.push_back(NowMs() - t0);

		r.same = r.same && cpuLen == gpuLen && gpuLen == privLen &&
		         memcmp(sCpu.data(), sGpu.data(), cpuLen) == 0 && memcmp(sCpu.data(), sPriv.data(), cpuLen) == 0;
		r.usedMB = et.compactReadOrWriteBytes / (1024.0 * 1024.0);

		// Decode: full CPU, hybrid (entropy writes the mapped buffers), and entropy into private RAM.
		EvictCaches();
		t0 = NowMs();
		VMX_LoadFrom(cpuDec, sCpu.data(), cpuLen);
		if (alpha) VMX_DecodeBGRA(cpuDec, pix.data(), w * 4); else VMX_DecodeBGRX(cpuDec, pix.data(), w * 4);
		tCpuDec.push_back(NowMs() - t0);

		EvictCaches();
		VMX_VulkanTiming dt{};
		VMX_VulkanDecodeToDeviceBuffer(vk, gpuDec, sCpu.data(), cpuLen, devOut, static_cast<uint32_t>(w), alpha, &dt);
		tDecMap.push_back(dt.cpuEntropyMs);

		VMX_HYBRID_PLANE dp[4] = {};
		for (int p = 0; p < planes; p++)
		{
			dp[p] = vk->layout[p];
			dp[p].blocks = reinterpret_cast<VMX_HYBRID_BLOCK_HDR*>(privDecHdr.data()) + vk->hdrBase[p];
			dp[p].acWords = reinterpret_cast<uint32_t*>(privDecAc.data()) + vk->acBase[p];
		}
		EvictCaches();
		t0 = NowMs();
		VMX_LoadFrom(privDec, sCpu.data(), cpuLen);
		VMX_DecodeToCompactBlocks(privDec, dp, planes);
		tDecPriv.push_back(NowMs() - t0);
	}

	r.cpuEnc = Median(tCpu); r.entMapped = Median(tEntMap); r.entPriv = Median(tEntPriv);
	r.readMapped = Median(gbMap); r.readPriv = Median(gbPriv); r.readMappedMs = Median(msMap);
	r.cpuDec = Median(tCpuDec); r.decMapped = Median(tDecMap); r.decPriv = Median(tDecPriv);

	vkDestroyBuffer(vk->device, devIn, nullptr); vkFreeMemory(vk->device, mDevIn, nullptr);
	vkDestroyBuffer(vk->device, devOut, nullptr); vkFreeMemory(vk->device, mDevOut, nullptr);
	vkDestroyBuffer(vk->device, stage, nullptr); vkFreeMemory(vk->device, mStage, nullptr);
	for (VMX_INSTANCE* i : { cpuEnc, gpuEnc, privEnc, cpuDec, gpuDec, privDec }) VMX_Destroy(i);
	return true;
}

} // namespace probe

int main(int argc, char** argv)
{
	int threads = 8, iters = 15, device = -1;
	for (int i = 1; i < argc; i++)
	{
		std::string a = argv[i];
		auto next = [&]() { return (i + 1 < argc) ? atoi(argv[++i]) : 0; };
		if (a == "--threads") threads = next();
		else if (a == "--iters") iters = next();
		else if (a == "--device") device = next();
		else { printf("usage: %s [--threads N] [--iters N] [--device N]\n", argv[0]); return 2; }
	}

	VMX_VulkanContext* vk = VMX_VulkanCreateStandalone(device);
	if (!vk) { printf("SKIP: no Vulkan compute device available\n"); return 0; }
	printf("Vulkan device: %s\nCPU threads per instance: %d, iterations: %d, 4K OMT_SQ Q85\n\n", vk->deviceName, threads, iters);

	VkPhysicalDeviceMemoryProperties mp{};
	vkGetPhysicalDeviceMemoryProperties(vk->physDev, &mp);
	printf("## Memory types\n\n| Type | Heap | Heap MB | Flags |\n|---:|---:|---:|---|\n");
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
		printf("| %u | %u | %llu | %s|\n", i, mp.memoryTypes[i].heapIndex,
		       static_cast<unsigned long long>(mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size >> 20),
		       probe::Flags(mp.memoryTypes[i].propertyFlags).c_str());

	// Prepare once so the buffers exist, then report which type each got.
	{
		VMX_SIZE sz{ 3840, 2160 };
		VMX_INSTANCE* tmp = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_VulkanPrepare(vk, tmp, true);
		VMX_Destroy(tmp);
		const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
		uint32_t encT = probe::ChosenType(vk, vk->encAcBuf.buf, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
		uint32_t decT = probe::ChosenType(vk, vk->decAcBuf.buf, hv, 0);
		printf("\nEncode compact buffers (GPU writes, CPU reads): type %u = %s\n", encT,
		       encT < mp.memoryTypeCount ? probe::Flags(mp.memoryTypes[encT].propertyFlags).c_str() : "?");
		printf("Decode compact buffers (CPU writes, GPU reads): type %u = %s\n\n", decT,
		       decT < mp.memoryTypeCount ? probe::Flags(mp.memoryTypes[decT].propertyFlags).c_str() : "?");
	}

	struct Case { const char* name; bool alpha, noise; };
	const Case cases[] = {
		{ "noise BGRX", false, true },
		{ "noise BGRA", true, true },
		{ "graphics BGRX", false, false },
	};
	printf("## 4K, ms per frame (median, CPU caches flushed before each step)\n\n");
	printf("| Case | Compact MB | CPU encode | Entropy from mapped | Entropy from RAM copy | Read mapped GB/s | Read RAM GB/s | CPU decode | Entropy into mapped | Entropy into RAM | Same bitstream |\n");
	printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
	bool allSame = true;
	for (const Case& c : cases)
	{
		probe::Result r;
		if (!probe::RunCase(vk, 3840, 2160, c.alpha, c.noise, threads, iters, r)) { VMX_VulkanDestroy(vk); return 1; }
		allSame = allSame && r.same;
		printf("| %s | %.2f | %.2f | %.2f | %.2f | %.1f | %.1f | %.2f | %.2f | %.2f | %s |\n", c.name, r.usedMB,
		       r.cpuEnc, r.entMapped, r.entPriv, r.readMapped, r.readPriv, r.cpuDec, r.decMapped, r.decPriv, r.same ? "yes" : "NO");
		fflush(stdout);
	}
	printf("\nEntropy from mapped >> from RAM copy, or Read mapped GB/s far below RAM: the buffer's memory type is the cause.\n");
	printf("Both about equal: the cause is in the compact entropy code, not the memory.\n");
	VMX_VulkanDestroy(vk);
	return allSame ? 0 : 1;
}
