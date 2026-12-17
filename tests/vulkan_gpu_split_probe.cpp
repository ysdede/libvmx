/*
 * MIT License
 *
 * Diagnostic for the hybrid Vulkan path: what makes the GPU wait longer on noisy content?
 *
 * On RTX A6000 and RTX 5090 the end-to-end bench showed the hybrid GPU wait at 4K growing
 * with the amount of compact data (noise about 2-4x graphics), at a similar rate on both
 * cards. The encode shader writes its compact output straight into host-visible system
 * memory over PCIe, and the decode shader reads its input straight from it. This tool splits
 * the GPU wait with GPU timestamps into:
 *
 * Encode
 *   A  library path: shader writes into host-visible memory (what the library does today)
 *   B  same shader writing into device-local VRAM (compute alone, nothing crosses PCIe)
 *   C  B, then a copy-engine transfer of the result into host-visible memory, either only
 *      the words each slice used (needs the cursors, which the library would only know after
 *      a round trip) or the whole worst-case buffer (no round trip)
 * Decode
 *   A  library path: shader reads its input from host-visible memory
 *   B  copy the used input into VRAM with the copy engine, then the shader reads from VRAM
 *
 * Encode C runs the CPU entropy step on the copied data and checks the bitstream; decode B
 * checks the output pixels against decode A.
 *
 * It compiles vmx_vulkan.cpp into itself to reach the context's pipelines and buffers; it is
 * a test tool, not part of the library.
 *
 * Usage: vmx_vulkan_gpu_split_probe [--threads N] [--iters N] [--device N]
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "../vulkan/vmx_vulkan.cpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace split {

double Median(std::vector<double> v)
{
	if (v.empty()) return 0.0;
	std::sort(v.begin(), v.end());
	return v[v.size() / 2];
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

struct Timer {
	VkQueryPool pool = VK_NULL_HANDLE;
	double nsPerTick = 0;
	bool ok = false;
	static const uint32_t kCount = 8;

	void Init(VMX_VulkanContext* vk)
	{
		uint32_t n = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(vk->physDev, &n, nullptr);
		std::vector<VkQueueFamilyProperties> q(n);
		vkGetPhysicalDeviceQueueFamilyProperties(vk->physDev, &n, q.data());
		VkPhysicalDeviceProperties pr{};
		vkGetPhysicalDeviceProperties(vk->physDev, &pr);
		if (vk->queueFamily >= n || q[vk->queueFamily].timestampValidBits == 0 || pr.limits.timestampPeriod <= 0) return;
		VkQueryPoolCreateInfo ci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
		ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
		ci.queryCount = kCount;
		if (vkCreateQueryPool(vk->device, &ci, nullptr, &pool) != VK_SUCCESS) return;
		nsPerTick = pr.limits.timestampPeriod;
		ok = true;
	}
	void Reset(VkCommandBuffer cb) { if (ok) vkCmdResetQueryPool(cb, pool, 0, kCount); }
	void Mark(VkCommandBuffer cb, uint32_t i) { if (ok) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, pool, i); }
	// Milliseconds between marks a and b of the last submit (0 when timestamps are unavailable).
	bool Read(VMX_VulkanContext* vk, uint32_t used, uint64_t* t)
	{
		if (!ok) return false;
		return vkGetQueryPoolResults(vk->device, pool, 0, used, sizeof(uint64_t) * used, t, sizeof(uint64_t),
		                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS;
	}
	double Ms(const uint64_t* t, uint32_t a, uint32_t b) const { return ok ? (double)(t[b] - t[a]) * nsPerTick / 1.0e6 : 0.0; }
	void Destroy(VMX_VulkanContext* vk) { if (pool) vkDestroyQueryPool(vk->device, pool, nullptr); pool = VK_NULL_HANDLE; }
};

void Begin(VMX_VulkanContext* vk)
{
	vkResetFences(vk->device, 1, &vk->fence);
	vkResetCommandBuffer(vk->cmdBuf, 0);
	VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(vk->cmdBuf, &cbbi);
}

bool SubmitWait(VMX_VulkanContext* vk)
{
	vkEndCommandBuffer(vk->cmdBuf);
	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &vk->cmdBuf;
	if (vkQueueSubmit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return false;
	return vkWaitForFences(vk->device, 1, &vk->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

void Barrier(VkCommandBuffer cb, VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS)
{
	VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mb.srcAccessMask = srcA;
	mb.dstAccessMask = dstA;
	vkCmdPipelineBarrier(cb, srcS, dstS, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void WriteEncodeUbo(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx, uint32_t stridePixels, bool hasAlpha)
{
	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(vmx, &qp);
	EncodeParamsUBO ubo{};
	ubo.Width = static_cast<uint32_t>(qp.width);
	ubo.Height = static_cast<uint32_t>(qp.height);
	ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
	ubo.StridePixels = stridePixels;
	ubo.SliceCount = static_cast<uint32_t>(qp.sliceCount);
	ubo.ColorSpace = static_cast<uint32_t>(qp.colorSpace);
	ubo.DcShift = static_cast<uint32_t>(qp.dcShift);
	ubo.HasAlpha = hasAlpha ? 1u : 0u;
	for (int p = 0; p < 4; p++)
	{
		ubo.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		ubo.PlaneHdrBase[p] = ctx->hdrBase[p];
		ubo.PlaneAcBase[p] = ctx->acBase[p];
		ubo.PlaneSliceAcStride[p] = ctx->layout[p].sliceAcWordStride;
	}
	memcpy(ubo.Corr, qp.corr, sizeof(ubo.Corr));
	memcpy(ubo.Recip, qp.recip, sizeof(ubo.Recip));
	memcpy(ubo.Scale, qp.scale, sizeof(ubo.Scale));
	memcpy(ctx->encUboBuf.mapped, &ubo, sizeof(ubo));
}

void BindEncode(VMX_VulkanContext* ctx, VkBuffer src, VkBuffer hdr, VkBuffer ac)
{
	VkDescriptorBufferInfo bi[5] = {
		{ src, 0, VK_WHOLE_SIZE },
		{ hdr, 0, VK_WHOLE_SIZE },
		{ ac, 0, VK_WHOLE_SIZE },
		{ ctx->encCursorDevBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->encUboBuf.buf, 0, sizeof(EncodeParamsUBO) },
	};
	VkWriteDescriptorSet wd[5] = {};
	for (int i = 0; i < 5; i++)
	{
		wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wd[i].dstSet = ctx->encDescSet;
		wd[i].dstBinding = i;
		wd[i].descriptorCount = 1;
		wd[i].descriptorType = (i < 4) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		wd[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(ctx->device, 5, wd, 0, nullptr);
}

void WriteDecodeUbo(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx, uint32_t stridePixels, bool hasAlpha)
{
	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(vmx, &qp);
	DecodeParamsUBO ubo{};
	ubo.Width = static_cast<uint32_t>(qp.width);
	ubo.Height = static_cast<uint32_t>(qp.height);
	ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
	ubo.StridePixels = stridePixels;
	ubo.ColorSpace = static_cast<uint32_t>(qp.colorSpace);
	ubo.HasAlpha = hasAlpha ? 1u : 0u;
	for (int p = 0; p < 4; p++)
	{
		ubo.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		ubo.PlaneHdrBase[p] = ctx->hdrBase[p];
		ubo.PlaneAcBase[p] = ctx->acBase[p];
	}
	memcpy(ubo.Dequant, qp.dequant, sizeof(ubo.Dequant));
	memcpy(ctx->decUboBuf.mapped, &ubo, sizeof(ubo));
}

void BindDecode(VMX_VulkanContext* ctx, VkBuffer hdr, VkBuffer ac, VkBuffer dst)
{
	VkDescriptorBufferInfo bi[4] = {
		{ hdr, 0, VK_WHOLE_SIZE },
		{ ac, 0, VK_WHOLE_SIZE },
		{ dst, 0, VK_WHOLE_SIZE },
		{ ctx->decUboBuf.buf, 0, sizeof(DecodeParamsUBO) },
	};
	VkWriteDescriptorSet wd[4] = {};
	for (int i = 0; i < 4; i++)
	{
		wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wd[i].dstSet = ctx->decDescSet;
		wd[i].dstBinding = i;
		wd[i].descriptorCount = 1;
		wd[i].descriptorType = (i < 3) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		wd[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(ctx->device, 4, wd, 0, nullptr);
}

enum EncMode { kEncHost, kEncVram, kEncCopyUsed, kEncCopyFull };

struct EncOut { double wall = 0, dispatch = 0, copy = 0; };

// One encode submit in the given mode. Timestamps: 0 before dispatch, 1 after, 2 after the copy.
bool RunEncode(VMX_VulkanContext* vk, Timer& tm, EncMode mode, VkBuffer src, uint32_t gx, uint32_t gy,
               GpuBuf& vHdr, GpuBuf& vAc, GpuBuf& hHdr, GpuBuf& hAc, const std::vector<VkBufferCopy>& usedRegions, EncOut& o)
{
	if (mode == kEncHost) BindEncode(vk, src, vk->encHdrBuf.buf, vk->encAcBuf.buf);
	else BindEncode(vk, src, vHdr.buf, vAc.buf);

	const double t0 = NowMs();
	Begin(vk);
	VkCommandBuffer cb = vk->cmdBuf;
	tm.Reset(cb);
	vkCmdFillBuffer(cb, vk->encCursorDevBuf.buf, 0, vk->encCursorDevBuf.size, 0);
	Barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
	tm.Mark(cb, 0);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk->encPipeline);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk->encPipeLayout, 0, 1, &vk->encDescSet, 0, nullptr);
	vkCmdDispatch(cb, gx, gy, 1);
	tm.Mark(cb, 1);
	Barrier(cb, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT);
	if (mode == kEncCopyUsed || mode == kEncCopyFull)
	{
		VkBufferCopy hr{ 0, 0, vHdr.size };
		vkCmdCopyBuffer(cb, vHdr.buf, hHdr.buf, 1, &hr);
		if (mode == kEncCopyFull)
		{
			VkBufferCopy ar{ 0, 0, vAc.size };
			vkCmdCopyBuffer(cb, vAc.buf, hAc.buf, 1, &ar);
		}
		else if (!usedRegions.empty())
		{
			vkCmdCopyBuffer(cb, vAc.buf, hAc.buf, static_cast<uint32_t>(usedRegions.size()), usedRegions.data());
		}
		tm.Mark(cb, 2);
		Barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
	}
	else
	{
		tm.Mark(cb, 2);
	}
	VkBufferCopy cc{ 0, 0, vk->encCursorDevBuf.size };
	vkCmdCopyBuffer(cb, vk->encCursorDevBuf.buf, vk->encCursorHostBuf.buf, 1, &cc);
	Barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
	if (!SubmitWait(vk)) return false;
	o.wall = NowMs() - t0;
	uint64_t ts[3] = {};
	if (tm.Read(vk, 3, ts)) { o.dispatch = tm.Ms(ts, 0, 1); o.copy = tm.Ms(ts, 1, 2); }
	return true;
}

struct DecOut { double wall = 0, copy = 0, dispatch = 0; };

// One decode submit. vram=false: shader reads host memory. vram=true: copy used input to VRAM first.
// Timestamps: 0 start, 1 after copy, 2 after dispatch.
bool RunDecode(VMX_VulkanContext* vk, Timer& tm, bool vram, uint32_t gx, uint32_t gy, VkBuffer dst,
               GpuBuf& hHdr, GpuBuf& hAc, GpuBuf& vHdr, GpuBuf& vAc, const std::vector<VkBufferCopy>& usedRegions, DecOut& o)
{
	if (vram) BindDecode(vk, vHdr.buf, vAc.buf, dst);
	else BindDecode(vk, hHdr.buf, hAc.buf, dst);

	const double t0 = NowMs();
	Begin(vk);
	VkCommandBuffer cb = vk->cmdBuf;
	tm.Reset(cb);
	tm.Mark(cb, 0);
	if (vram)
	{
		VkBufferCopy hr{ 0, 0, hHdr.size };
		vkCmdCopyBuffer(cb, hHdr.buf, vHdr.buf, 1, &hr);
		if (!usedRegions.empty())
			vkCmdCopyBuffer(cb, hAc.buf, vAc.buf, static_cast<uint32_t>(usedRegions.size()), usedRegions.data());
		Barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
	}
	tm.Mark(cb, 1);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk->decPipeline);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk->decPipeLayout, 0, 1, &vk->decDescSet, 0, nullptr);
	vkCmdDispatch(cb, gx, gy, 1);
	tm.Mark(cb, 2);
	if (!SubmitWait(vk)) return false;
	o.wall = NowMs() - t0;
	uint64_t ts[3] = {};
	if (tm.Read(vk, 3, ts)) { o.copy = tm.Ms(ts, 0, 1); o.dispatch = tm.Ms(ts, 1, 2); }
	return true;
}

uint32_t Popcnt64(uint64_t m)
{
	uint32_t c = 0;
	while (m) { m &= m - 1; c++; }
	return c;
}

struct Row {
	double usedMB = 0, fullMB = 0;
	EncOut eHost, eVram, eUsed, eFull;
	double entHost = 0, entCopied = 0;
	DecOut dHost, dVram;
	bool encSame = true, decSame = true;
};

bool RunCase(VMX_VulkanContext* vk, Timer& tm, int w, int h, bool alpha, bool noise, int threads, int iters, Row& r)
{
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	std::vector<BYTE> src(imgBytes);
	if (noise) FillNoise(src, w, h, alpha); else FillGraphics(src, w, h, alpha);

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* cpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuDec = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	for (VMX_INSTANCE* i : { cpuEnc, gpuEnc, gpuDec }) VMX_SetThreads(i, threads);

	VkBuffer devIn = VK_NULL_HANDLE, devOutA = VK_NULL_HANDLE, devOutB = VK_NULL_HANDLE, stage = VK_NULL_HANDLE;
	VkDeviceMemory mDevIn = VK_NULL_HANDLE, mDevOutA = VK_NULL_HANDLE, mDevOutB = VK_NULL_HANDLE, mStage = VK_NULL_HANDLE;
	const VkBufferUsageFlags devUse = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	if (!VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devIn, &mDevIn) ||
	    !VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devOutA, &mDevOutA) ||
	    !VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devOutB, &mDevOutB) ||
	    !VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stage, &mStage))
	{ printf("buffer allocation failed\n"); return false; }
	void* sp = nullptr;
	vkMapMemory(vk->device, mStage, 0, imgBytes, 0, &sp);
	memcpy(sp, src.data(), imgBytes);
	VMX_VulkanCopyBufferSync(vk, stage, devIn, imgBytes);

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> sCpu(maxStream), sGpu(maxStream), pix(imgBytes), outA(imgBytes), outB(imgBytes);
	const int planes = alpha ? 4 : 3;

	// Reference CPU bitstream, and one library encode to prepare the context's buffers.
	VMX_SetQuality(cpuEnc, 85);
	memcpy(pix.data(), src.data(), imgBytes);
	if (alpha) VMX_EncodeBGRA(cpuEnc, pix.data(), w * 4, 0); else VMX_EncodeBGRX(cpuEnc, pix.data(), w * 4, 0);
	const int cpuLen = VMX_SaveTo(cpuEnc, sCpu.data(), maxStream);
	VMX_SetQuality(gpuEnc, 85);
	if (VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, static_cast<uint32_t>(w), alpha, sGpu.data(), maxStream) <= 0)
	{ printf("hybrid encode failed\n"); return false; }

	const VkDeviceSize hdrBytes = static_cast<VkDeviceSize>(vk->totalHdrBlocks) * sizeof(VMX_HYBRID_BLOCK_HDR);
	const VkDeviceSize acBytes = static_cast<VkDeviceSize>(vk->totalAcWords) * sizeof(uint32_t);
	const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	const VkBufferUsageFlags sto = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	GpuBuf vHdr, vAc, hHdr, hAc, dHdr, dAc;
	// VRAM targets, host targets with the library's encode memory rule (prefer cached),
	// and host decode inputs with the library's decode memory rule.
	if (!AllocBuf(vk->physDev, vk->device, hdrBytes, sto, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, vHdr) ||
	    !AllocBuf(vk->physDev, vk->device, acBytes, sto, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, vAc) ||
	    !AllocBuf(vk->physDev, vk->device, hdrBytes, sto, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, hHdr) ||
	    !AllocBuf(vk->physDev, vk->device, acBytes, sto, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, hAc) ||
	    !AllocBuf(vk->physDev, vk->device, hdrBytes, sto, hv, 0, true, dHdr) ||
	    !AllocBuf(vk->physDev, vk->device, acBytes, sto, hv, 0, true, dAc))
	{ printf("probe buffer allocation failed\n"); return false; }

	// The encode above moved the instance's adaptive quality; reset it before taking the
	// quantizer for the shader, as every entropy run below does.
	VMX_SetQuality(gpuEnc, 85);
	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(gpuEnc, &qp);
	const uint32_t gx = vk->layout[1].blockCols, gy = static_cast<uint32_t>(qp.alignedHeight >> 3);
	WriteEncodeUbo(vk, gpuEnc, static_cast<uint32_t>(w), alpha);

	// The words each (plane, slice) used, from the cursors of a library-path run.
	EncOut tmp;
	if (!RunEncode(vk, tm, kEncHost, devIn, gx, gy, vHdr, vAc, hHdr, hAc, {}, tmp)) return false;
	std::vector<VkBufferCopy> encUsed;
	{
		const uint32_t* cur = static_cast<const uint32_t*>(vk->encCursorHostBuf.mapped);
		uint64_t words = 0;
		for (int p = 0; p < planes; p++)
			for (uint32_t s = 0; s < vk->sliceCount; s++)
			{
				const uint32_t n = cur[p * vk->sliceCount + s];
				words += n;
				if (!n) continue;
				const VkDeviceSize off = (static_cast<VkDeviceSize>(vk->acBase[p]) + static_cast<VkDeviceSize>(s) * vk->layout[p].sliceAcWordStride) * 4u;
				encUsed.push_back({ off, off, static_cast<VkDeviceSize>(n) * 4u });
			}
		r.usedMB = (hdrBytes + words * 4.0) / (1024.0 * 1024.0);
		r.fullMB = (hdrBytes + acBytes) / (1024.0 * 1024.0);
	}

	auto entropyFrom = [&](GpuBuf& hdr, GpuBuf& ac, double& ms) -> bool {
		VMX_HYBRID_PLANE hp[4] = {};
		for (int p = 0; p < planes; p++)
		{
			hp[p] = vk->layout[p];
			hp[p].blocks = static_cast<VMX_HYBRID_BLOCK_HDR*>(hdr.mapped) + vk->hdrBase[p];
			hp[p].acWords = static_cast<uint32_t*>(ac.mapped) + vk->acBase[p];
		}
		VMX_SetQuality(gpuEnc, 85);
		const double t0 = NowMs();
		if (VMX_EncodeFromCompactBlocks(gpuEnc, hp, planes, 0) != VMX_ERR_OK) return false;
		const int len = VMX_SaveTo(gpuEnc, sGpu.data(), maxStream);
		ms = NowMs() - t0;
		return len == cpuLen && memcmp(sGpu.data(), sCpu.data(), cpuLen) == 0;
	};

	// Decode input: CPU entropy into host memory with the library's decode memory rule, and
	// the used AC range of each (plane, slice) from the block headers.
	VMX_LoadFrom(gpuDec, sCpu.data(), cpuLen);
	std::vector<VkBufferCopy> decUsed;
	{
		VMX_HYBRID_PLANE dp[4] = {};
		for (int p = 0; p < planes; p++)
		{
			dp[p] = vk->layout[p];
			dp[p].blocks = static_cast<VMX_HYBRID_BLOCK_HDR*>(dHdr.mapped) + vk->hdrBase[p];
			dp[p].acWords = static_cast<uint32_t*>(dAc.mapped) + vk->acBase[p];
		}
		if (VMX_DecodeToCompactBlocks(gpuDec, dp, planes) != VMX_ERR_OK) { printf("decode to compact failed\n"); return false; }
		for (int p = 0; p < planes; p++)
		{
			const uint32_t perSlice = dp[p].blockCols * 2u;
			for (uint32_t s = 0; s < vk->sliceCount; s++)
			{
				const uint32_t begin = s * dp[p].sliceAcWordStride;
				uint32_t end = begin;
				for (uint32_t b = 0; b < perSlice; b++)
				{
					const VMX_HYBRID_BLOCK_HDR& hd = dp[p].blocks[s * perSlice + b];
					const uint64_t m = (static_cast<uint64_t>(hd.maskHi) << 32) | (hd.maskLo & ~1u);
					if (!m) continue;
					end = std::max(end, hd.acWordOffset + (Popcnt64(m) + 1u) / 2u);
				}
				if (end > begin)
				{
					const VkDeviceSize off = (static_cast<VkDeviceSize>(vk->acBase[p]) + begin) * 4u;
					decUsed.push_back({ off, off, static_cast<VkDeviceSize>(end - begin) * 4u });
				}
			}
		}
	}
	WriteDecodeUbo(vk, gpuDec, static_cast<uint32_t>(w), alpha);

	std::vector<double> ew[4], ed[4], ec[4], entH, entC, dwA, ddA, dwB, dcB, ddB;
	for (int it = 0; it < iters; it++)
	{
		const EncMode modes[4] = { kEncHost, kEncVram, kEncCopyUsed, kEncCopyFull };
		for (int m = 0; m < 4; m++)
		{
			EncOut o;
			if (!RunEncode(vk, tm, modes[m], devIn, gx, gy, vHdr, vAc, hHdr, hAc, encUsed, o)) return false;
			ew[m].push_back(o.wall); ed[m].push_back(o.dispatch); ec[m].push_back(o.copy);
			double ms = 0;
			if (modes[m] == kEncHost)
			{
				r.encSame = entropyFrom(vk->encHdrBuf, vk->encAcBuf, ms) && r.encSame;
				entH.push_back(ms);
			}
			else if (modes[m] == kEncCopyUsed)
			{
				r.encSame = entropyFrom(hHdr, hAc, ms) && r.encSame;
				entC.push_back(ms);
			}
			else if (modes[m] == kEncCopyFull)
			{
				r.encSame = entropyFrom(hHdr, hAc, ms) && r.encSame;
			}
		}
		DecOut a, b;
		if (!RunDecode(vk, tm, false, gx, gy, devOutA, dHdr, dAc, vHdr, vAc, decUsed, a)) return false;
		if (!RunDecode(vk, tm, true, gx, gy, devOutB, dHdr, dAc, vHdr, vAc, decUsed, b)) return false;
		dwA.push_back(a.wall); ddA.push_back(a.dispatch);
		dwB.push_back(b.wall); dcB.push_back(b.copy); ddB.push_back(b.dispatch);
	}

	// Decode B must give the same pixels as decode A.
	VMX_VulkanCopyBufferSync(vk, devOutA, stage, imgBytes);
	memcpy(outA.data(), sp, imgBytes);
	VMX_VulkanCopyBufferSync(vk, devOutB, stage, imgBytes);
	memcpy(outB.data(), sp, imgBytes);
	r.decSame = memcmp(outA.data(), outB.data(), imgBytes) == 0;
	vkUnmapMemory(vk->device, mStage);

	EncOut* eo[4] = { &r.eHost, &r.eVram, &r.eUsed, &r.eFull };
	for (int m = 0; m < 4; m++) { eo[m]->wall = Median(ew[m]); eo[m]->dispatch = Median(ed[m]); eo[m]->copy = Median(ec[m]); }
	r.entHost = Median(entH); r.entCopied = Median(entC);
	r.dHost.wall = Median(dwA); r.dHost.dispatch = Median(ddA);
	r.dVram.wall = Median(dwB); r.dVram.copy = Median(dcB); r.dVram.dispatch = Median(ddB);

	// Leave the context's descriptor sets pointing at its own buffers for anything that follows.
	BindEncode(vk, devIn, vk->encHdrBuf.buf, vk->encAcBuf.buf);
	BindDecode(vk, vk->decHdrBuf.buf, vk->decAcBuf.buf, devOutA);
	vkDeviceWaitIdle(vk->device);
	for (GpuBuf* g : { &vHdr, &vAc, &hHdr, &hAc, &dHdr, &dAc }) FreeBuf(vk->device, *g);
	vkDestroyBuffer(vk->device, devIn, nullptr); vkFreeMemory(vk->device, mDevIn, nullptr);
	vkDestroyBuffer(vk->device, devOutA, nullptr); vkFreeMemory(vk->device, mDevOutA, nullptr);
	vkDestroyBuffer(vk->device, devOutB, nullptr); vkFreeMemory(vk->device, mDevOutB, nullptr);
	vkDestroyBuffer(vk->device, stage, nullptr); vkFreeMemory(vk->device, mStage, nullptr);
	for (VMX_INSTANCE* i : { cpuEnc, gpuEnc, gpuDec }) VMX_Destroy(i);
	return true;
}

} // namespace split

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
	split::Timer tm;
	tm.Init(vk);
	printf("Vulkan device: %s\nCPU threads per instance: %d, iterations: %d, 4K OMT_SQ Q85, GPU timestamps: %s\n",
	       vk->deviceName, threads, iters, tm.ok ? "yes" : "no (GPU columns read 0)");
	VkPhysicalDeviceProperties pr{};
	vkGetPhysicalDeviceProperties(vk->physDev, &pr);
	if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
		printf("WARNING: software Vulkan device; GPU and transfer times are not GPU speed.\n");

	struct Case { const char* name; bool alpha, noise; };
	const Case cases[] = {
		{ "noise BGRX", false, true },
		{ "noise BGRA", true, true },
		{ "graphics BGRX", false, false },
		{ "graphics BGRA", true, false },
	};
	split::Row rows[4];
	bool allSame = true;
	for (int i = 0; i < 4; i++)
	{
		if (!split::RunCase(vk, tm, 3840, 2160, cases[i].alpha, cases[i].noise, threads, iters, rows[i])) { VMX_VulkanDestroy(vk); return 1; }
		allSame = allSame && rows[i].encSame && rows[i].decSame;
	}

	printf("\n## Encode, 4K, ms per frame (median). Wall = submit to fence; Dispatch/Copy = GPU timestamps\n\n");
	printf("| Case | Used MB | Full MB | A host: wall | A dispatch | B VRAM: wall | B dispatch | C used: wall | C copy | C full: wall | C full copy | Entropy A | Entropy C | Same bitstream |\n");
	printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
	for (int i = 0; i < 4; i++)
	{
		const split::Row& r = rows[i];
		printf("| %s | %.1f | %.1f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s |\n", cases[i].name,
		       r.usedMB, r.fullMB, r.eHost.wall, r.eHost.dispatch, r.eVram.wall, r.eVram.dispatch,
		       r.eUsed.wall, r.eUsed.copy, r.eFull.wall, r.eFull.copy, r.entHost, r.entCopied, r.encSame ? "yes" : "NO");
	}
	printf("\n## Decode, 4K, ms per frame (median)\n\n");
	printf("| Case | A host: wall | A dispatch | B VRAM: wall | B copy | B dispatch | Same pixels |\n");
	printf("|---|---:|---:|---:|---:|---:|---|\n");
	for (int i = 0; i < 4; i++)
	{
		const split::Row& r = rows[i];
		printf("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %s |\n", cases[i].name,
		       r.dHost.wall, r.dHost.dispatch, r.dVram.wall, r.dVram.copy, r.dVram.dispatch, r.decSame ? "yes" : "NO");
	}
	printf("\nA dispatch much longer than B dispatch on noise: the shader is waiting on PCIe writes/reads to host memory.\n");
	printf("B dispatch itself grows a lot on noise: the shader's own work (serial zigzag/compaction) is the cost.\n");
	printf("C wall below A wall: moving the compact data with the copy engine is the faster path.\n");
	tm.Destroy(vk);
	VMX_VulkanDestroy(vk);
	return allSame ? 0 : 1;
}
