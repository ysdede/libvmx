/*
 * MIT License
 *
 * Experiment: entropy coding of the hybrid encode on the GPU.
 *
 * Today the hybrid Vulkan encode runs colour conversion, DCT, quantization and zigzag
 * compaction on the GPU, writes the compact blocks into host memory over PCIe, and runs the
 * Exp-Golomb entropy step on the CPU (VMX_EncodeFromCompactBlocks). This tool tries the
 * entropy step on the GPU as well (vulkan/shaders/vmx_entropy_encode.comp):
 *
 *   A  today: encode shader -> compact blocks in host memory -> CPU entropy -> VMX_SaveTo
 *   G  encode shader -> compact blocks in VRAM -> entropy shader -> slice streams in host
 *      memory -> copy into the instance's slice buffers -> VMX_SaveTo
 *
 * G must give the same bitstream as the CPU encoder; the tool checks every case.
 *
 * It compiles vmx_vulkan.cpp into itself to reach the context's pipelines and buffers; it is
 * a test tool, not part of the library.
 *
 * Usage: vmx_vulkan_gpu_entropy_probe [--threads N] [--iters N] [--device N] [--size 1080|4k]
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "../vulkan/vmx_vulkan.cpp"
#include "gpu_entropy_spv.inl"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace gent {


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

struct alignas(16) EntropyParamsUBO {
	uint32_t SliceCount;
	uint32_t PlaneCount;
	uint32_t DcSliceWords;
	uint32_t AcSliceWords;
	uint32_t DcBase;
	uint32_t AcBase;
	uint32_t Pad0;
	uint32_t Pad1;
	uint32_t PlaneBlockCols[4];
	uint32_t PlaneHdrBase[4];
	uint32_t PlaneAcBase[4];
};

struct EntropyPipe {
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	VkPipelineLayout layout = VK_NULL_HANDLE;
	VkPipeline pipe = VK_NULL_HANDLE;
	VkDescriptorPool pool = VK_NULL_HANDLE;
	VkDescriptorSet set = VK_NULL_HANDLE;
	GpuBuf ubo;
};

bool CreateEntropyPipe(VMX_VulkanContext* vk, EntropyPipe& e)
{
	VkDescriptorSetLayoutBinding b[6] = {};
	for (uint32_t i = 0; i < 6; i++)
	{
		b[i].binding = i;
		b[i].descriptorCount = 1;
		b[i].descriptorType = (i < 5) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	VkDescriptorSetLayoutCreateInfo dci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	dci.bindingCount = 6;
	dci.pBindings = b;
	if (vkCreateDescriptorSetLayout(vk->device, &dci, nullptr, &e.dsl) != VK_SUCCESS) return false;
	VkPipelineLayoutCreateInfo plci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	plci.setLayoutCount = 1;
	plci.pSetLayouts = &e.dsl;
	if (vkCreatePipelineLayout(vk->device, &plci, nullptr, &e.layout) != VK_SUCCESS) return false;
	VkShaderModuleCreateInfo smci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	smci.codeSize = sizeof(kVmxEntropyEncodeSpv);
	smci.pCode = kVmxEntropyEncodeSpv;
	VkShaderModule mod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(vk->device, &smci, nullptr, &mod) != VK_SUCCESS) return false;
	VkComputePipelineCreateInfo cpci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpci.stage.module = mod;
	cpci.stage.pName = "main";
	cpci.layout = e.layout;
	const VkResult r = vkCreateComputePipelines(vk->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &e.pipe);
	vkDestroyShaderModule(vk->device, mod, nullptr);
	if (r != VK_SUCCESS) return false;
	VkDescriptorPoolSize ps[2] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 }, { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 } };
	VkDescriptorPoolCreateInfo pci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pci.maxSets = 1;
	pci.poolSizeCount = 2;
	pci.pPoolSizes = ps;
	if (vkCreateDescriptorPool(vk->device, &pci, nullptr, &e.pool) != VK_SUCCESS) return false;
	VkDescriptorSetAllocateInfo dai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	dai.descriptorPool = e.pool;
	dai.descriptorSetCount = 1;
	dai.pSetLayouts = &e.dsl;
	if (vkAllocateDescriptorSets(vk->device, &dai, &e.set) != VK_SUCCESS) return false;
	return AllocBuf(vk->physDev, vk->device, sizeof(EntropyParamsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true, e.ubo);
}

void DestroyEntropyPipe(VMX_VulkanContext* vk, EntropyPipe& e)
{
	FreeBuf(vk->device, e.ubo);
	if (e.pool) vkDestroyDescriptorPool(vk->device, e.pool, nullptr);
	if (e.pipe) vkDestroyPipeline(vk->device, e.pipe, nullptr);
	if (e.layout) vkDestroyPipelineLayout(vk->device, e.layout, nullptr);
	if (e.dsl) vkDestroyDescriptorSetLayout(vk->device, e.dsl, nullptr);
	e = {};
}

void BindEntropy(VMX_VulkanContext* vk, EntropyPipe& e, VkBuffer hdr, VkBuffer ac, VkBuffer work, VkBuffer out, VkBuffer lens)
{
	VkDescriptorBufferInfo bi[6] = {
		{ hdr, 0, VK_WHOLE_SIZE }, { ac, 0, VK_WHOLE_SIZE }, { work, 0, VK_WHOLE_SIZE },
		{ out, 0, VK_WHOLE_SIZE }, { lens, 0, VK_WHOLE_SIZE }, { e.ubo.buf, 0, sizeof(EntropyParamsUBO) },
	};
	VkWriteDescriptorSet wd[6] = {};
	for (int i = 0; i < 6; i++)
	{
		wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wd[i].dstSet = e.set;
		wd[i].dstBinding = i;
		wd[i].descriptorCount = 1;
		wd[i].descriptorType = (i < 5) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		wd[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(vk->device, 6, wd, 0, nullptr);
}

struct Row {
	double compactMB = 0, streamMB = 0;
	double aWall = 0, aCpu = 0;            // today: GPU wait, CPU entropy + SaveTo
	double gWall = 0, gEnc = 0, gEnt = 0, gCpu = 0; // GPU entropy: GPU wait, encode / entropy dispatch, CPU assembly + SaveTo
	bool same = true;
};

bool RunCase(VMX_VulkanContext* vk, Timer& tm, EntropyPipe& ep, int w, int h, bool alpha, bool noise, int threads, int iters, Row& r)
{
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	std::vector<BYTE> src(imgBytes);
	if (noise) FillNoise(src, w, h, alpha); else FillGraphics(src, w, h, alpha);

	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* cpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_INSTANCE* gpuEnc = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	for (VMX_INSTANCE* i : { cpuEnc, gpuEnc }) VMX_SetThreads(i, threads);

	VkBuffer devIn = VK_NULL_HANDLE, stage = VK_NULL_HANDLE;
	VkDeviceMemory mDevIn = VK_NULL_HANDLE, mStage = VK_NULL_HANDLE;
	const VkBufferUsageFlags devUse = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	if (!VMX_VulkanCreateBuffer(vk, imgBytes, devUse, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devIn, &mDevIn) ||
	    !VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stage, &mStage))
	{ printf("buffer allocation failed\n"); return false; }
	void* sp = nullptr;
	vkMapMemory(vk->device, mStage, 0, imgBytes, 0, &sp);
	memcpy(sp, src.data(), imgBytes);
	VMX_VulkanCopyBufferSync(vk, stage, devIn, imgBytes);

	const int maxStream = static_cast<int>(imgBytes) + 1024 * 1024;
	std::vector<BYTE> sCpu(maxStream), sGpu(maxStream), pix(imgBytes);
	const int planes = alpha ? 4 : 3;

	// Reference CPU bitstream, and one library encode to prepare the context's buffers and the
	// instance's state for VMX_SaveTo.
	VMX_SetQuality(cpuEnc, 85);
	memcpy(pix.data(), src.data(), imgBytes);
	if (alpha) VMX_EncodeBGRA(cpuEnc, pix.data(), w * 4, 0); else VMX_EncodeBGRX(cpuEnc, pix.data(), w * 4, 0);
	const int cpuLen = VMX_SaveTo(cpuEnc, sCpu.data(), maxStream);
	VMX_SetQuality(gpuEnc, 85);
	if (VMX_VulkanEncodeFromDeviceBuffer(vk, gpuEnc, devIn, static_cast<uint32_t>(w), alpha, sGpu.data(), maxStream) <= 0)
	{ printf("hybrid encode failed\n"); return false; }

	const uint32_t slices = vk->sliceCount;
	// The instance's slice stream sizes (vmxcodec.cpp): DC = stride * 16 * 2 bytes, AC = stride * 16 * 4.
	const uint32_t dcSliceWords = static_cast<uint32_t>(gpuEnc->Planes[0].Stride) * 16u * 2u / 4u;
	const uint32_t acSliceWords = static_cast<uint32_t>(gpuEnc->Slices[0]->AC.MaxStreamLength) / 4u;
	const VkDeviceSize streamWords = static_cast<VkDeviceSize>(slices) * (dcSliceWords + acSliceWords);

	const VkDeviceSize hdrBytes = static_cast<VkDeviceSize>(vk->totalHdrBlocks) * sizeof(VMX_HYBRID_BLOCK_HDR);
	const VkDeviceSize acBytes = static_cast<VkDeviceSize>(vk->totalAcWords) * sizeof(uint32_t);
	const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	const VkBufferUsageFlags sto = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	GpuBuf vHdr, vAc, work, out, lens;
	if (!AllocBuf(vk->physDev, vk->device, hdrBytes, sto, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, vHdr) ||
	    !AllocBuf(vk->physDev, vk->device, acBytes, sto, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, vAc) ||
	    !AllocBuf(vk->physDev, vk->device, streamWords * 4u, sto, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, work) ||
	    !AllocBuf(vk->physDev, vk->device, streamWords * 4u, sto, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, out) ||
	    !AllocBuf(vk->physDev, vk->device, (2u * slices + 1u) * 4u, sto, hv, 0, true, lens))
	{ printf("probe buffer allocation failed\n"); return false; }

	// The work buffer starts clear; the entropy shader clears what it used.
	Begin(vk);
	vkCmdFillBuffer(vk->cmdBuf, work.buf, 0, VK_WHOLE_SIZE, 0);
	if (!SubmitWait(vk)) return false;

	VMX_SetQuality(gpuEnc, 85);
	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(gpuEnc, &qp);
	const uint32_t gx = vk->layout[1].blockCols, gy = static_cast<uint32_t>(qp.alignedHeight >> 3);
	WriteEncodeUbo(vk, gpuEnc, static_cast<uint32_t>(w), alpha);

	EntropyParamsUBO eu{};
	eu.SliceCount = slices;
	eu.PlaneCount = static_cast<uint32_t>(planes);
	eu.DcSliceWords = dcSliceWords;
	eu.AcSliceWords = acSliceWords;
	eu.DcBase = 0;
	eu.AcBase = slices * dcSliceWords;
	for (int p = 0; p < 4; p++)
	{
		eu.PlaneBlockCols[p] = vk->layout[p].blockCols;
		eu.PlaneHdrBase[p] = vk->hdrBase[p];
		eu.PlaneAcBase[p] = vk->acBase[p];
	}
	memcpy(ep.ubo.mapped, &eu, sizeof(eu));
	BindEntropy(vk, ep, vHdr.buf, vAc.buf, work.buf, out.buf, lens.buf);

	std::vector<double> aWall, aCpu, gWall, gEnc, gEnt, gCpu;
	for (int it = 0; it < iters; it++)
	{
		// A: today's library path.
		{
			BindEncode(vk, devIn, vk->encHdrBuf.buf, vk->encAcBuf.buf);
			const double t0 = NowMs();
			Begin(vk);
			VkCommandBuffer cb = vk->cmdBuf;
			vkCmdFillBuffer(cb, vk->encCursorDevBuf.buf, 0, vk->encCursorDevBuf.size, 0);
			Barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
			        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
			vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk->encPipeline);
			vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk->encPipeLayout, 0, 1, &vk->encDescSet, 0, nullptr);
			vkCmdDispatch(cb, gx, gy, 1);
			Barrier(cb, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
			        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT);
			VkBufferCopy cc{ 0, 0, vk->encCursorDevBuf.size };
			vkCmdCopyBuffer(cb, vk->encCursorDevBuf.buf, vk->encCursorHostBuf.buf, 1, &cc);
			Barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
			if (!SubmitWait(vk)) return false;
			const double t1 = NowMs();
			VMX_HYBRID_PLANE hp[4] = {};
			for (int p = 0; p < planes; p++)
			{
				hp[p] = vk->layout[p];
				hp[p].blocks = static_cast<VMX_HYBRID_BLOCK_HDR*>(vk->encHdrBuf.mapped) + vk->hdrBase[p];
				hp[p].acWords = static_cast<uint32_t*>(vk->encAcBuf.mapped) + vk->acBase[p];
			}
			VMX_SetQuality(gpuEnc, 85);
			if (VMX_EncodeFromCompactBlocks(gpuEnc, hp, planes, 0) != VMX_ERR_OK) return false;
			const int len = VMX_SaveTo(gpuEnc, sGpu.data(), maxStream);
			const double t2 = NowMs();
			aWall.push_back(t1 - t0); aCpu.push_back(t2 - t1);
			if (len != cpuLen || memcmp(sGpu.data(), sCpu.data(), cpuLen) != 0) { printf("library path differs from CPU\n"); return false; }
			if (it == 0)
			{
				const uint32_t* cur = static_cast<const uint32_t*>(vk->encCursorHostBuf.mapped);
				uint64_t words = 0;
				for (int p = 0; p < planes; p++)
					for (uint32_t s = 0; s < slices; s++) words += cur[p * slices + s];
				r.compactMB = (hdrBytes + words * 4.0) / (1024.0 * 1024.0);
			}
		}
		// G: entropy on the GPU.
		{
			BindEncode(vk, devIn, vHdr.buf, vAc.buf);
			static_cast<uint32_t*>(lens.mapped)[2u * slices] = 0u;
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
			Barrier(cb, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
			        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
			vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ep.pipe);
			vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ep.layout, 0, 1, &ep.set, 0, nullptr);
			vkCmdDispatch(cb, slices, 1, 1);
			tm.Mark(cb, 2);
			Barrier(cb, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
			if (!SubmitWait(vk)) return false;
			const double t1 = NowMs();
			const uint32_t* L = static_cast<const uint32_t*>(lens.mapped);
			if (L[2u * slices] != 0u) { printf("GPU entropy overflow\n"); return false; }
			const BYTE* ob = static_cast<const BYTE*>(out.mapped);
			uint64_t bytes = 0;
			for (uint32_t s = 0; s < slices; s++)
			{
				VMX_SLICE_SET* ss = gpuEnc->Slices[s];
				const uint32_t dcLen = L[2u * s], acLen = L[2u * s + 1u];
				memcpy(ss->DC.Stream, ob + (static_cast<size_t>(s) * dcSliceWords) * 4u, dcLen);
				ss->DC.StreamPos = ss->DC.Stream + dcLen;
				memcpy(ss->AC.Stream, ob + (static_cast<size_t>(eu.AcBase) + static_cast<size_t>(s) * acSliceWords) * 4u, acLen);
				ss->AC.StreamPos = ss->AC.Stream + acLen;
				bytes += dcLen + acLen;
			}
			VMX_SetQuality(gpuEnc, 85);
			const int len = VMX_SaveTo(gpuEnc, sGpu.data(), maxStream);
			const double t2 = NowMs();
			gWall.push_back(t1 - t0); gCpu.push_back(t2 - t1);
			uint64_t ts[3] = {};
			if (tm.Read(vk, 3, ts)) { gEnc.push_back(tm.Ms(ts, 0, 1)); gEnt.push_back(tm.Ms(ts, 1, 2)); }
			const bool same = len == cpuLen && memcmp(sGpu.data(), sCpu.data(), cpuLen) == 0;
			if (!same && r.same)
			{
				size_t d = 0;
				while (d < static_cast<size_t>(std::min(len, cpuLen)) && sGpu[d] == sCpu[d]) d++;
				printf("  %s %s: GPU entropy differs: len %d vs %d, first difference at byte %zu\n",
				       noise ? "noise" : "graphics", alpha ? "BGRA" : "BGRX", len, cpuLen, d);
			}
			r.same = r.same && same;
			r.streamMB = bytes / (1024.0 * 1024.0);
		}
	}
	r.aWall = Median(aWall); r.aCpu = Median(aCpu);
	r.gWall = Median(gWall); r.gCpu = Median(gCpu); r.gEnc = Median(gEnc); r.gEnt = Median(gEnt);

	BindEncode(vk, devIn, vk->encHdrBuf.buf, vk->encAcBuf.buf);
	vkDeviceWaitIdle(vk->device);
	for (GpuBuf* g : { &vHdr, &vAc, &work, &out, &lens }) FreeBuf(vk->device, *g);
	vkUnmapMemory(vk->device, mStage);
	vkDestroyBuffer(vk->device, devIn, nullptr); vkFreeMemory(vk->device, mDevIn, nullptr);
	vkDestroyBuffer(vk->device, stage, nullptr); vkFreeMemory(vk->device, mStage, nullptr);
	for (VMX_INSTANCE* i : { cpuEnc, gpuEnc }) VMX_Destroy(i);
	return true;
}

} // namespace gent

int main(int argc, char** argv)
{
	int threads = 8, iters = 15, device = -1;
	int w = 3840, h = 2160;
	for (int i = 1; i < argc; i++)
	{
		std::string a = argv[i];
		auto next = [&]() { return (i + 1 < argc) ? atoi(argv[++i]) : 0; };
		if (a == "--threads") threads = next();
		else if (a == "--iters") iters = next();
		else if (a == "--device") device = next();
		else if (a == "--size" && i + 1 < argc) { std::string v = argv[++i]; if (v == "1080") { w = 1920; h = 1080; } }
		else { printf("usage: %s [--threads N] [--iters N] [--device N] [--size 1080|4k]\n", argv[0]); return 2; }
	}

	VMX_VulkanContext* vk = VMX_VulkanCreateStandalone(device);
	if (!vk) { printf("SKIP: no Vulkan compute device available\n"); return 0; }
	gent::Timer tm;
	tm.Init(vk);
	gent::EntropyPipe ep;
	if (!gent::CreateEntropyPipe(vk, ep)) { printf("entropy pipeline creation failed\n"); VMX_VulkanDestroy(vk); return 1; }
	printf("Vulkan device: %s\nCPU threads per instance: %d, iterations: %d, %dx%d OMT_SQ Q85, GPU timestamps: %s\n",
	       vk->deviceName, threads, iters, w, h, tm.ok ? "yes" : "no (GPU columns read 0)");
	VkPhysicalDeviceProperties pr{};
	vkGetPhysicalDeviceProperties(vk->physDev, &pr);
	if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
		printf("WARNING: software Vulkan device; GPU times are not GPU speed.\n");

	struct Case { const char* name; bool alpha, noise; };
	const Case cases[] = {
		{ "noise BGRX", false, true },
		{ "noise BGRA", true, true },
		{ "graphics BGRX", false, false },
		{ "graphics BGRA", true, false },
	};
	gent::Row rows[4];
	bool allSame = true;
	for (int i = 0; i < 4; i++)
	{
		if (!gent::RunCase(vk, tm, ep, w, h, cases[i].alpha, cases[i].noise, threads, iters, rows[i]))
		{ gent::DestroyEntropyPipe(vk, ep); VMX_VulkanDestroy(vk); return 1; }
		allSame = allSame && rows[i].same;
	}

	printf("\n## Encode, ms per frame (median). A = today (CPU entropy), G = entropy on the GPU\n\n");
	printf("| Case | Compact MB | Bitstream MB | A GPU wait | A CPU entropy+save | A total | G GPU wait | G encode dispatch | G entropy dispatch | G CPU save | G total | Same bitstream |\n");
	printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
	for (int i = 0; i < 4; i++)
	{
		const gent::Row& r = rows[i];
		printf("| %s | %.1f | %.1f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s |\n", cases[i].name,
		       r.compactMB, r.streamMB, r.aWall, r.aCpu, r.aWall + r.aCpu, r.gWall, r.gEnc, r.gEnt, r.gCpu, r.gWall + r.gCpu,
		       r.same ? "yes" : "NO");
	}
	gent::DestroyEntropyPipe(vk, ep);
	tm.Destroy(vk);
	VMX_VulkanDestroy(vk);
	return allSame ? 0 : 1;
}
