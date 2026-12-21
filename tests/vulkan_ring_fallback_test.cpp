// Tests the CPU entropy fallback of VMX_VulkanEncodeRingWait, which runs when a GPU-coded slice stream
// did not fit the slice capacity. Real content almost never gets there, so the test compiles
// vmx_vulkan.cpp into itself (like vulkan_mem_probe.cpp) and raises the overflow flag the entropy
// shader would have written, between the GPU finishing and the Wait.
//
// What it checks, for a frame the ring was given as a device buffer and as host pixels:
//  - the stream equals the CPU codec's stream for the frame that was submitted, even when the caller
//    has already put the next frame into the source buffer;
//  - the ring stays usable, and its next frame is bit-exact again;
//  - the fallback does not touch the shared context: no Prepare (no device-wide wait, no buffer
//    reallocation) and the context's entropy mode is left on.

#include "../vulkan/vmx_vulkan.cpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void FillFrame(std::vector<BYTE>& bgra, int w, int h, unsigned seed)
{
	bgra.resize(static_cast<size_t>(w) * h * 4u);
	uint32_t s = 12345u + seed * 7919u;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
			s = s * 1664525u + 1013904223u;
			const int n = static_cast<int>((s >> 24) & 0x3F) - 32;
			const int base = (x * 255) / w + static_cast<int>(seed) * 40;
			auto c8 = [](int v) -> BYTE { return static_cast<BYTE>(v < 0 ? 0 : (v > 255 ? 255 : v)); };
			bgra[i + 0] = c8(base + n);
			bgra[i + 1] = c8((y * 255) / h + n);
			bgra[i + 2] = c8(255 - base - (n >> 1));
			bgra[i + 3] = 255;
		}
}

std::vector<BYTE> CpuStream(const std::vector<BYTE>& frame, int w, int h, int quality)
{
	VMX_INSTANCE* ref = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_SetEncodingParameters(ref, 0, 0, 10, 0);
	VMX_SetQuality(ref, quality);
	VMX_EncodeBGRX(ref, const_cast<BYTE*>(frame.data()), w * 4, 0);
	std::vector<BYTE> out(frame.size() + (1 << 20));
	const int len = VMX_SaveTo(ref, out.data(), static_cast<int>(out.size()));
	out.resize(len > 0 ? len : 0);
	VMX_Destroy(ref);
	return out;
}

// Waits for the slot's GPU work, then raises the overflow flag the entropy shader writes.
void ForceOverflow(VMX_VulkanEncodeRing* ring, int slot)
{
	RingSlot& s = ring->slots[slot];
	vkWaitForFences(ring->ctx->device, 1, &s.fence, VK_TRUE, UINT64_MAX);
	InvalidateBuf(ring->ctx->device, s.lensHostBuf);
	static_cast<uint32_t*>(s.lensHostBuf.mapped)[2u * ring->sliceCount] = 1u;
	FlushBuf(ring->ctx->device, s.lensHostBuf);
}

bool Same(const char* what, const BYTE* got, int gotLen, const std::vector<BYTE>& ref)
{
	if (gotLen == static_cast<int>(ref.size()) && memcmp(got, ref.data(), ref.size()) == 0) return true;
	printf("FAIL [%s]: stream differs from the CPU codec (got=%d exp=%zu)\n", what, gotLen, ref.size());
	return false;
}

} // namespace

int main()
{
	// Check non-coherent readback even on desktops where all mappings are coherent.
	// DC slices start at 0, 256, 512. AC slices start at 768, 1280, 1792.
	GpuBuf readback{};
	readback.size = 2304;
	const uint32_t lens[] = { 1, 321, 0, 65, 129, 512 };
	const auto ranges = SliceStreamRanges(64, readback, 3, 256, 512, lens);
	if (ranges.size() != 5 ||
	    ranges[0].offset != 0 || ranges[0].size != 64 ||
	    ranges[1].offset != 512 || ranges[1].size != 192 ||
	    ranges[2].offset != 768 || ranges[2].size != 384 ||
	    ranges[3].offset != 1280 || ranges[3].size != 128 ||
	    ranges[4].offset != 1792 || ranges[4].size != VK_WHOLE_SIZE)
	{
		printf("FAIL: incorrect DC/AC slice invalidation ranges\n");
		return 1;
	}
	VMX_VulkanContext* vk = VMX_VulkanCreateStandalone();
	if (!vk) { printf("SKIP: no Vulkan compute device available\n"); return 0; }
	if (!VMX_VulkanGetGpuEntropy(vk))
	{
		printf("SKIP: GPU entropy not supported on this device\n");
		VMX_VulkanDestroy(vk);
		return 0;
	}

	const int w = 1280, h = 720;
	const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
	const int maxStream = static_cast<int>(imgBytes) + (1 << 20);
	std::vector<BYTE> frameA, frameB;
	FillFrame(frameA, w, h, 1);
	FillFrame(frameB, w, h, 2);
	const std::vector<BYTE> refA = CpuStream(frameA, w, h, 85);
	const std::vector<BYTE> refB = CpuStream(frameB, w, h, 85);
	std::vector<BYTE> out(maxStream);
	bool ok = true;

	// Device buffer holding frame A; the caller replaces it with frame B before the Wait.
	{
		VMX_INSTANCE* enc = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetEncodingParameters(enc, 0, 0, 10, 0);
		VMX_SetQuality(enc, 85);
		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, false, 2, true);
		VkDevice dev = VMX_VulkanGetDevice(vk);
		VkBuffer stage = VK_NULL_HANDLE, devBuf = VK_NULL_HANDLE;
		VkDeviceMemory stageMem = VK_NULL_HANDLE, devMem = VK_NULL_HANDLE;
		bool made = ring &&
			VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stage, &stageMem) &&
			VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBuf, &devMem);
		if (!made) { printf("FAIL: setup\n"); return 1; }
		void* sp = nullptr;
		vkMapMemory(dev, stageMem, 0, imgBytes, 0, &sp);
		auto upload = [&](const std::vector<BYTE>& f) {
			memcpy(sp, f.data(), imgBytes);
			VMX_VulkanCopyBufferSync(vk, stage, devBuf, imgBytes);
		};

		upload(frameA);
		if (!VMX_VulkanEncodeRingSubmitDeviceBuffer(ring, enc, 0, devBuf, static_cast<uint32_t>(w))) { printf("FAIL: submit\n"); return 1; }
		ForceOverflow(ring, 0);
		upload(frameB); // the producer has moved on to the next frame
		VMX_VulkanTiming tm{};
		int len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream, nullptr, &tm);
		ok &= Same("device buffer overflow", out.data(), len, refA);
		if (tm.gpuEntropy) { printf("FAIL [device buffer overflow]: timing still reports GPU entropy\n"); ok = false; }
		if (vk->prepW != 0 || vk->prepH != 0)
		{
			printf("FAIL [device buffer overflow]: the fallback prepared the shared context (%dx%d)\n", vk->prepW, vk->prepH);
			ok = false;
		}
		if (!vk->gpuEntropy) { printf("FAIL [device buffer overflow]: the context's entropy mode was left off\n"); ok = false; }

		// The ring still works: frame B through the normal GPU path.
		if (!VMX_VulkanEncodeRingSubmitDeviceBuffer(ring, enc, 0, devBuf, static_cast<uint32_t>(w))) { printf("FAIL: submit 2\n"); return 1; }
		len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream, nullptr, &tm);
		ok &= Same("frame after a fallback", out.data(), len, refB);
		if (!tm.gpuEntropy) { printf("FAIL [frame after a fallback]: expected the GPU entropy path again\n"); ok = false; }

		vkUnmapMemory(dev, stageMem);
		VMX_VulkanDestroyEncodeRing(ring);
		vkDestroyBuffer(dev, devBuf, nullptr); vkFreeMemory(dev, devMem, nullptr);
		vkDestroyBuffer(dev, stage, nullptr); vkFreeMemory(dev, stageMem, nullptr);
		VMX_Destroy(enc);
		if (ok) printf("PASS %-32s %dx%d (frame A coded although the buffer holds B)\n", "RingFallback_DeviceBuffer", w, h);
	}

	// Host pixels (the ring's own staging copy).
	{
		VMX_INSTANCE* enc = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetEncodingParameters(enc, 0, 0, 10, 0);
		VMX_SetQuality(enc, 85);
		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, false, 2, true);
		if (!ring) { printf("FAIL: setup\n"); return 1; }
		bool ok2 = VMX_VulkanEncodeRingSubmitHost(ring, enc, 0, frameA.data(), 0);
		ForceOverflow(ring, 0);
		int len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream);
		ok2 = ok2 && Same("host overflow", out.data(), len, refA);
		ok2 = ok2 && VMX_VulkanEncodeRingSubmitHost(ring, enc, 0, frameB.data(), 0);
		len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream);
		ok2 = ok2 && Same("host frame after a fallback", out.data(), len, refB);
		VMX_VulkanDestroyEncodeRing(ring);
		VMX_Destroy(enc);
		if (ok2) printf("PASS %-32s %dx%d\n", "RingFallback_HostPixels", w, h);
		ok &= ok2;
	}

	// 10-bit PA16 device buffer overflow fallback (reads back slot's own compact blocks, source replaced before Wait).
	{
		const uint32_t strideBytes = static_cast<uint32_t>(w) * 2u;
		const size_t pa16Bytes = static_cast<size_t>(strideBytes) * h * 3u;
		const int pa16MaxStream = static_cast<int>(pa16Bytes) + (2 << 20);
		auto makePa16 = [&](unsigned seed) {
			std::vector<BYTE> b(pa16Bytes);
			uint32_t s = 0xCAFEBABEu + seed * 3571u;
			for (size_t i = 0; i < pa16Bytes; i += 2)
			{
				s = s * 1664525u + 1013904223u;
				uint16_t v = static_cast<uint16_t>((s >> 16) & 0xFFC0u);
				b[i] = static_cast<BYTE>(v & 0xFFu);
				b[i + 1] = static_cast<BYTE>(v >> 8);
			}
			return b;
		};
		std::vector<BYTE> paA = makePa16(1), paB = makePa16(2);
		auto cpuPa16 = [&](const std::vector<BYTE>& f) {
			VMX_INSTANCE* ref = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
			VMX_SetEncodingParameters(ref, 0, 0, 10, 0);
			VMX_SetQuality(ref, 85);
			VMX_EncodePA16(ref, const_cast<BYTE*>(f.data()), static_cast<int>(strideBytes), 0);
			std::vector<BYTE> o(pa16MaxStream);
			int len = VMX_SaveTo(ref, o.data(), pa16MaxStream);
			o.resize(len > 0 ? len : 0);
			VMX_Destroy(ref);
			return o;
		};
		const std::vector<BYTE> refPaA = cpuPa16(paA), refPaB = cpuPa16(paB);
		std::vector<BYTE> paOut(pa16MaxStream);

		VMX_INSTANCE* enc = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetEncodingParameters(enc, 0, 0, 10, 0);
		VMX_SetQuality(enc, 85);
		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, true, 2, false);
		VkDevice dev = VMX_VulkanGetDevice(vk);
		VkBuffer stage = VK_NULL_HANDLE, devBuf = VK_NULL_HANDLE;
		VkDeviceMemory stageMem = VK_NULL_HANDLE, devMem = VK_NULL_HANDLE;
		bool ok3 = ring &&
			VMX_VulkanCreateBuffer(vk, pa16Bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stage, &stageMem) &&
			VMX_VulkanCreateBuffer(vk, pa16Bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &devBuf, &devMem);
		if (ok3)
		{
			void* sp = nullptr;
			vkMapMemory(dev, stageMem, 0, pa16Bytes, 0, &sp);
			auto upload = [&](const std::vector<BYTE>& f) {
				memcpy(sp, f.data(), pa16Bytes);
				VMX_VulkanCopyBufferSync(vk, stage, devBuf, pa16Bytes);
			};
			upload(paA);
			ok3 = ok3 && VMX_VulkanEncodeRingSubmitP216DeviceBuffer(ring, enc, 0, devBuf, strideBytes);
			ForceOverflow(ring, 0);
			upload(paB);
			VMX_VulkanTiming tm{};
			int len = VMX_VulkanEncodeRingWait(ring, enc, 0, paOut.data(), pa16MaxStream, nullptr, &tm);
			ok3 = ok3 && Same("PA16 device buffer overflow", paOut.data(), len, refPaA) && !tm.gpuEntropy;
			ok3 = ok3 && VMX_VulkanEncodeRingSubmitP216DeviceBuffer(ring, enc, 0, devBuf, strideBytes);
			len = VMX_VulkanEncodeRingWait(ring, enc, 0, paOut.data(), pa16MaxStream, nullptr, &tm);
			ok3 = ok3 && Same("PA16 frame after fallback", paOut.data(), len, refPaB) && tm.gpuEntropy;
			vkUnmapMemory(dev, stageMem);
		}
		VMX_VulkanDestroyEncodeRing(ring);
		if (devBuf) vkDestroyBuffer(dev, devBuf, nullptr);
		if (devMem) vkFreeMemory(dev, devMem, nullptr);
		if (stage) vkDestroyBuffer(dev, stage, nullptr);
		if (stageMem) vkFreeMemory(dev, stageMem, nullptr);
		VMX_Destroy(enc);
		if (ok3) printf("PASS %-32s %dx%d (PA16 frame A coded although buffer holds B)\n", "RingFallback_PA16_Device", w, h);
		ok &= ok3;
	}

	// Exercise CPU overflow recovery for both chroma orders and all NV staging modes.
	for (int order = 0; order < 2; ++order)
	{
		const uint32_t sy = w + 16, suv = w + 32, uv = sy * h + 16;
		const size_t bytes = uv + static_cast<size_t>(suv) * (h / 2);
		std::vector<BYTE> input(bytes, 0xA5);
		for (int y = 0; y < h; ++y)
			for (int x = 0; x < w; ++x) input[y * sy + x] = frameA[(y * w + x) * 4];
		for (int y = 0; y < h / 2; ++y)
			for (int x = 0; x < w; ++x) input[uv + y * suv + x] = frameA[(y * w + x) * 4 + 1];
		VMX_INSTANCE* ref = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetEncodingParameters(ref, 0, 0, 10, 0);
		VMX_SetQuality(ref, 85);
		VMX_ERR err = order ? VMX_EncodeNV21(ref, input.data(), sy, input.data() + uv, suv, 0)
		                    : VMX_EncodeNV12(ref, input.data(), sy, input.data() + uv, suv, 0);
		std::vector<BYTE> expected(maxStream);
		int n = err == VMX_ERR_OK ? VMX_SaveTo(ref, expected.data(), maxStream) : 0;
		expected.resize(n > 0 ? n : 0);
		VMX_Destroy(ref);
		VMX_INSTANCE* enc = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetEncodingParameters(enc, 0, 0, 10, 0);
		VMX_SetQuality(enc, 85);
		VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, enc, false, 2, true);
		VkDevice dev = VMX_VulkanGetDevice(vk);
		VkBuffer stage = VK_NULL_HANDLE, device = VK_NULL_HANDLE;
		VkDeviceMemory sm = VK_NULL_HANDLE, dm = VK_NULL_HANDLE;
		bool good = n > 0 && ring &&
			VMX_VulkanCreateBuffer(vk, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stage, &sm) &&
			VMX_VulkanCreateBuffer(vk, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &device, &dm);
		if (good)
		{
			void* ptr = nullptr;
			good = vkMapMemory(dev, sm, 0, bytes, 0, &ptr) == VK_SUCCESS;
			if (good)
			{
				memcpy(ptr, input.data(), bytes);
				vkUnmapMemory(dev, sm);
				good = VMX_VulkanCopyBufferSync(vk, stage, device, bytes);
			}
			for (int mode = 0; good && mode < 4; ++mode)
			{
				// mode 0: device buffer -> RingReadbackCompactBlocks
				// mode 1: copied host pixels (ReBAR -> RingReadbackCompactBlocks; non-ReBAR -> host re-encode)
				// mode 2: mapped host pixels (ReBAR -> RingReadbackCompactBlocks; non-ReBAR -> host re-encode)
				// mode 3: mapped host pixels forcing unified-memory host re-encode path even on discrete ReBAR GPUs
				const bool savedIntegrated = vk->isIntegratedGpu;
				if (mode >= 2)
				{
					BYTE* mapped = VMX_VulkanEncodeRingMapHostInput(ring, 0);
					if (!mapped) { good = false; break; }
					memcpy(mapped, input.data(), bytes);
				}
				good = mode == 0
					? VMX_VulkanEncodeRingSubmitNV12DeviceBuffer(ring, enc, 0, device, sy, suv, uv, order != 0)
					: VMX_VulkanEncodeRingSubmitNV12Host(ring, enc, 0, mode == 1 ? input.data() : nullptr, sy, suv, uv, order != 0);
				if (!good) break;
				ForceOverflow(ring, 0);
				if (mode == 3) vk->isIntegratedGpu = true;
				VMX_VulkanTiming tm{};
				int len = VMX_VulkanEncodeRingWait(ring, enc, 0, out.data(), maxStream, nullptr, &tm);
				vk->isIntegratedGpu = savedIntegrated;
				good = Same("NV overflow", out.data(), len, expected) && !tm.gpuEntropy;
			}
		}
		if (ring) VMX_VulkanDestroyEncodeRing(ring);
		if (device) vkDestroyBuffer(dev, device, nullptr);
		if (dm) vkFreeMemory(dev, dm, nullptr);
		if (stage) vkDestroyBuffer(dev, stage, nullptr);
		if (sm) vkFreeMemory(dev, sm, nullptr);
		VMX_Destroy(enc);
		printf("%s RingFallback_%s (device, copied and mapped input)\n", good ? "PASS" : "FAIL", order ? "NV21" : "NV12");
		ok &= good;
	}
	VMX_VulkanDestroy(vk);
	return ok ? 0 : 1;
}
