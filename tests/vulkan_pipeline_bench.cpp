/*
 * MIT License
 *
 * Pipelined (multi-frame in-flight) & multi-channel (1/2/4/8x 4K) Vulkan GPU-entropy
 * benchmark for libvmx using the public VMX_VulkanEncodeRing API.
 *
 * Part A: Single-stream throughput (RAM-source and GPU-resident), comparing:
 *   - CPU (8 threads) from RAM
 *   - RAM Sync d=1       (VMX_VulkanEncodeRing depth=1, SubmitHost with memcpy)
 *   - RAM Pipe d=3       (VMX_VulkanEncodeRing depth=3, SubmitHost with memcpy)
 *   - RAM ZeroCopy d=3   (VMX_VulkanEncodeRing depth=3, producer writes MapHostInput directly)
 *   - GPU Sync d=1       (VMX_VulkanEncodeRing depth=1, SubmitDeviceBuffer)
 *   - GPU Pipe d=3       (VMX_VulkanEncodeRing depth=3, SubmitDeviceBuffer)
 *
 * Part B: Multi-channel concurrent 4K scaling (1, 2, 4, 8 streams sharing one VMX_VulkanContext):
 *   - CPU multi-channel  (host hardware threads split across channels)
 *   - RAM Pipe           (per-channel VMX_VulkanEncodeRing depth=2, SubmitHost)
 *   - GPU-Res Pipe       (per-channel VMX_VulkanEncodeRing depth=2, SubmitDeviceBuffer)
 *
 * Every case verifies bit-exactness against the CPU encoder across a 4-frame rotating pool
 * (~132 MB at 4K, exceeding typical L3 caches).
 */
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#include "vmxcodec.h"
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

double NowMs()
{
	using clk = std::chrono::steady_clock;
	return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

double g_cyclesPerMs = 0.0;

void CalibrateCycles()
{
#if defined(_WIN32)
	ULONG64 c0 = 0, c1 = 0;
	QueryProcessCycleTime(GetCurrentProcess(), &c0);
	const double t0 = NowMs();
	volatile uint64_t spin = 0;
	while (NowMs() - t0 < 25.0)
	{
		for (int i = 0; i < 10000; i++) spin += static_cast<uint64_t>(i) * 2654435761ull;
	}
	const double dt = NowMs() - t0;
	QueryProcessCycleTime(GetCurrentProcess(), &c1);
	g_cyclesPerMs = (dt > 0.0 && c1 > c0) ? static_cast<double>(c1 - c0) / dt : 1.0;
#endif
}

double ProcessCpuMs()
{
#if defined(_WIN32)
	ULONG64 c = 0;
	if (!QueryProcessCycleTime(GetCurrentProcess(), &c) || g_cyclesPerMs <= 0.0) return 0.0;
	return static_cast<double>(c) / g_cyclesPerMs;
#else
	timespec ts{};
	clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
	return ts.tv_sec * 1000.0 + ts.tv_nsec / 1.0e6;
#endif
}

enum ContentKind { kGraphics, kCamera, kMixed, kNoise };
const char* kContentNames[] = { "graphics", "camera", "mixed", "noise" };

inline BYTE Clamp8(int v) { return static_cast<BYTE>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

void FillFrame(std::vector<BYTE>& p, int w, int h, bool alpha, ContentKind kind, uint32_t seed)
{
	uint32_t s = 0x13579BDFu ^ (seed * 2654435761u);
	auto next = [&]() { s = s * 1664525u + 1013904223u; return s; };
	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			BYTE* px = &p[(static_cast<size_t>(y) * w + x) * 4u];
			int b = 0, g = 0, r = 0, a = 255;
			if (kind == kGraphics)
			{
				b = 24; g = 20; r = 32; a = alpha ? 0 : 255;
				const int shift = static_cast<int>((seed * 16u) % 64u);
				const bool lowerThird = y > h * 7 / 10 && y < h * 17 / 20 && x > w / 12 && x < w * 3 / 4;
				const bool bars = y < h / 10;
				if (bars)
				{
					int bar = ((x + shift) * 7) / w;
					b = (bar & 1) ? 235 : 16; g = (bar & 2) ? 235 : 16; r = (bar & 4) ? 235 : 16; a = 255;
				}
				else if (lowerThird)
				{
					b = 120; g = 60; r = 10; a = 230;
					int cx = (x + shift) % 24, cy = (y - h * 7 / 10) % 40;
					if (cy > 8 && cy < 30 && (cx == 3 || cx == 4 || cy == 9 || cy == 19)) { b = g = r = 250; a = 255; }
				}
			}
			else if (kind == kCamera)
			{
				int n1 = static_cast<int>((next() >> 28) & 7u) - 3;
				int n2 = static_cast<int>((next() >> 28) & 7u) - 3;
				int n3 = static_cast<int>((next() >> 28) & 7u) - 3;
				b = Clamp8((x * 200) / w + 25 + static_cast<int>(seed * 5) + n1);
				g = Clamp8((y * 190) / h + 30 + n2);
				r = Clamp8(((x + y) * 160) / (w + h) + 40 + n3);
				a = alpha ? Clamp8((x * 255) / w) : 255;
			}
			else if (kind == kMixed)
			{
				uint32_t v = next();
				bool patch = ((x / 64 + y / 64 + static_cast<int>(seed)) & 1) == 0;
				if (patch)
				{
					b = static_cast<int>(v >> 24); g = static_cast<int>((v >> 16) & 255); r = static_cast<int>((v >> 8) & 255);
				}
				else
				{
					b = (x * 255) / w; g = (y * 255) / h; r = 128;
				}
				a = alpha ? static_cast<int>(v & 255) : 255;
			}
			else // kNoise
			{
				uint32_t v = next();
				b = static_cast<int>(v >> 24); g = static_cast<int>((v >> 16) & 255); r = static_cast<int>((v >> 8) & 255);
				a = alpha ? static_cast<int>(next() >> 24) : 255;
			}
			px[0] = static_cast<BYTE>(b); px[1] = static_cast<BYTE>(g); px[2] = static_cast<BYTE>(r); px[3] = static_cast<BYTE>(a);
		}
	}
}

struct DevicePool {
	VkDevice dev = VK_NULL_HANDLE;
	std::vector<VkBuffer> bufs;
	std::vector<VkDeviceMemory> mems;

	bool Create(VMX_VulkanContext* vk, const std::vector<std::vector<BYTE>>& hostPool)
	{
		dev = VMX_VulkanGetDevice(vk);
		const size_t imgBytes = hostPool[0].size();
		const size_t count = hostPool.size();
		bufs.assign(count, VK_NULL_HANDLE);
		mems.assign(count, VK_NULL_HANDLE);

		VkBuffer stageBuf = VK_NULL_HANDLE;
		VkDeviceMemory stageMem = VK_NULL_HANDLE;
		if (!VMX_VulkanCreateBuffer(vk, imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		                            &stageBuf, &stageMem))
			return false;

		void* sp = nullptr;
		if (vkMapMemory(dev, stageMem, 0, imgBytes, 0, &sp) != VK_SUCCESS)
		{
			vkDestroyBuffer(dev, stageBuf, nullptr);
			vkFreeMemory(dev, stageMem, nullptr);
			return false;
		}
		bool ok = true;
		for (size_t i = 0; i < count && ok; i++)
		{
			ok = VMX_VulkanCreateBuffer(vk, imgBytes,
			                            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &bufs[i], &mems[i]);
			if (ok)
			{
				memcpy(sp, hostPool[i].data(), imgBytes);
				ok = VMX_VulkanCopyBufferSync(vk, stageBuf, bufs[i], imgBytes);
			}
		}
		vkUnmapMemory(dev, stageMem);
		vkDestroyBuffer(dev, stageBuf, nullptr);
		vkFreeMemory(dev, stageMem, nullptr);
		if (!ok) Destroy();
		return ok;
	}

	void Destroy()
	{
		if (!dev) return;
		for (size_t i = 0; i < bufs.size(); i++)
		{
			if (bufs[i]) vkDestroyBuffer(dev, bufs[i], nullptr);
			if (mems[i]) vkFreeMemory(dev, mems[i], nullptr);
		}
		bufs.clear();
		mems.clear();
	}
};

struct PerfRes {
	double wallMs = 0.0;
	double cpuMs = 0.0;
	bool exact = true;
};

PerfRes RunCpuStream(int w, int h, bool alpha, const std::vector<std::vector<BYTE>>& pool,
                     const std::vector<std::vector<BYTE>>& refs, int threads, int frames)
{
	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* vmx = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_SetThreads(vmx, threads);
	std::vector<BYTE> out(static_cast<size_t>(w) * h * 4u + (1 << 20));
	// Warmup + bit-exact verification pass outside the timed window
	PerfRes r{};
	for (int i = 0; i < 4; i++)
	{
		VMX_SetQuality(vmx, 85);
		if (alpha) VMX_EncodeBGRA(vmx, const_cast<BYTE*>(pool[i & 3].data()), w * 4, 0);
		else VMX_EncodeBGRX(vmx, const_cast<BYTE*>(pool[i & 3].data()), w * 4, 0);
		int len = VMX_SaveTo(vmx, out.data(), static_cast<int>(out.size()));
		if (len != static_cast<int>(refs[i & 3].size()) || memcmp(out.data(), refs[i & 3].data(), len) != 0) r.exact = false;
	}
	const double c0 = ProcessCpuMs();
	const double t0 = NowMs();
	for (int i = 0; i < frames; i++)
	{
		const int p = i & 3;
		VMX_SetQuality(vmx, 85);
		if (alpha) VMX_EncodeBGRA(vmx, const_cast<BYTE*>(pool[p].data()), w * 4, 0);
		else VMX_EncodeBGRX(vmx, const_cast<BYTE*>(pool[p].data()), w * 4, 0);
		int len = VMX_SaveTo(vmx, out.data(), static_cast<int>(out.size()));
		if (len != static_cast<int>(refs[p].size())) r.exact = false;
	}
	r.wallMs = (NowMs() - t0) / frames;
	r.cpuMs = (ProcessCpuMs() - c0) / frames;
	VMX_Destroy(vmx);
	return r;
}

// mode 0 = GPU-resident (SubmitDeviceBuffer)
// mode 1 = RAM-source with CPU memcpy into staging (SubmitHost)
// mode 2 = RAM-source zero-copy staging (producer wrote MapHostInput directly, SubmitHost(..., nullptr))
PerfRes RunRingStream(VMX_VulkanContext* vk, int w, int h, bool alpha,
                      const std::vector<std::vector<BYTE>>& hostPool,
                      const DevicePool& devPool,
                      const std::vector<std::vector<BYTE>>& refs,
                      int depth, int mode, int frames)
{
	VMX_SIZE sz{ w, h };
	VMX_INSTANCE* vmx = VMX_Create(sz, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
	VMX_SetThreads(vmx, 1);
	VMX_SetQuality(vmx, 85);

	const bool useHost = (mode != 0);
	VMX_VulkanEncodeRing* ring = VMX_VulkanCreateEncodeRing(vk, vmx, alpha, depth, useHost);
	if (!ring)
	{
		VMX_Destroy(vmx);
		return { -1.0, -1.0, false };
	}

	if (mode == 2)
	{
		const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
		for (int s = 0; s < depth; s++)
		{
			BYTE* p = VMX_VulkanEncodeRingMapHostInput(ring, s);
			if (p) memcpy(p, hostPool[s & 3].data(), imgBytes);
		}
	}

	std::vector<BYTE> out(static_cast<size_t>(w) * h * 4u + (1 << 20));
	std::vector<int> slotRef(depth, -1);

	auto runLoop = [&](int count, bool checkExact) -> bool {
		bool ok = true;
		auto waitSlot = [&](int slot) {
			if (slotRef[slot] < 0) return;
			const int refIdx = slotRef[slot];
			slotRef[slot] = -1;
			int len = VMX_VulkanEncodeRingWait(ring, vmx, slot, out.data(), static_cast<int>(out.size()));
			if (checkExact)
			{
				if (len != static_cast<int>(refs[refIdx].size()) || memcmp(out.data(), refs[refIdx].data(), len) != 0)
					ok = false;
			}
			else if (len != static_cast<int>(refs[refIdx].size()))
			{
				ok = false;
			}
		};
		for (int i = 0; i < count; i++)
		{
			const int slot = i % depth;
			waitSlot(slot);
			const int fIdx = (mode == 2) ? (slot & 3) : (i & 3);
			VMX_SetQuality(vmx, 85);
			bool sub = false;
			if (mode == 0)
				sub = VMX_VulkanEncodeRingSubmitDeviceBuffer(ring, vmx, slot, devPool.bufs[fIdx], static_cast<uint32_t>(w));
			else if (mode == 1)
				sub = VMX_VulkanEncodeRingSubmitHost(ring, vmx, slot, hostPool[fIdx].data(), 0);
			else
				sub = VMX_VulkanEncodeRingSubmitHost(ring, vmx, slot, nullptr, 0);
			if (!sub) { ok = false; break; }
			slotRef[slot] = fIdx;
		}
		for (int i = 0; i < depth; i++) waitSlot((count + i) % depth);
		return ok;
	};

	// Warmup + bit-exact verification across all rotating frames BEFORE the timed window
	PerfRes r{};
	r.exact = runLoop(depth + 4, true);
	const double c0 = ProcessCpuMs();
	const double t0 = NowMs();
	r.exact = runLoop(frames, false) && r.exact;
	r.wallMs = (NowMs() - t0) / frames;
	r.cpuMs = (ProcessCpuMs() - c0) / frames;

	VMX_VulkanDestroyEncodeRing(ring);
	VMX_Destroy(vmx);
	return r;
}

struct MultiRes {
	double totalFps = 0.0;
	double perChFps = 0.0;
	double cpuCores = 0.0;
	bool exact = true;
};

MultiRes RunMultiChannelCpu(int channels, int w, int h, bool alpha,
                            const std::vector<std::vector<BYTE>>& pool,
                            const std::vector<std::vector<BYTE>>& refs, int framesPerCh)
{
	const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
	const int tPerCh = std::max(1, hw / channels);
	std::vector<VMX_INSTANCE*> insts(channels);
	for (int c = 0; c < channels; c++)
	{
		insts[c] = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetThreads(insts[c], tPerCh);
	}
	std::atomic<bool> allExact{ true };
	std::atomic<int> readyCount{ 0 };
	std::atomic<bool> go{ false };

	auto worker = [&](int ch) {
		std::vector<BYTE> out(static_cast<size_t>(w) * h * 4u + (1 << 20));
		for (int i = 0; i < 4; i++)
		{
			const int p = (ch + i) & 3;
			VMX_SetQuality(insts[ch], 85);
			if (alpha) VMX_EncodeBGRA(insts[ch], const_cast<BYTE*>(pool[p].data()), w * 4, 0);
			else VMX_EncodeBGRX(insts[ch], const_cast<BYTE*>(pool[p].data()), w * 4, 0);
			int len = VMX_SaveTo(insts[ch], out.data(), static_cast<int>(out.size()));
			if (len != static_cast<int>(refs[p].size()) || memcmp(out.data(), refs[p].data(), len) != 0)
				allExact.store(false, std::memory_order_relaxed);
		}
		readyCount.fetch_add(1);
		while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
		for (int i = 0; i < framesPerCh; i++)
		{
			const int p = (ch + i) & 3;
			VMX_SetQuality(insts[ch], 85);
			if (alpha) VMX_EncodeBGRA(insts[ch], const_cast<BYTE*>(pool[p].data()), w * 4, 0);
			else VMX_EncodeBGRX(insts[ch], const_cast<BYTE*>(pool[p].data()), w * 4, 0);
			int len = VMX_SaveTo(insts[ch], out.data(), static_cast<int>(out.size()));
			if (len != static_cast<int>(refs[p].size()))
				allExact.store(false, std::memory_order_relaxed);
		}
	};

	std::vector<std::thread> ths;
	for (int c = 0; c < channels; c++) ths.emplace_back(worker, c);
	while (readyCount.load() < channels) std::this_thread::sleep_for(std::chrono::milliseconds(1));
	const double c0 = ProcessCpuMs();
	const double t0 = NowMs();
	go.store(true, std::memory_order_release);
	for (auto& th : ths) th.join();
	const double wallMs = NowMs() - t0;
	const double cpuMs = ProcessCpuMs() - c0;
	for (auto* v : insts) VMX_Destroy(v);

	MultiRes r{};
	r.totalFps = (channels * framesPerCh) / (wallMs / 1000.0);
	r.perChFps = framesPerCh / (wallMs / 1000.0);
	r.cpuCores = cpuMs / wallMs;
	r.exact = allExact.load();
	return r;
}

MultiRes RunMultiChannelRing(VMX_VulkanContext* vk, int channels, int w, int h, bool alpha,
                             const std::vector<std::vector<BYTE>>& hostPool,
                             const DevicePool& devPool,
                             const std::vector<std::vector<BYTE>>& refs,
                             int depth, bool hostMode, int framesPerCh)
{
	std::vector<VMX_INSTANCE*> insts(channels, nullptr);
	std::vector<VMX_VulkanEncodeRing*> rings(channels, nullptr);
	for (int c = 0; c < channels; c++)
	{
		insts[c] = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetThreads(insts[c], 1);
		VMX_SetQuality(insts[c], 85);
		rings[c] = VMX_VulkanCreateEncodeRing(vk, insts[c], alpha, depth, hostMode);
		if (!rings[c])
		{
			for (int k = 0; k <= c; k++) { VMX_VulkanDestroyEncodeRing(rings[k]); VMX_Destroy(insts[k]); }
			return { 0, 0, 0, false };
		}
	}

	std::atomic<bool> allExact{ true };
	std::atomic<int> readyCount{ 0 };
	std::atomic<bool> go{ false };

	auto worker = [&](int ch) {
		std::vector<BYTE> out(static_cast<size_t>(w) * h * 4u + (1 << 20));
		std::vector<int> slotRef(depth, -1);
		auto run = [&](int cnt, bool chk) {
			auto waitSlot = [&](int slot) {
				if (slotRef[slot] < 0) return;
				const int refIdx = slotRef[slot];
				slotRef[slot] = -1;
				int len = VMX_VulkanEncodeRingWait(rings[ch], insts[ch], slot, out.data(), static_cast<int>(out.size()));
				if (chk)
				{
					if (len != static_cast<int>(refs[refIdx].size()) || memcmp(out.data(), refs[refIdx].data(), len) != 0)
						allExact.store(false, std::memory_order_relaxed);
				}
				else if (len != static_cast<int>(refs[refIdx].size()))
				{
					allExact.store(false, std::memory_order_relaxed);
				}
			};
			for (int i = 0; i < cnt; i++)
			{
				const int slot = i % depth;
				waitSlot(slot);
				const int fIdx = (ch + i) & 3;
				VMX_SetQuality(insts[ch], 85);
				bool sub = hostMode
					? VMX_VulkanEncodeRingSubmitHost(rings[ch], insts[ch], slot, hostPool[fIdx].data(), 0)
					: VMX_VulkanEncodeRingSubmitDeviceBuffer(rings[ch], insts[ch], slot, devPool.bufs[fIdx], static_cast<uint32_t>(w));
				if (!sub) { allExact.store(false, std::memory_order_relaxed); break; }
				slotRef[slot] = fIdx;
			}
			for (int i = 0; i < depth; i++) waitSlot((cnt + i) % depth);
		};
		run(depth + 4, true);
		readyCount.fetch_add(1);
		while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
		run(framesPerCh, false);
	};

	std::vector<std::thread> ths;
	for (int c = 0; c < channels; c++) ths.emplace_back(worker, c);
	while (readyCount.load() < channels) std::this_thread::sleep_for(std::chrono::milliseconds(1));
	const double c0 = ProcessCpuMs();
	const double t0 = NowMs();
	go.store(true, std::memory_order_release);
	for (auto& th : ths) th.join();
	const double wallMs = NowMs() - t0;
	const double cpuMs = ProcessCpuMs() - c0;

	for (int c = 0; c < channels; c++) { VMX_VulkanDestroyEncodeRing(rings[c]); VMX_Destroy(insts[c]); }

	MultiRes r{};
	r.totalFps = (channels * framesPerCh) / (wallMs / 1000.0);
	r.perChFps = framesPerCh / (wallMs / 1000.0);
	r.cpuCores = cpuMs / wallMs;
	r.exact = allExact.load();
	return r;
}

} // namespace

int main(int argc, char** argv)
{
	int deviceIndex = -1;
	int frames1080 = 80;
	int frames4k = 48;
	int chFrames = 32;

	for (int i = 1; i < argc; i++)
	{
		if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0)
		{
			printf("Usage: vmx_vulkan_pipeline_bench [--device N] [--frames N] [--ch-frames N]\n");
			return 0;
		}
		else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) deviceIndex = atoi(argv[++i]);
		else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) { frames4k = std::max(8, atoi(argv[++i])); frames1080 = frames4k; }
		else if (strcmp(argv[i], "--ch-frames") == 0 && i + 1 < argc) chFrames = std::max(8, atoi(argv[++i]));
	}

	CalibrateCycles();
	VMX_VulkanContext* vk = VMX_VulkanCreateStandalone(deviceIndex);
	if (!vk)
	{
		printf("No Vulkan 1.1+ compute device available\n");
		return 1;
	}
	if (!VMX_VulkanGetGpuEntropy(vk))
	{
		printf("Vulkan device (%s) does not support GPU entropy encode\n", VMX_VulkanDeviceName(vk));
		VMX_VulkanDestroy(vk);
		return 1;
	}

	const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
	printf("Vulkan device: %s\n", VMX_VulkanDeviceName(vk));
	printf("Host hardware threads: %d | API: VMX_VulkanEncodeRing (GPU entropy)\n", hw);
	printf("Profile: OMT_SQ Q85 | Rotating 4-frame pool (~132 MB at 4K > L3)\n\n");

	bool allExact = true;

	// ---- Part A: Single-stream pipelined throughput ----
	printf("## Part A: Single-Stream Pipelined Encode Throughput (ms/frame, lower is better)\n\n");
	printf("| Size | Content | Fmt | Stream MB | CPU 8T (RAM) | RAM Sync d=1 | RAM Pipe d=3 | RAM ZeroCopy d=3 | GPU Sync d=1 | GPU Pipe d=3 | CPU ms: CPU -> RAM Pipe | Exact |\n");
	printf("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");

	struct CaseA { int w, h; ContentKind kind; bool alpha; };
	std::vector<CaseA> casesA = {
		{ 1920, 1080, kGraphics, false },
		{ 1920, 1080, kCamera,   true  },
		{ 1920, 1080, kMixed,    true  },
		{ 1920, 1080, kNoise,    true  },
		{ 3840, 2160, kGraphics, false },
		{ 3840, 2160, kCamera,   false },
		{ 3840, 2160, kCamera,   true  },
		{ 3840, 2160, kMixed,    false },
		{ 3840, 2160, kMixed,    true  },
		{ 3840, 2160, kNoise,    true  },
	};

	for (const auto& c : casesA)
	{
		const size_t imgBytes = static_cast<size_t>(c.w) * c.h * 4u;
		std::vector<std::vector<BYTE>> pool(4, std::vector<BYTE>(imgBytes));
		std::vector<std::vector<BYTE>> refs(4);
		VMX_INSTANCE* refVmx = VMX_Create({ c.w, c.h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetThreads(refVmx, 8);
		std::vector<BYTE> tmpOut(imgBytes + (1 << 20));
		for (int i = 0; i < 4; i++)
		{
			FillFrame(pool[i], c.w, c.h, c.alpha, c.kind, static_cast<uint32_t>(i + 1));
			VMX_SetQuality(refVmx, 85);
			if (c.alpha) VMX_EncodeBGRA(refVmx, pool[i].data(), c.w * 4, 0);
			else VMX_EncodeBGRX(refVmx, pool[i].data(), c.w * 4, 0);
			int len = VMX_SaveTo(refVmx, tmpOut.data(), static_cast<int>(tmpOut.size()));
			refs[i].assign(tmpOut.data(), tmpOut.data() + len);
		}
		VMX_Destroy(refVmx);

		DevicePool devPool;
		if (!devPool.Create(vk, pool)) { printf("DevicePool creation failed\n"); VMX_VulkanDestroy(vk); return 1; }

		const int nFrames = (c.w >= 3840) ? frames4k : frames1080;
		PerfRes rCpu   = RunCpuStream(c.w, c.h, c.alpha, pool, refs, 8, nFrames);
		PerfRes rRamS  = RunRingStream(vk, c.w, c.h, c.alpha, pool, devPool, refs, 1, 1, nFrames);
		PerfRes rRamP  = RunRingStream(vk, c.w, c.h, c.alpha, pool, devPool, refs, 3, 1, nFrames);
		PerfRes rRamZC = RunRingStream(vk, c.w, c.h, c.alpha, pool, devPool, refs, 3, 2, nFrames);
		PerfRes rGpuS  = RunRingStream(vk, c.w, c.h, c.alpha, pool, devPool, refs, 1, 0, nFrames);
		PerfRes rGpuP  = RunRingStream(vk, c.w, c.h, c.alpha, pool, devPool, refs, 3, 0, nFrames);
		devPool.Destroy();

		bool ok = rCpu.exact && rRamS.exact && rRamP.exact && rRamZC.exact && rGpuS.exact && rGpuP.exact;
		allExact = allExact && ok;

		printf("| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f -> %.2f | %s |\n",
		       (c.w >= 3840) ? "4K" : "1080p", kContentNames[c.kind], c.alpha ? "BGRA" : "BGRX",
		       refs[0].size() / (1024.0 * 1024.0),
		       rCpu.wallMs, rRamS.wallMs, rRamP.wallMs, rRamZC.wallMs, rGpuS.wallMs, rGpuP.wallMs,
		       rCpu.cpuMs, rRamP.cpuMs, ok ? "yes" : "FAIL");
		fflush(stdout);
	}

	// ---- Part B: Multi-Channel 4K Scaling ----
	printf("\n## Part B: Multi-Channel 4K Concurrent Encode Scaling (%d frames/channel)\n\n", chFrames);
	printf("| Content | Fmt | Channels | CPU Total FPS (per-ch / cores) | RAM Pipe Total FPS (per-ch / cores) | GPU-Res Pipe Total FPS (per-ch / cores) | Exact |\n");
	printf("|---|---|---:|---|---|---|---|\n");

	struct CaseB { ContentKind kind; bool alpha; };
	std::vector<CaseB> casesB = {
		{ kCamera, true  },
		{ kMixed,  false },
		{ kMixed,  true  },
	};
	const int chCounts[] = { 1, 2, 4, 8 };

	for (const auto& c : casesB)
	{
		const int w = 3840, h = 2160;
		const size_t imgBytes = static_cast<size_t>(w) * h * 4u;
		std::vector<std::vector<BYTE>> pool(4, std::vector<BYTE>(imgBytes));
		std::vector<std::vector<BYTE>> refs(4);
		VMX_INSTANCE* refVmx = VMX_Create({ w, h }, VMX_PROFILE_OMT_SQ, VMX_COLORSPACE_BT709);
		VMX_SetThreads(refVmx, 8);
		std::vector<BYTE> tmpOut(imgBytes + (1 << 20));
		for (int i = 0; i < 4; i++)
		{
			FillFrame(pool[i], w, h, c.alpha, c.kind, static_cast<uint32_t>(i + 1));
			VMX_SetQuality(refVmx, 85);
			if (c.alpha) VMX_EncodeBGRA(refVmx, pool[i].data(), w * 4, 0);
			else VMX_EncodeBGRX(refVmx, pool[i].data(), w * 4, 0);
			int len = VMX_SaveTo(refVmx, tmpOut.data(), static_cast<int>(tmpOut.size()));
			refs[i].assign(tmpOut.data(), tmpOut.data() + len);
		}
		VMX_Destroy(refVmx);

		DevicePool devPool;
		if (!devPool.Create(vk, pool)) { printf("DevicePool creation failed\n"); VMX_VulkanDestroy(vk); return 1; }

		for (int ch : chCounts)
		{
			MultiRes mCpu = RunMultiChannelCpu(ch, w, h, c.alpha, pool, refs, chFrames);
			MultiRes mRam = RunMultiChannelRing(vk, ch, w, h, c.alpha, pool, devPool, refs, 2, true, chFrames);
			MultiRes mGpu = RunMultiChannelRing(vk, ch, w, h, c.alpha, pool, devPool, refs, 2, false, chFrames);
			bool ok = mCpu.exact && mRam.exact && mGpu.exact;
			allExact = allExact && ok;

			printf("| %s | %s | %d | %.0f fps (%.1f/ch, %.1f cores) | %.0f fps (%.1f/ch, %.1f cores) | %.0f fps (%.1f/ch, %.1f cores) | %s |\n",
			       kContentNames[c.kind], c.alpha ? "BGRA" : "BGRX", ch,
			       mCpu.totalFps, mCpu.perChFps, mCpu.cpuCores,
			       mRam.totalFps, mRam.perChFps, mRam.cpuCores,
			       mGpu.totalFps, mGpu.perChFps, mGpu.cpuCores,
			       ok ? "yes" : "FAIL");
			fflush(stdout);
		}
		devPool.Destroy();
	}

	printf("\nBit-exact across all single-stream and multi-channel cases: %s\n", allExact ? "yes" : "NO");
	VMX_VulkanDestroy(vk);
	return allExact ? 0 : 1;
}
