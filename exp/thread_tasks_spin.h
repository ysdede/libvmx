/*
* MIT License
* 
* Copyright (c) 2025 Open Media Transport Contributors
* 
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
* 
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
* 
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
* 
*/
#pragma once
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>
#include <chrono>
#if defined(__aarch64__) || defined(_M_ARM64)
#define VMX_CPU_RELAX() __asm__ __volatile__("yield")
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define VMX_CPU_RELAX() _mm_pause()
#else
#define VMX_CPU_RELAX() ((void)0)
#endif
#ifndef VMX_EXP_SPIN_US
#define VMX_EXP_SPIN_US 50
#endif
#ifndef VMX_EXP_WSPIN_US
#define VMX_EXP_WSPIN_US 0
#endif

// EXPERIMENT: same task queue, but Join spins briefly on an atomic count before it sleeps, and (optionally)
// a worker spins briefly for the next task before it sleeps.
struct ThreadTask
{
	std::thread thread;
	std::queue<std::function<void()>> queue;
	std::mutex mtx;
	std::condition_variable cv;
	std::condition_variable complete;
	bool running = false;
	std::atomic<int> pending{0};
	std::atomic<unsigned> pushes{0};

	static bool SpinUntil(int us, const std::function<bool()>& done)
	{
		if (us <= 0) return done();
		auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
		for (int i = 0;; i++)
		{
			if (done()) return true;
			VMX_CPU_RELAX();
			if ((i & 63) == 63 && std::chrono::steady_clock::now() > end) return done();
		}
	}
	void Join()
	{
		if (SpinUntil(VMX_EXP_SPIN_US, [this] { return pending.load(std::memory_order_acquire) == 0; })) return;
		std::unique_lock<std::mutex> lock(mtx);
		complete.wait(lock, [this]{ return pending.load(std::memory_order_acquire) == 0; });
	}

	void TaskLoop()
	{
		std::unique_lock<std::mutex> lock(mtx);
		for (;;)
		{
			if (running && queue.empty() && VMX_EXP_WSPIN_US > 0)
			{
				unsigned seen = pushes.load(std::memory_order_relaxed);
				lock.unlock();
				SpinUntil(VMX_EXP_WSPIN_US, [this, seen] { return pushes.load(std::memory_order_acquire) != seen; });
				lock.lock();
			}
			cv.wait(lock, [this]{ return !running || !queue.empty(); });
			if (!running) { complete.notify_all(); break; }
			std::function<void()> func = std::move(queue.front());
			queue.pop();
			func();
			pending.fetch_sub(1, std::memory_order_release);
			if (queue.empty())
				complete.notify_all();
		}
	}
	void Initialize()
	{
		running = true;
		queue = std::queue<std::function<void()>>();
		thread = std::thread(&ThreadTask::TaskLoop, this);
	}
	void Push(std::function<void()> task)
	{
		{
			std::lock_guard<std::mutex> lock(mtx);
			queue.push(task);
			pending.fetch_add(1, std::memory_order_relaxed);
			pushes.fetch_add(1, std::memory_order_release);
		}
		cv.notify_all();
	}
	void Destroy()
	{
		{
			std::lock_guard<std::mutex> lock(mtx);
			running = false;
		}
		cv.notify_all();
		thread.join();
	}
};

struct ThreadTasks
{
	int numThreads;
	ThreadTask** tasks;
};

static ThreadTasks* CreateTasks(int numThreads)
{
	ThreadTasks* th = new ThreadTasks();
	th->numThreads = numThreads;
	th->tasks = new ThreadTask*[numThreads];
	for (int i = 0; i < numThreads; i++)
	{
		ThreadTask* task = new ThreadTask();
		th->tasks[i] = task;
		task->Initialize();
	}
	return th;
}

static void DestroyTasks(ThreadTasks* tasks)
{
	if (tasks)
	{
		for (int i = 0; i < tasks->numThreads; i++)
		{
			tasks->tasks[i]->Destroy();
			ThreadTask* task = tasks->tasks[i];
			delete task;
		}
		delete[] tasks->tasks;
		delete tasks;
	}
}
