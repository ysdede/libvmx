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
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define VMX_CPU_RELAX() __yield()
#else
#define VMX_CPU_RELAX() __asm__ __volatile__("yield")
#endif
#elif defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define VMX_CPU_RELAX() _mm_pause()
#else
#define VMX_CPU_RELAX() ((void)0)
#endif

struct ThreadTask
{
	std::thread thread;
	std::queue<std::function<void()>> queue;
	std::mutex mtx;
	std::condition_variable cv;
	std::condition_variable complete;
	bool running = false;

	// Pushed tasks that have not finished yet. Join reads it without the lock to skip sleeping on `complete`.
	std::atomic<int> pending{0};

	// The calling thread usually reaches Join just before the workers finish their last slice, so it first
	// polls for up to 50 us before it sleeps: a sleep and wake on the condition variable costs more than that,
	// mostly on phone cores that drop into an idle state.
	void Join()
	{
		const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
		for (int i = 0; pending.load(std::memory_order_acquire) != 0; i++)
		{
			VMX_CPU_RELAX();
			if ((i & 63) == 63 && std::chrono::steady_clock::now() > end)
			{
				std::unique_lock<std::mutex> lock(mtx);
				complete.wait(lock, [this]{ return pending.load(std::memory_order_acquire) == 0; });
				return;
			}
		}
	}

	void TaskLoop()
	{
		std::unique_lock<std::mutex> lock(mtx);
		for (;;)
		{
			// read `running` only under mtx via the predicate.
			cv.wait(lock, [this]{ return !running || !queue.empty(); });
			if (!running) { complete.notify_all(); break; }
			std::function<void()> func = std::move(queue.front());
			queue.pop();
			func();  // executed while holding mtx (serialized), as before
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
		delete[] tasks->tasks;  // free the ThreadTask*[] array (was leaked)
		delete tasks;
	}
}

