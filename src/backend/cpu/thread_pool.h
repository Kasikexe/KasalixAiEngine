#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace kasalix::backend {

// A fixed-size worker pool. parallel_for() is a barrier: it returns only when every
// chunk has finished. It must not be called recursively and the pool must outlive
// all calls. The calling thread participates in the work.
class ThreadPool {
 public:
  explicit ThreadPool(unsigned thread_count);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;

  unsigned size() const noexcept { return thread_count_; }

  void parallel_for(std::int64_t count, const std::function<void(std::int64_t, std::int64_t)>& fn);

 private:
  void worker_loop();
  void run_chunks(const std::function<void(std::int64_t, std::int64_t)>& fn, std::int64_t count,
                  std::int64_t chunk);

  unsigned thread_count_;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable work_available_;
  std::condition_variable work_done_;

  const std::function<void(std::int64_t, std::int64_t)>* task_ = nullptr;
  std::int64_t task_count_ = 0;
  std::int64_t chunk_size_ = 1;
  std::uint64_t epoch_ = 0;
  int completed_chunks_ = 0;  // number of workers that finished the current task
  bool stopping_ = false;
  std::atomic<std::int64_t> next_chunk_{0};
  std::atomic<bool> busy_{false};
};

}  // namespace kasalix::backend
