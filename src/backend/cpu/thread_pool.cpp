#include "backend/cpu/thread_pool.h"

#include <algorithm>
#include <string>

#include "common/error.h"

namespace kasalix::backend {

ThreadPool::ThreadPool(unsigned thread_count)
    : thread_count_(std::max(1U, thread_count)), workers_() {
  workers_.reserve(thread_count_ > 0 ? thread_count_ - 1 : 0);
  for (unsigned i = 1; i < thread_count_; ++i) {
    workers_.emplace_back([this] { worker_loop(); });
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  work_available_.notify_all();
  for (std::thread& worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

void ThreadPool::run_chunks(const std::function<void(std::int64_t, std::int64_t)>& fn,
                            std::int64_t count, std::int64_t chunk) {
  for (;;) {
    const std::int64_t begin = next_chunk_.fetch_add(chunk);
    if (begin >= count) {
      return;
    }
    const std::int64_t end = std::min(begin + chunk, count);
    fn(begin, end);
  }
}

void ThreadPool::parallel_for(std::int64_t count,
                              const std::function<void(std::int64_t, std::int64_t)>& fn) {
  if (count <= 0) {
    return;
  }
  if (thread_count_ == 1 || count == 1) {
    fn(0, count);
    return;
  }

  bool expected = false;
  if (!busy_.compare_exchange_strong(expected, true)) {
    throw Error(ErrorCode::internal_error, "nested parallel_for is not supported");
  }

  const std::int64_t parts =
      std::min<std::int64_t>(count, static_cast<std::int64_t>(thread_count_) * 4);
  const std::int64_t chunk = std::max<std::int64_t>(1, (count + parts - 1) / parts);

  {
    std::lock_guard<std::mutex> lock(mutex_);
    task_ = &fn;
    task_count_ = count;
    chunk_size_ = chunk;
    completed_chunks_ = 0;
    next_chunk_.store(0);
    ++epoch_;
  }
  work_available_.notify_all();

  run_chunks(fn, count, chunk);

  {
    std::unique_lock<std::mutex> lock(mutex_);
    work_done_.wait(lock,
                    [this] { return completed_chunks_ == static_cast<int>(thread_count_ - 1); });
    task_ = nullptr;
  }
  busy_.store(false);
}

void ThreadPool::worker_loop() {
  std::uint64_t seen_epoch = 0;
  for (;;) {
    const std::function<void(std::int64_t, std::int64_t)>* task = nullptr;
    std::int64_t count = 0;
    std::int64_t chunk = 1;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      work_available_.wait(lock, [this, seen_epoch] { return stopping_ || epoch_ != seen_epoch; });
      if (stopping_) {
        return;
      }
      seen_epoch = epoch_;
      task = task_;
      count = task_count_;
      chunk = chunk_size_;
    }
    if (task != nullptr) {
      run_chunks(*task, count, chunk);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++completed_chunks_;
      }
      work_done_.notify_one();
    }
  }
}

}  // namespace kasalix::backend
