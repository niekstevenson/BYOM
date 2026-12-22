#pragma once
#include <tbb/parallel_for.h>
#include <algorithm>
#include <atomic>

namespace byom {
// A worker owns one scratch slot for the duration of a task.
template<class Function> void parallel_tasks(int cores, int count, const Function& task) {
    if (cores == 1 || count < 2) {
        for (int i = 0; i < count; ++i) task(0, i);
        return;
    }
    if (count <= cores) {
        tbb::parallel_for(0, count, [&](int i) { task(i, i); });
        return;
    }
    std::atomic<int> next{0};
    tbb::parallel_for(0, cores, [&](int worker) {
        for (int i = next.fetch_add(1, std::memory_order_relaxed); i < count;
             i = next.fetch_add(1, std::memory_order_relaxed))
            task(worker, i);
    });
}

template<class Function> void parallel_for(int cores, int count, const Function& function) {
    parallel_tasks(cores, count, [&](int, int i) { function(i); });
}
}
