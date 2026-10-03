#pragma once
#include <tbb/parallel_for.h>
#include <algorithm>
#include <atomic>

namespace byom {
template<class Function> void parallel_for(int cores, int count, const Function &function) {
    if (cores == 1 || count < 2) {
        for (int i = 0; i < count; ++i)
            function(i);
        return;
    }
    if (count <= cores) {
        tbb::parallel_for(0, count, function);
        return;
    }
    std::atomic<int> next{0};
    tbb::parallel_for(0, cores, [&](int) {
        for (int i = next.fetch_add(1, std::memory_order_relaxed); i < count;
             i = next.fetch_add(1, std::memory_order_relaxed))
            function(i);
    });
}
}
