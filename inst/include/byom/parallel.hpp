#pragma once
#include <tbb/parallel_for.h>
#include <algorithm>

namespace byom {
template<class Function> void parallel_for(int cores, int count, const Function &function) {
    if (cores == 1 || count < 2) {
        for (int i = 0; i < count; ++i)
            function(i);
        return;
    }
    const int chunks = std::min(cores, count);
    tbb::parallel_for(0, chunks, [&](int chunk) {
        const int begin = count * chunk / chunks;
        const int end = count * (chunk + 1) / chunks;
        for (int i = begin; i < end; ++i)
            function(i);
    });
}
}
