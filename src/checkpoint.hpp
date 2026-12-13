#pragma once
#include <byom/sampler.hpp>

namespace byom {
struct Checkpoint {
    const std::string& path;
    uint64_t offset = 0, saved = 0;
    SamplerRun load();
    void save(SamplerRun&);
};
}
