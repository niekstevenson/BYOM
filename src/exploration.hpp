#pragma once
#include "local_hmc.hpp"

namespace byom {
struct SweepStats {
    std::vector<KernelStats> fixed, terms, hamiltonian, coordinate, scalar;
    std::vector<std::vector<uint64_t>> level_rows;
    uint64_t rows = 0, background_rows = 0;
    Vec fixed_jump, other_jump;
    std::vector<Vec> coordinate_jump, background_jump, local_jump;
};
using FrozenSweep = std::function<SweepStats(Scorer&, State&, std::vector<RNG>&, LevelExecutor&, int)>;
void calibrate_local_hmc(const Model&, Scorer&, SamplerRun&, const SamplerOptions&, const FrozenSweep&);
void discover_modes(Scorer&, SamplerRun&, const SamplerOptions&);
void move_modes(Scorer&, State&, std::vector<RNG>&, std::vector<ModeMove>&);

class ReplicaExchange {
    struct Worker {
        Scorer score;
        LevelExecutor levels;
        Worker(Scorer& sc, int chains, int cores, int offset)
            : score(sc.model, sc.evaluators, cores, offset), levels(score, chains, cores) {}
    };
    std::deque<Worker> workers;

  public:
    ReplicaExchange(Scorer&, const SamplerOptions&, bool native_chains);
    void calibrate(Scorer&, SamplerRun&, const SamplerOptions&, const FrozenSweep&);
    SweepStats step(Scorer&, SamplerRun&, std::vector<RNG>&, const FrozenSweep&, int index,
                    bool train = false);
};
} // namespace byom
