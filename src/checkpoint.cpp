#include "checkpoint.h"
#include <filesystem>
#include <fstream>

namespace byom {
namespace {
const std::string format = "BYOM-native-checkpoint-36";
constexpr uint64_t commit = 0x42594f4d44524157ULL;

// Name counters only at the R and checkpoint boundaries.
template<class Diagnostics, class Visit>
void transport_counts(Diagnostics& d, Visit visit) {
    auto phase = [&](Stage stage, auto& p) {
        visit(stage_name(stage) + "_hamiltonian_", p.hamiltonian);
        visit(stage_name(stage) + "_coordinate_", p.coordinate);
        visit(stage_name(stage) + "_scalar_", p.scalar);
    };
    phase(Stage::warmup, d.warmup);
    phase(Stage::adaptation, d.adaptation);
    phase(Stage::production, d.production);
}

// Only these fields change after freezing. Each block contains new draws and
// the complete continuation state at its end, including all hot replicas.
template<class Archive>
void continuation(Archive& a, SamplerRun& run) {
    a(run.state, run.rngs, run.tempering, run.sums, run.fixed_movement, run.term_movement,
      run.cost, run.factor_cost, run.kernel_cost, run.stage_cost, run.evaluator_cost, run.wall_seconds);
    for (auto& t : run.transport) a(t.diagnostics);
    for (auto& t : run.local.terms) a(t.production_updates, t.production_rows);
    for (auto& t : run.sweep_allocation) a(t.production, t.batch_attempted, t.batch_accepted);
    a(run.joint.momentum, run.joint.streams, run.joint.threshold, run.joint.attempts, run.joint.accepted);
    for (auto& g : run.gradient_transport) a(g.streams, g.auxiliary, g.attempts, g.accepted);
    for (auto& m : run.modes) a(m.attempts, m.accepted);
}

template<class Archive>
void draw(Archive& a, Draws& d, size_t i) {
    a(d.fixed[i], d.effects[i], d.covariance_coordinates[i], d.loglik[i]);
    if (!d.predictors.empty()) a(d.predictors[i]);
}

// Write directly to disk. Publish the length and digest after the payload.
template<class Write>
void write_record(std::ostream& out, Write write) {
    auto begin = out.tellp();
    Writer header(out);
    header(uint64_t(0), uint64_t(0));
    Writer body(out, true);
    write(body);
    auto end = out.tellp();
    out.seekp(begin);
    header(uint64_t(end - begin) - 16, body.digest());
    out.seekp(end);
}

// A missing commit marker leaves the previous complete record authoritative.
// Validate bytes before interpreting allocation sizes, using bounded memory.
bool read_record(std::ifstream& in, uint64_t remaining, SamplerRun& run, bool block) {
    if (block && remaining < 24) return false;
    Reader header(in, remaining);
    uint64_t size, expected;
    header(size, expected);
    auto begin = in.tellg();
    if (block) {
        if (!size || size > remaining - 24) {
            in.seekg(-std::streamoff(sizeof(commit)), std::ios::end);
            uint64_t marker;
            header(marker);
            if (marker == commit) throw std::runtime_error("invalid checkpoint block size");
            return false;
        }
        in.seekg(size, std::ios::cur);
        uint64_t marker;
        header(marker);
        if (marker != commit) throw std::runtime_error("invalid checkpoint commit");
        in.seekg(begin);
    } else if (size > remaining - 16) {
        throw std::runtime_error("invalid checkpoint payload size");
    }
    uint64_t digest = checksum("");
    std::string buffer(std::min<uint64_t>(size, 1 << 20), '\0');
    for (uint64_t left = size; left; left -= buffer.size()) {
        if (left < buffer.size()) buffer.resize(left);
        in.read(buffer.data(), buffer.size());
        digest = checksum(buffer, digest);
    }
    if (!in || digest != expected) throw std::runtime_error("checkpoint integrity check failed");
    in.seekg(begin);
    Reader archive(in, size);
    if (block) {
        uint64_t count;
        bool predictors;
        archive(count, predictors);
        auto& d = run.draws;
        const size_t first = d.fixed.size(), end = first + count;
        if (!count || count > size / 64) throw std::runtime_error("invalid checkpoint draw count");
        d.fixed.resize(end);
        d.effects.resize(end);
        d.covariance_coordinates.resize(end);
        d.loglik.resize(end);
        if (predictors) d.predictors.resize(end);
        for (size_t i = first; i < end; ++i) draw(archive, d, i);
        continuation(archive, run);
        in.seekg(sizeof(commit), std::ios::cur);
    } else {
        archive(run);
        for (auto& term : run.local_hmc.charts)
            for (auto& chart : term.scores) chart.prepare();
        // Thinned histories are stored in full. Reconnect the shared snapshots.
        auto& bank = run.training;
        if (bank.stride > 1) {
            auto it = bank.states.rbegin();
            for (size_t back = (run.adapt_completed - bank.activated) % bank.stride;
                 back < bank.recent.size() && it != bank.states.rend(); back += bank.stride)
                bank.recent[bank.recent.size() - 1 - back] = *it++;
        }
    }
    if (!archive.complete()) throw std::runtime_error("checkpoint contains extra data");
    return true;
}
} // namespace

void ProposalPairs::serialize(Writer& write) {
    write(uint64_t(count));
    for (int i = 0; i < count; ++i) {
        auto pair = (*this)[i];
        write(Vec(pair.old_value), Vec(pair.new_value), pair.old_log, pair.new_log);
    }
}

void ProposalPairs::serialize(Reader& read) {
    uint64_t n;
    read(n);
    count = first = 0;
    if (n > GuideController::capacity) throw std::runtime_error("invalid guide history length");
    Vec x, y;
    double a, b;
    for (int i = 0; i < int(n); ++i) {
        read(x, y, a, b);
        if (x.size() != y.size() || (i && 2 * x.size() + 2 != data.rows()))
            throw std::runtime_error("invalid guide history dimensions");
        set(i, x, y, a, b, GuideController::capacity);
    }
}

TransportDiagnostics::Named TransportDiagnostics::named() const {
    Named result;
    transport_counts(*this, [&](const std::string& key, const TransportCounts& c) {
        if (!c.updates) return;
        result[key + "updates"] = c.updates;
        result[key + "attempted"] = c.attempted;
        result[key + "accepted"] = c.accepted;
        result[key + "density_evaluations"] = c.density_evaluations;
        result[key + "likelihood_rows"] = c.likelihood_rows;
        result[key + "squared_jump"] = c.squared_jump;
        result[key + "invalid"] = c.invalid;
    });
    return result;
}

void TransportDiagnostics::serialize(Reader& a) {
    Named data;
    a(data);
    transport_counts(*this, [&](const std::string& key, TransportCounts& c) {
        if (!data.count(key + "updates")) { c = {}; return; }
        c = {data.at(key + "updates"), data.at(key + "attempted"), data.at(key + "accepted"),
             data.at(key + "density_evaluations"), data.at(key + "likelihood_rows"),
             data.at(key + "squared_jump"), data.at(key + "invalid")};
    });
}

// The rolling window is already in the checkpoint. At unit stride it also
// supplies the newest training states, one per log likelihood matrix.
void MapTraining::serialize(Writer& a) {
    const size_t overlap = stride == 1 ? std::min(states.size(), recent.size()) : 0;
    const uint64_t count = states.size() - overlap;
    a(stride, activated, count);
    for (size_t i = 0; i < count; ++i) a(states[i]);
    a(logs, reviews);
}

void MapTraining::serialize(Reader& a) {
    a(stride, activated, states, logs, reviews);
    const size_t overlap = logs.size() - states.size();
    if (overlap > recent.size()) throw std::runtime_error("invalid checkpoint history");
    states.insert(states.end(), recent.end() - overlap, recent.end());
}

void save_checkpoint(const std::string& path, const SamplerRun& run) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    const auto temp = path + ".tmp";
    try {
        std::ofstream file(temp, std::ios::binary | std::ios::trunc);
        Writer header(file);
        header(format, uint32_t(0x01020304));
        write_record(file, [&](Writer& a) { a(run); });
        file.close();
        if (!file) throw std::runtime_error("checkpoint write failed");
        std::filesystem::rename(temp, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        throw;
    }
}

void Checkpoint::save(SamplerRun& run) {
    const size_t n = run.draws.fixed.size();
    if (!offset) {
        save_checkpoint(path, run);
        if (run.production_started) offset = std::filesystem::file_size(path);
    } else if (n > saved) {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(0, std::ios::end);
        if (file.tellp() != std::streampos(offset)) throw std::runtime_error("checkpoint size changed");
        write_record(file, [&](Writer& a) {
            a(uint64_t(n - saved), !run.draws.predictors.empty());
            for (size_t i = saved; i < n; ++i) draw(a, run.draws, i);
            continuation(a, run);
        });
        file.flush();
        Writer trailer(file);
        trailer(commit);
        const auto end = file.tellp();
        file.close();
        if (!file) throw std::runtime_error("checkpoint write failed");
        offset = end;
    }
    saved = n;
}

SamplerRun Checkpoint::load() {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open checkpoint");
    const auto size = std::filesystem::file_size(path);
    Reader header(file, size);
    std::string magic;
    uint32_t endian;
    header(magic, endian);
    if (magic != format || endian != 0x01020304)
        throw std::runtime_error("unsupported native checkpoint format");
    SamplerRun run;
    read_record(file, size - uint64_t(file.tellg()), run, false);
    if (run.production_started) {
        offset = file.tellg();
        while (offset < size && read_record(file, size - offset, run, true)) offset = file.tellg();
        saved = run.draws.fixed.size();
    } else if (uint64_t(file.tellg()) != size) throw std::runtime_error("unexpected checkpoint data");
    return run;
}

SamplerRun load_checkpoint(const std::string& path) {
    return Checkpoint{path}.load();
}
} // namespace byom
