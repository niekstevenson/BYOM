#include "checkpoint.hpp"
#include <filesystem>
#include <fstream>

namespace byom {
namespace {
constexpr uint64_t commit = 0x42594f4d44524157ULL;

// Only these fields change after freezing. Each block contains new draws and
// the complete continuation state at its end, including all hot replicas.
template<class Archive>
void continuation(Archive& a, SamplerRun& run) {
    a(run.state, run.rngs, run.tempering, run.sums, run.fixed_movement, run.term_movement,
      run.cost, run.factor_cost, run.kernel_cost, run.stage_cost, run.evaluator_cost, run.wall_seconds);
    for (auto& t : run.transport) a(t.diagnostics);
    for (auto& t : run.local.terms) a(t.production_updates, t.production_rows);
    for (auto& t : run.sweep_allocation) a(t.production, t.batch_attempted, t.batch_accepted);
    for (auto& m : run.modes) a(m.attempts, m.accepted);
}

template<class Archive>
void draw(Archive& a, Draws& d, size_t i) {
    a(d.fixed[i], d.effects[i], d.covariance[i], d.loglik[i]);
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
bool read_record(std::ifstream& in, uint64_t remaining, SamplerRun& run, int version) {
    const bool block = !version;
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
    } else if (size > remaining - 16 || (version < 31 && size != remaining - 16)) {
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
        d.covariance.resize(end);
        d.loglik.resize(end);
        if (predictors) d.predictors.resize(end);
        for (size_t i = first; i < end; ++i) draw(archive, d, i);
        continuation(archive, run);
        in.seekg(sizeof(commit), std::ios::cur);
    } else {
        archive(run);
        if (version >= 21) archive(run.directional);
        if (version >= 22) archive(run.training);
        if (version >= 31) {
            auto& bank = run.training;
            const size_t overlap = bank.logs.size() - bank.states.size();
            if (overlap > run.transport_history.size()) throw std::runtime_error("invalid checkpoint history");
            bank.states.insert(bank.states.end(), run.transport_history.end() - overlap, run.transport_history.end());
        }
        if (version == 24) {
            uint64_t charts;
            archive(charts);
            if (charts)
                throw std::runtime_error("resume this frozen ensemble checkpoint with its original BYOM version");
            archive(run.local_hmc.frequency);
        }
        if (version == 28) archive(run.local_hmc.charts, run.local_hmc.frequency);
        if (version >= 29) archive(run.local_hmc);
        if (version >= 30) archive(run.modes, run.tempering);
        if (version >= 31) archive(run.sums, run.scan_widths);
    }
    if (!archive.complete()) throw std::runtime_error("checkpoint contains extra data");
    return true;
}
} // namespace

void save_checkpoint(const std::string& path, const SamplerRun& run) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    const auto temp = path + ".tmp";
    try {
        std::ofstream file(temp, std::ios::binary | std::ios::trunc);
        Writer header(file);
        header(std::string("BYOM-native-checkpoint-31"), uint32_t(0x01020304));
        write_record(file, [&](Writer& a) {
            // Before thinning, the newest training states are already in the rolling history.
            const auto& bank = run.training;
            const size_t overlap = bank.stride == 1 ? std::min(bank.states.size(), run.transport_history.size()) : 0;
            const uint64_t count = bank.states.size() - overlap;
            a(run, run.directional, bank.stride, count);
            for (size_t i = 0; i < count; ++i) a(bank.states[i]);
            a(bank.logs, bank.reviews, run.local_hmc, run.modes, run.tempering, run.sums, run.scan_widths);
        });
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
    int version = 0;
    for (int v : {20, 21, 22, 24, 28, 29, 30, 31})
        if (magic == "BYOM-native-checkpoint-" + std::to_string(v)) version = v;
    if (!version || endian != 0x01020304) throw std::runtime_error("unsupported native checkpoint format");
    SamplerRun run;
    read_record(file, size - uint64_t(file.tellg()), run, version);
    if (version == 31 && run.production_started) {
        offset = file.tellg();
        while (offset < size && read_record(file, size - offset, run, 0)) offset = file.tellg();
        saved = run.draws.fixed.size();
    } else if (uint64_t(file.tellg()) != size) throw std::runtime_error("unexpected checkpoint data");
    return run;
}

SamplerRun load_checkpoint(const std::string& path) {
    return Checkpoint{path}.load();
}
} // namespace byom
