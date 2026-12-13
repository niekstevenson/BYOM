#pragma once
#include "likelihoods.hpp"
#include <byom/model.hpp>
#include <byom/parallel.hpp>
#include <fstream>
#include <memory>

namespace benchmark {
inline double read_number(std::istream& input) {
    std::string token;
    if (!(input >> token)) throw std::runtime_error("truncated benchmark fixture");
    return std::stod(token);
}
inline Vec read_vector(std::istream& input, int n) {
    Vec out(n); for (int j = 0; j < n; ++j) out[j] = read_number(input); return out;
}
inline Mat read_matrix(std::istream& input, int n, int d) {
    Mat out(n, d); for (int i = 0; i < n; ++i) for (int j = 0; j < d; ++j) out(i,j) = read_number(input); return out;
}
struct Fixture {
    std::string name;
    byom::Model model;
    std::vector<std::function<Vec(const Mat&)>> likelihoods;
    Mat probes;
    std::vector<Vec> expected;
    std::vector<int> compressed_trials;
    byom::Likelihood evaluator() const {
        auto cores = std::make_shared<int>(1);
        return {[callbacks = likelihoods, cores](int index, const Mat& rows) {
            if (*cores == 1) return callbacks[index](rows);
            Vec result(rows.rows());
            const int tasks = std::min(*cores, int(rows.rows()));
            byom::parallel_for(*cores, tasks, [&](int worker) {
                const int first = rows.rows() * worker / tasks;
                const int count = rows.rows() * (worker + 1) / tasks - first;
                result.segment(first, count) = callbacks[index](rows.middleRows(first, count));
            });
            return result;
        }, [cores](int workers) { *cores = workers; },
        [callbacks = likelihoods](int index, const Mat& rows, int) {
            return callbacks[index](rows);
        }};
    }
    double check() const {
        double error = 0;
        for (std::size_t s = 0; s < likelihoods.size(); ++s) {
            Vec actual = likelihoods[s](probes);
            for (int p = 0; p < probes.rows(); ++p) {
                if (expected[s][p] == actual[p]) continue;
                if (!std::isfinite(expected[s][p]) || !std::isfinite(actual[p]))
                    throw std::runtime_error("native likelihood disagrees on finite support");
                error = std::max(error, std::abs(expected[s][p] - actual[p]));
            }
        }
        if (error > 1e-8) throw std::runtime_error("native likelihood parity error exceeds 1e-8");
        return error;
    }
};
inline Fixture read_fixture(const std::string& path) {
    using namespace byom;
    Fixture fixture;
    std::ifstream input(path);
    int d, sites;
    if (!(input >> fixture.name >> d >> sites)) throw std::runtime_error("cannot open benchmark fixture");
    auto& model = fixture.model;
    model.target_id = "native-benchmark-" + fixture.name + "-v1";
    model.response_names.resize(d);
    for (auto& parameter : model.response_names) input >> parameter;
    FixedBlock fixed;
    fixed.name = "population"; fixed.coefficient_names = model.response_names;
    fixed.prior_mean = read_vector(input, d); fixed.prior_covariance = read_matrix(input, d, d);
    fixed.design.assign(sites, Mat::Identity(d, d));
    RandomTerm random;
    random.name = "participant"; random.coefficient_names = model.response_names;
    random.covariance.df = read_number(input); random.covariance.scale = read_vector(input, d);
    random.membership.resize(sites); random.design = fixed.design;
    for (int s = 0; s < sites; ++s) {
        std::string label; input >> label;
        random.level_names.push_back(label); random.membership[s] = s;
        int observations, compressed;
        if (fixture.name == "ddm25" || fixture.name == "crossed") {
            DDM likelihood;
            likelihood.error = read_number(input);
            int conditions = read_number(input), trials = read_number(input);
            if (conditions != 2) throw std::runtime_error("unexpected DDM condition count");
            for (auto& rt : likelihood.rt) rt = read_vector(input, trials);
            observations = compressed = conditions * trials;
            fixture.likelihoods.push_back(std::move(likelihood));
        } else if (fixture.name == "lnr") {
            LNR likelihood;
            int trials = read_number(input);
            likelihood.rt.resize(trials); likelihood.winner.resize(trials); likelihood.multiplicity.resize(trials);
            for (auto& design : likelihood.design) design.resize(trials, d);
            for (int t = 0; t < trials; ++t) {
                likelihood.rt[t] = read_number(input); likelihood.winner[t] = read_number(input); likelihood.multiplicity[t] = read_number(input);
                for (auto& design : likelihood.design) design.row(t) = read_vector(input, d).transpose();
            }
            observations = likelihood.multiplicity.sum(); compressed = trials;
            fixture.likelihoods.push_back(std::move(likelihood));
        } else throw std::runtime_error("unknown benchmark fixture");
        model.factors.push_back({label, 0, s, observations});
        fixture.compressed_trials.push_back(compressed);
    }
    if (fixture.name == "crossed") {
        for (int j = 0; j < d; ++j) {
            FixedBlock block;
            block.name = model.response_names[j]; block.coefficient_names = {block.name};
            block.prior_mean = fixed.prior_mean.segment(j, 1);
            block.prior_covariance = fixed.prior_covariance.block(j, j, 1, 1);
            for (const auto& design : fixed.design) block.design.push_back(design.middleCols(j, 1));
            model.fixed.push_back(std::move(block));
        }
        int terms = read_number(input);
        for (int t = 0; t < terms; ++t) {
            RandomTerm term;
            int levels, dimension;
            input >> term.name >> levels >> dimension;
            term.level_names.resize(levels);
            for (auto& name : term.level_names) input >> name;
            Vec columns = read_vector(input, dimension);
            Mat design = Mat::Zero(d, dimension);
            for (int j = 0; j < dimension; ++j) {
                int column = columns[j];
                term.coefficient_names.push_back(model.response_names[column]);
                design(column, j) = 1;
            }
            term.design.assign(sites, design);
            term.covariance.df = read_number(input); term.covariance.scale = read_vector(input, dimension);
            term.membership = read_vector(input, sites).cast<int>();
            model.terms.push_back(std::move(term));
        }
        for (int a = 0; a < terms; ++a) for (int b = a + 1; b < terms; ++b) {
            const auto& left = model.terms[a]; const auto& right = model.terms[b];
            for (int j = 0; j < left.dimension(); ++j) {
                auto found = std::find(right.coefficient_names.begin(), right.coefficient_names.end(), left.coefficient_names[j]);
                if (found == right.coefficient_names.end()) continue;
                Vec first = Vec::Zero(left.dimension()), second = Vec::Zero(right.dimension());
                first[j] = 1; second[found - right.coefficient_names.begin()] = 1;
                model.shifts.push_back({"participant_item_" + left.coefficient_names[j], a, b, first, second});
            }
        }
    } else { model.fixed.push_back(std::move(fixed)); model.terms.push_back(std::move(random)); }
    model.compile();
    int probes = read_number(input);
    fixture.probes = read_matrix(input, probes, d);
    for (int s = 0; s < sites; ++s) fixture.expected.push_back(read_vector(input, probes));
    return fixture;
}
} // namespace benchmark
