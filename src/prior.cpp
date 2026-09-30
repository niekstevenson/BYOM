#include "byom/prior.hpp"
#include "byom/kernels.hpp"

namespace byom {

State sample_prior(const Model &model, int draws, std::uint64_t seed, bool effects) {
    if (draws < 1)
        throw std::invalid_argument("prior draws must be positive");
    RNG rng(seed);
    State result;
    result.fixed.resize(draws, model.fixed_dimension);
    result.covariance.resize(draws, model.covariance_dimension);
    result.effects.resize(draws, effects ? model.effect_dimension : 0);
    result.loglik.resize(draws, 0);
    for (int i = 0; i < draws; ++i) {
        for (const auto &block : model.fixed)
            result.fixed.row(i).segment(block.offset, block.dimension()) =
                (block.prior_mean + block.prior_cholesky * normal_vector(rng, block.dimension()))
                    .transpose();
        for (const auto &term : model.terms) {
            Mat factor = hw_prior_factor(rng, term.dimension(), term.df, term.scale);
            result.covariance.row(i).segment(term.covariance_offset, term.covariance_dimension()) =
                pack_covariance(factor).transpose();
        }
    }
    if (effects)
        for (int i = 0; i < draws; ++i)
            for (const auto &term : model.terms) {
                Mat factor = unpack_covariance(result.covariance.row(i)
                                                   .segment(term.covariance_offset,
                                                            term.covariance_dimension())
                                                   .transpose(),
                                               term.dimension());
                for (int level = 0; level < term.levels(); ++level)
                    result.effects.row(i).segment(term.effect_offset + level * term.dimension(),
                                                  term.dimension()) =
                        (factor * normal_vector(rng, term.dimension())).transpose();
            }
    return result;
}

} // namespace byom
