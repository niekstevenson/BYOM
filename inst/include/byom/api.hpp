#pragma once
#include "core.hpp"
#include "design.hpp"
#include "mapping.hpp"
#include "model.hpp"
#include "parameters.hpp"
#include "prior.hpp"

// A provider exposes an owning external pointer to byom::Likelihood in its R
// adapter. The callback receives a zero-based data index and candidate rows.
// Captured prepared data live as long as the callback; no R callback is invoked
// inside MCMC. See examples/custom_likelihood.cpp.

namespace byom {
inline constexpr char likelihood_pointer_tag[] = "BYOM::Likelihood";
}
