#pragma once
#include "core.hpp"
#include "design.hpp"
#include "mapping.hpp"
#include "model.hpp"
#include "parameters.hpp"
#include "prior.hpp"

// A provider exposes an owning external pointer to byom::Likelihood in its R
// adapter. The callback receives a zero-based data index and candidate rows.
// Captured prepared data live as long as the callback. Optional prepare(cores)
// runs once before sampling; it can allocate private worker scratch on the main
// thread. evaluate receives a complete same-factor batch and can parallelize its
// rows using parallel.hpp. Worker code must not call R or share mutable scratch.
// evaluate_worker optionally evaluates a batch using one prepared worker's
// scratch. BYOM uses it to evaluate independent factors together.
// pointwise optionally returns candidate rows by compact observations, before
// multiplicity weights. Assessment metadata map original observations to these
// columns. It uses worker-local scratch and is never called by ordinary sampling.
// See examples/custom_likelihood.cpp.

namespace byom {
inline constexpr char likelihood_pointer_tag[] = "BYOM::Likelihood/4";
}
