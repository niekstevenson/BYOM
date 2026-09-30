#include <byom/diagnostics.hpp>
#include <iostream>

using namespace byom;

void require(bool condition) {
    if (!condition)
        throw std::runtime_error("native numerical fixture mismatch");
}

int main() {
    // Python diagnostics.py fixture: positively/negatively correlated AR
    // chains, a tied feature, and a constant feature. The odd draw count also
    // exercises omission of the middle draw when splitting chains.
    std::vector<Mat> trace(137, Mat(4, 4));
    uint32_t state = 20260928;
    // Integer recurrence ensures identical input values despite native fused
    // multiply-add versus Python's separate floating-point operations.
    const int persistence[3] = {91, -65, 45};
    for (int c = 0; c < 4; ++c) {
        int64_t previous[3] = {200000 * c, -100000 * c, 0};
        for (int t = 0; t < 137; ++t) {
            for (int j = 0; j < 3; ++j) {
                state = 1664525u * state + 1013904223u;
                int innovation = int(state >> 16) - 32768;
                previous[j] = persistence[j] * previous[j] / 100 + innovation;
                double value = previous[j] / 65536.;
                trace[t](c, j) = j == 2 ? std::floor(4 * value) : value;
            }
            trace[t](c, 3) = 7;
        }
    }
    Vec expected_rhat(4), expected_ess(4);
    expected_rhat << 1.1556395465361693, 1.0006117893581974, 1.0120672677985174, 1;
    expected_ess << 16.679682661090737, 544, 215.18760007766505, 544;
    require((rank_rhat(trace) - expected_rhat).cwiseAbs().maxCoeff() < 1e-12);
    require((bulk_ess(trace) - expected_ess).cwiseAbs().maxCoeff() < 1e-10);
    std::cout << "rank Rhat and bulk ESS passed\n";
}
