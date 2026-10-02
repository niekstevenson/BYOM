#pragma once
#include <byom/scorer.hpp>

namespace byom {
// Worker proposals are replayed in a deterministic order at cross-talk.
struct ProposalTape {
    std::vector<std::array<int, 4>> keys;
    std::vector<double> values;
    void append(const std::array<int,3>& order, int f, const Mat& x, const Mat& y, const Vec& a, const Vec& b) {
        for (int r = 0; r < x.rows(); ++r) {
            keys.push_back({order[0], order[1], order[2], f});
            values.push_back(a[r]);
            values.push_back(b[r]);
            for (int j = 0; j < x.cols(); ++j) values.push_back(x(r, j));
            for (int j = 0; j < x.cols(); ++j) values.push_back(y(r, j));
        }
    }
    void replay(int begin, int end, Mat& x, Mat& y, Vec& a, Vec& b, const ProposalObserver& observer) const {
        const int dimension = x.cols();
        const int width = 2 + 2 * dimension;
        for (int i = begin; i < end; ++i) {
            const double* data = values.data() + i * width;
            a[0] = data[0];
            b[0] = data[1];
            for (int j = 0; j < dimension; ++j) {
                x(0,j) = data[2+j];
                y(0,j) = data[2+dimension+j];
            }
            observer(keys[i][3], x, y, a, b);
        }
    }
};
} // namespace byom
