#include <byom/covariance.hpp>
#include "scatter.hpp"

namespace byom {
namespace {
using Node = CovarianceModel::Node;
using Shape = std::pair<int, int>;

// Trace structural dependencies once. An overwritten entry may still be used
// by a previous read, including the right-hand side of its own assignment.
int free_entries(CovarianceModel& model, const std::vector<Shape>& shape) {
    std::vector<Eigen::ArrayXXi> used;
    for (auto [r, c] : shape) used.emplace_back(Eigen::ArrayXXi::Zero(r, c));
    used.back().setOnes();
    int k = shape.size();
    for (auto it = model.nodes.rbegin(); it != model.nodes.rend(); ++it) {
        auto& h = used[--k];
        if (it->op == Node::Constant || !h.any()) continue;
        auto& a = used[it->left];
        auto& b = used[it->right];
        switch (it->op) {
        case Node::Subset:
            for (int i = 0; i < it->count; ++i) a(it->offset(i)) |= h(i);
            break;
        case Node::Replace:
            for (int i = 0; i < it->count; ++i) {
                b(b.size() == 1 ? 0 : i) |= h(it->offset(i));
                h(it->offset(i)) = 0;
            }
            a = a.max(h);
            break;
        case Node::Stack: a = a.max(h.topRows(a.rows())); b = b.max(h.bottomRows(b.rows())); break;
        case Node::Bind: a = a.max(h.leftCols(a.cols())); b = b.max(h.rightCols(b.cols())); break;
        case Node::Product:
            for (int i = 0; i < a.rows(); ++i) if (h.row(i).any()) a.row(i).setOnes();
            for (int j = 0; j < b.cols(); ++j) if (h.col(j).any()) b.col(j).setOnes();
            break;
        case Node::Inverse: a.setOnes(); break;
        case Node::Transpose: a = a.max(h.transpose()); break;
        case Node::Diagonal: a = a.max(h.matrix().diagonal().array()); break;
        case Node::Add: case Node::Subtract: case Node::Multiply:
            if (b.size() == 1) b(0) = 1; else b = b.max(h);
            [[fallthrough]];
        default:
            if (a.size() == 1) a(0) = 1; else a = a.max(h);
        }
    }
    int width = 0;
    for (size_t i = 0; i < model.parameters.size(); ++i) {
        auto& active = model.parameters[i].active;
        active.clear();
        for (int j = 0; j < used[i].size(); ++j) if (used[i](j)) active.push_back(j);
        width += active.size();
    }
    return width;
}
} // namespace

void CovarianceModel::compile(int d) {
    std::vector<Shape> shape;
    for (auto& p : parameters) {
        const auto n = p.scale.size();
        if (p.rows < 1 || p.cols < 1 || int64_t(p.rows) * p.cols != n || p.mean.size() != n ||
            !p.mean.allFinite() || !p.scale.allFinite() || (p.scale.array() <= 0).any() || !(p.df >= 0))
            throw std::invalid_argument("invalid covariance parameter " + p.name);
        if (p.output < 0) p.output = shape.size();
        shape.emplace_back(p.rows, p.cols);
    }
    for (auto& op : nodes) {
        if (op.op == Node::Constant) {
            shape.emplace_back(op.value.rows(), op.value.cols());
            continue;
        }
        if (op.right < 0 || op.right >= int(shape.size())) throw std::invalid_argument("invalid covariance operand");
        auto [r, c] = shape.at(op.left);
        if (op.op == Node::Subset || op.op == Node::Replace) {
            const auto& index = op.index;
            if (index.size() == 1 && index[0] > 0 && index[0] <= r * c) {
                op.start = index[0] - 1;
                op.count = 1;
                r = c = 1;
            } else if (index.size() == 2 && index[0] >= 0 && index[0] <= r &&
                       index[1] >= 0 && index[1] <= c) {
                op.start = std::max(0, index[0] - 1) + r * std::max(0, index[1] - 1);
                op.stride = index[0] ? r : 1;
                if (index[0]) r = 1;
                if (index[1]) c = 1;
                op.count = r * c;
            } else throw std::invalid_argument("covariance subscript out of bounds");
            op.rows = r;
            if (op.op == Node::Replace) {
                const auto [m, n] = shape[op.right];
                if (m * n != 1 && m * n != op.count)
                    throw std::invalid_argument("replacement must be a scalar or match the indexed length");
                std::tie(r, c) = shape[op.left];
            }
        } else if (op.op == Node::Stack) {
            if (shape.at(op.right).second != c) throw std::invalid_argument("rbind requires equal column counts");
            r += shape[op.right].first;
        } else if (op.op == Node::Bind) {
            if (shape.at(op.right).first != r) throw std::invalid_argument("cbind requires equal row counts");
            c += shape[op.right].second;
        } else if (op.op == Node::Product) {
            const auto [m, n] = shape.at(op.right);
            if (m != c) throw std::invalid_argument("incompatible dimensions in %*%");
            c = n;
        } else if (op.op == Node::Transpose) std::swap(r, c);
        else if (op.op == Node::Diagonal) {
            if (c != 1) throw std::invalid_argument("diag requires a column vector");
            c = r;
        } else if (op.op == Node::Inverse && r != c) throw std::invalid_argument("solve requires a square matrix");
        else if (op.op == Node::Add || op.op == Node::Subtract || op.op == Node::Multiply) {
            const auto b = shape.at(op.right);
            if (r == 1 && c == 1) std::tie(r, c) = b;
            else if (b != Shape{r,c} && b != Shape{1,1})
                throw std::invalid_argument("elementwise operations require equal shapes or a scalar");
        }
        shape.emplace_back(r, c);
    }
    if (parameters.empty() || shape.back() != Shape{d,d})
        throw std::invalid_argument("covariance must return one row and column per random coefficient");
    for (const auto& p : parameters)
        if (shape.at(p.output) != Shape{p.rows, p.cols})
            throw std::invalid_argument("indexed parameter must retain its declared dimensions");
    width = free_entries(*this, shape);
    if (!width) throw std::invalid_argument("covariance must use at least one free parameter");
}

void CovarianceModel::evaluate(const Vec& x, std::vector<Mat>& v, int last, double unused) const {
    v.resize(std::max(parameters.size(), size_t(last + 1)));
    int k = 0, i = 0;
    for (const auto& p : parameters) {
        auto& y = v[k++];
        y.resize(p.rows, p.cols);
        if (int(p.active.size()) != y.size()) y.setConstant(unused);
        for (int j : p.active) {
            const double z = x[i++];
            y(j) = p.df ? p.scale[j] * std::exp(z) : p.mean[j] + p.scale[j] * z;
        }
    }
    for (; k <= last; ++k) {
        const auto& op = nodes[k - parameters.size()];
        auto& y = v[k];
        if (op.op == Node::Constant) { y = op.value; continue; }
        const auto& a = v[op.left];
        const auto& b = v[op.right];
        switch (op.op) {
        case Node::Subset:
            y.resize(op.rows, op.count / op.rows);
            for (int j = 0; j < op.count; ++j) y(j) = a(op.offset(j));
            break;
        case Node::Replace:
            y = a;
            for (int j = 0; j < op.count; ++j) y(op.offset(j)) = b(b.size() == 1 ? 0 : j);
            break;
        case Node::Stack: y.resize(a.rows() + b.rows(), a.cols()); y << a, b; break;
        case Node::Bind: y.resize(a.rows(), a.cols() + b.cols()); y << a, b; break;
        case Node::Product: y.noalias() = a * b; break;
        case Node::Transpose: y = a.transpose(); break;
        case Node::Diagonal: y = a.col(0).asDiagonal(); break;
        case Node::Square: y = a.array().square(); break;
        case Node::Exp: y = a.array().exp(); break;
        case Node::Tanh: y = a.array().tanh(); break;
        case Node::Inverse: y = a.inverse(); break;
        case Node::Multiply:
            if (a.size() == 1) y = a(0,0) * b;
            else if (b.size() == 1) y = b(0,0) * a;
            else y = a.cwiseProduct(b);
            break;
        case Node::Add: case Node::Subtract: {
            const double sign = op.op == Node::Add ? 1 : -1;
            if (a.size() == 1) y = a(0,0) + sign * b.array();
            else if (b.size() == 1) y = a.array() + sign * b(0,0);
            else y = a + sign * b;
            break;
        }
        case Node::Constant: break;
        }
    }
}

Mat CovarianceModel::factor(const Vec& x, std::vector<Mat>& v) const {
    evaluate(x, v, parameters.size() + nodes.size() - 1, 0);
    const Mat& s = v.back();
    Mat lower = symmetric(s);
    Eigen::LLT<Eigen::Ref<Mat>> llt(lower);
    if (llt.info() != Eigen::Success || !s.isApprox(s.transpose(), 1e-10))
        lower.setConstant(std::numeric_limits<double>::quiet_NaN());
    else lower.triangularView<Eigen::StrictlyUpper>().setZero();
    return lower;
}

// Accumulate matrix adjoints, including every use of a shared parameter.
void CovarianceModel::reverse(const std::vector<Mat>& v, Mat seed, Vec& gradient) const {
    std::vector<Mat> g(v.size());
    for (int i = 0; i < int(v.size()) - 1; ++i) g[i].setZero(v[i].rows(), v[i].cols());
    g.back() = std::move(seed);
    int k = v.size();
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        auto& h = g[--k];
        const int a = it->left, b = it->right;
        switch (it->op) {
        case Node::Constant: break;
        case Node::Subset:
            for (int j = 0; j < it->count; ++j) g[a](it->offset(j)) += h(j);
            break;
        case Node::Replace:
            for (int j = 0; j < it->count; ++j) {
                g[b](g[b].size() == 1 ? 0 : j) += h(it->offset(j));
                h(it->offset(j)) = 0;
            }
            g[a] += h;
            break;
        case Node::Stack: g[a] += h.topRows(v[a].rows()); g[b] += h.bottomRows(v[b].rows()); break;
        case Node::Bind: g[a] += h.leftCols(v[a].cols()); g[b] += h.rightCols(v[b].cols()); break;
        case Node::Product:
            g[a].noalias() += h * v[b].transpose();
            g[b].noalias() += v[a].transpose() * h;
            break;
        case Node::Transpose: g[a] += h.transpose(); break;
        case Node::Diagonal: g[a].col(0) += h.diagonal(); break;
        case Node::Square: g[a].array() += 2 * h.array() * v[a].array(); break;
        case Node::Exp: g[a].array() += h.array() * v[k].array(); break;
        case Node::Tanh: g[a].array() += h.array() * (1 - v[k].array().square()); break;
        case Node::Inverse: g[a].noalias() -= v[k].transpose() * h * v[k].transpose(); break;
        case Node::Multiply:
            for (auto [i, j] : {std::pair{a,b}, std::pair{b,a}}) {
                if (v[i].size() == 1) g[i](0,0) += h.cwiseProduct(v[j]).sum();
                else if (v[j].size() == 1) g[i] += h * v[j](0,0);
                else g[i] += h.cwiseProduct(v[j]);
            }
            break;
        case Node::Add: case Node::Subtract: {
            const double sign = it->op == Node::Add ? 1 : -1;
            if (v[a].size() == 1) g[a](0,0) += h.sum(); else g[a] += h;
            if (v[b].size() == 1) g[b](0,0) += sign * h.sum(); else g[b] += sign * h;
            break;
        }
        }
    }
    int i = 0;
    for (int j = 0; j < int(parameters.size()); ++j) {
        const auto& p = parameters[j];
        for (int index : p.active)
            gradient[i++] += g[j](index) * (p.df ? v[j](index) : p.scale[index]);
    }
}

// Conditional on effects the entire data contribution is their scatter matrix.
// Neither a leapfrog step nor the Metropolis correction calls the likelihood.
Vec CovarianceModel::update(RNG& rng, Vec x, const Mat& effects, int scans) const {
    const double n = effects.rows();
    const int d = effects.cols();
    const Mat data = n > d && !effects.isZero(0.) ? detail::gram_factor(effects) : Mat(effects.transpose());
    std::vector<Mat> values;
    auto evaluate = [&](const Vec& position, Vec& gradient) {
        const Mat L = factor(position, values);
        if (!L.allFinite()) return neg_inf;
        const Mat inverse = L.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
        const Mat white = inverse * data;
        const double prior = density(position, &gradient);
        Mat score = white * white.transpose();
        score.diagonal().array() -= n;
        reverse(values, .5 * inverse.transpose() * score * inverse, gradient);
        return prior - n * L.diagonal().array().log().sum() - .5 * white.squaredNorm();
    };
    Vec gradient;
    double value = evaluate(x, gradient);
    const double root = std::sqrt(std::sqrt(double(width)));
    const int steps = 1 + int(1.4 * root);
    for (int s = 0; s < scans; ++s) {
        Vec proposal = x;
        const double h = (.35 + uniform(rng)) / (root * std::sqrt(1 + n));
        Vec momentum = normal_vector(rng, width), g = gradient;
        const double initial = value - .5 * momentum.squaredNorm();
        double endpoint = value;
        momentum += (.5 * h) * gradient;
        for (int i = 0; i < steps; ++i) {
            proposal += h * momentum;
            endpoint = evaluate(proposal, g);
            if (!std::isfinite(endpoint)) break;
            momentum += (i + 1 == steps ? .5 * h : h) * g;
        }
        if (std::isfinite(endpoint) && std::log(uniform(rng)) < endpoint - .5 * momentum.squaredNorm() - initial) {
            x.swap(proposal);
            gradient.swap(g);
            value = endpoint;
        }
    }
    return x;
}
} // namespace byom
