#pragma once
#include "core.hpp"
#include <deque>
#include <istream>
#include <memory>
#include <ostream>
#include <sstream>
#include <string_view>
#include <type_traits>

namespace byom {
// Checkpoints contain values only. Native function pointers and model contexts
// are supplied again by the caller when resuming.
inline uint64_t checksum(std::string_view s, uint64_t h = 14695981039346656037ULL) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}
class Writer {
    std::ostream* stream = nullptr;
    bool hash = true;
    uint64_t value = checksum("");
    void bytes(const void *p, size_t n) {
        if (stream && !stream->write(static_cast<const char *>(p), n))
            throw std::runtime_error("cannot write checkpoint");
        if (hash && n) value = checksum({static_cast<const char*>(p), n}, value);
    }

  public:
    Writer() = default; // Digest only, for the model fingerprint.
    explicit Writer(std::ostream &s, bool hash = false) : stream(&s), hash(hash) {}
    uint64_t digest() const { return value; }
    template <class... T> void operator()(const T &...x) { (one(x), ...); }
    template <class T, std::enable_if_t<std::is_arithmetic_v<T> || std::is_enum_v<T>, int> = 0>
    void one(const T &x) {
        bytes(&x, sizeof(x));
    }
    void one(const std::string &s) {
        one(uint64_t(s.size()));
        bytes(s.data(), s.size());
    }
    template <class S, int R, int C, int O, int MR, int MC>
    void one(const Eigen::Matrix<S, R, C, O, MR, MC> &m) {
        one(int64_t(m.rows()));
        one(int64_t(m.cols()));
        bytes(m.data(), sizeof(S) * m.size());
    }
    template <class T> void one(const std::vector<T> &v) {
        one(uint64_t(v.size()));
        for (const auto &x : v)
            one(x);
    }
    template <class T> void one(const std::shared_ptr<const T>& value) { one(*value); }
    template <class T> void one(const std::deque<T> &v) {
        one(uint64_t(v.size()));
        for (const auto &x : v)
            one(x);
    }
    template <class K, class V> void one(const std::map<K, V> &v) {
        one(uint64_t(v.size()));
        for (const auto &x : v) {
            one(x.first);
            one(x.second);
        }
    }
    void one(const RNG &r) {
        std::ostringstream out;
        out << r;
        one(out.str());
    }
    template <class T>
    auto one(const T &x) -> decltype(const_cast<T &>(x).serialize(*this), void()) {
        const_cast<T &>(x).serialize(*this);
    }
};
class Reader {
    std::istream &stream;
    uint64_t remaining;
    void bytes(void *p, size_t n) {
        if (n > remaining)
            throw std::runtime_error("truncated checkpoint");
        stream.read(static_cast<char *>(p), n);
        remaining -= n;
        if (!stream)
            throw std::runtime_error("cannot read checkpoint");
    }
    uint64_t length() {
        uint64_t n;
        one(n);
        if (n > remaining + 1)
            throw std::runtime_error("invalid checkpoint length");
        return n;
    }

  public:
    Reader(std::istream &s, uint64_t size) : stream(s), remaining(size) {}
    template <class... T> void operator()(T &...x) { (one(x), ...); }
    template <class T, std::enable_if_t<std::is_arithmetic_v<T> || std::is_enum_v<T>, int> = 0>
    void one(T &x) {
        bytes(&x, sizeof(x));
    }
    void one(std::string &s) {
        auto n = length();
        s.resize(n);
        bytes(s.data(), n);
    }
    template <class S, int R, int C, int O, int MR, int MC>
    void one(Eigen::Matrix<S, R, C, O, MR, MC> &m) {
        int64_t rows, cols;
        one(rows);
        one(cols);
        if (rows < 0 || cols < 0 ||
            (cols && uint64_t(rows) > remaining / sizeof(S) / uint64_t(cols)) ||
            (R != Eigen::Dynamic && rows != R) || (C != Eigen::Dynamic && cols != C))
            throw std::runtime_error("invalid checkpoint matrix dimensions");
        m.resize(rows, cols);
        bytes(m.data(), sizeof(S) * m.size());
    }
    template <class T> void one(std::vector<T> &v) {
        auto n = length();
        v.resize(n);
        for (auto &x : v)
            one(x);
    }
    template <class T> void one(std::shared_ptr<const T>& value) {
        auto item = std::make_shared<T>();
        one(*item);
        value = std::move(item);
    }
    template <class T> void one(std::deque<T> &v) {
        auto n = length();
        v.resize(n);
        for (auto &x : v)
            one(x);
    }
    template <class K, class V> void one(std::map<K, V> &v) {
        auto n = length();
        v.clear();
        for (uint64_t i = 0; i < n; ++i) {
            K k;
            V x;
            one(k);
            one(x);
            v.emplace(std::move(k), std::move(x));
        }
    }
    void one(RNG &r) {
        std::string s;
        one(s);
        std::istringstream in(s);
        in >> r;
        if (!in)
            throw std::runtime_error("invalid checkpoint RNG");
    }
    template <class T> auto one(T &x) -> decltype(x.serialize(*this), void()) {
        x.serialize(*this);
    }
    bool complete() const { return remaining == 0; }
};
} // namespace byom
