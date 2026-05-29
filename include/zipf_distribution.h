#pragma once

#include <cassert>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>

static inline uint64_t splitmix64_tiered(uint64_t& x)
{
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct TieredXoshiro256ss {
    uint64_t s[4];

    explicit TieredXoshiro256ss(uint64_t seed = 12345)
    {
        s[0] = splitmix64_tiered(seed);
        s[1] = splitmix64_tiered(seed);
        s[2] = splitmix64_tiered(seed);
        s[3] = splitmix64_tiered(seed);
    }

    static inline uint64_t rotl(uint64_t x, int k)
    {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next()
    {
        uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        uint64_t t = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);

        return result;
    }

    double nextDouble()
    {
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }

    uint32_t nextBounded(uint32_t bound)
    {
        uint32_t x = static_cast<uint32_t>(next());
        uint64_t m = static_cast<uint64_t>(x) * bound;
        uint32_t l = static_cast<uint32_t>(m);
        if (l < bound) {
            uint32_t t = (0u - bound) % bound;
            while (l < t) {
                x = static_cast<uint32_t>(next());
                m = static_cast<uint64_t>(x) * bound;
                l = static_cast<uint32_t>(m);
            }
        }
        return static_cast<uint32_t>(m >> 32);
    }
};

class TieredZipfAlias {
public:
    TieredZipfAlias(size_t n, double s, uint64_t seed = 12345)
        : n_(n), s_(s), rng_(seed)
    {
        assert(n_ > 1);
        assert(s_ > 0);
        prob_.resize(n_);
        alias_.resize(n_);
        buildAliasTable();
    }

    uint32_t sample()
    {
        uint32_t col = rng_.nextBounded(static_cast<uint32_t>(n_));
        double u = rng_.nextDouble();
        uint32_t idx = (u < prob_[col]) ? col : static_cast<uint32_t>(alias_[col]);
        return idx + 1;
    }

private:
    void buildAliasTable()
    {
        double h = 0.0;
        for (size_t i = 1; i <= n_; ++i) {
            h += 1.0 / std::pow(static_cast<double>(i), s_);
        }

        std::vector<long double> p(n_, 0.0);
        for (size_t i = 1; i <= n_; ++i) {
            long double pmf =
                1.0L / std::pow(static_cast<long double>(i), static_cast<long double>(s_)) / h;
            p[i - 1] = pmf * static_cast<long double>(n_);
        }

        std::queue<size_t> small;
        std::queue<size_t> large;
        for (size_t i = 0; i < n_; ++i) {
            (p[i] < 1.0 ? small : large).push(i);
        }

        while (!small.empty() && !large.empty()) {
            size_t s = small.front();
            size_t l = large.front();
            small.pop();
            large.pop();

            prob_[s] = static_cast<double>(p[s]);
            alias_[s] = l;
            p[l] = p[l] + p[s] - 1.0;
            (p[l] < 1.0 ? small : large).push(l);
        }

        while (!small.empty()) {
            size_t s = small.front();
            small.pop();
            prob_[s] = 1.0;
            alias_[s] = s;
        }
        while (!large.empty()) {
            size_t l = large.front();
            large.pop();
            prob_[l] = 1.0;
            alias_[l] = l;
        }
    }

    size_t n_;
    double s_;
    TieredXoshiro256ss rng_;
    std::vector<double> prob_;
    std::vector<size_t> alias_;
};
