#include "tiered_hive_api.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Args {
    size_t tier1_buckets = 1u << 20;
    double tier2_ratio = 0.05;
    double load_factor = 0.80;
    double exist_ratio = 1.0;
    size_t iterations = 4;
    size_t threads_per_block = 256;
    std::string metrics_csv;
    bool predictive_resize = false;
};

void print_help() {
    std::cout
        << "Usage: tiered_hive_lookup_benchmark [options]\n"
        << "  --tier1_buckets N          Tier 1 bucket count (default 2^20)\n"
        << "  --table_size P             Alias for tier1_buckets=2^P\n"
        << "  --tier2_ratio R            Initial T2 buckets = R*T1 buckets (default 0.05)\n"
        << "  --load_factor F            Prefill fraction of T1 slots (default 0.80)\n"
        << "  --lookup_exist_ratio R     Existing-key lookup ratio, 0.0-1.0 (default 1.0)\n"
        << "  --num_iterations N         Timed lookup iterations (default 4)\n"
        << "  --threads-per-block N      CUDA threads per block (default 256)\n"
        << "  --metrics_csv PATH         Append per-iteration metrics CSV\n"
        << "  --predictive_resize 0|1    Enable predictive Tier 2 growth during prefill\n";
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--tier1_buckets") args.tier1_buckets = std::stoull(next());
        else if (a == "--table_size") args.tier1_buckets = size_t{1} << std::stoull(next());
        else if (a == "--tier2_ratio") args.tier2_ratio = std::stod(next());
        else if (a == "--load_factor") args.load_factor = std::stod(next());
        else if (a == "--lookup_exist_ratio") args.exist_ratio = std::stod(next());
        else if (a == "--num_iterations") args.iterations = std::stoull(next());
        else if (a == "--threads-per-block") args.threads_per_block = std::stoull(next());
        else if (a == "--metrics_csv") args.metrics_csv = next();
        else if (a == "--predictive_resize") args.predictive_resize = std::stoi(next()) != 0;
        else if (a == "--help") {
            print_help();
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_help();
            std::exit(1);
        }
    }
    args.exist_ratio = std::max(0.0, std::min(1.0, args.exist_ratio));
    return args;
}

std::vector<uint32_t> shuffled_unique_keys(size_t n, std::mt19937& rng) {
    std::vector<uint32_t> keys(n);
    std::iota(keys.begin(), keys.end(), 1u);
    std::shuffle(keys.begin(), keys.end(), rng);
    return keys;
}

}  // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    size_t record_count = static_cast<size_t>(args.tier1_buckets *
                                              TieredSingleTable::SLOTS *
                                              args.load_factor);
    std::mt19937 rng(123);
    auto keys = shuffled_unique_keys(record_count, rng);

    std::vector<Operation> prefill_ops;
    prefill_ops.reserve(record_count);
    for (uint32_t key : keys) {
        prefill_ops.push_back(Operation{OperationType::INSERT, key});
    }

    size_t existing = static_cast<size_t>(static_cast<double>(record_count) * args.exist_ratio);
    std::vector<Operation> lookup_ops;
    lookup_ops.reserve(record_count);
    for (size_t i = 0; i < existing; ++i) {
        lookup_ops.push_back(Operation{OperationType::LOOKUP, keys[i]});
    }
    for (size_t i = existing; i < record_count; ++i) {
        lookup_ops.push_back(Operation{OperationType::LOOKUP,
                                      static_cast<uint64_t>(keys[i]) + record_count});
    }
    std::shuffle(lookup_ops.begin(), lookup_ops.end(), rng);

    TieredHiveRunConfig cfg;
    cfg.tier1_buckets = args.tier1_buckets;
    cfg.tier2_buckets = std::max<size_t>(1024, static_cast<size_t>(args.tier1_buckets *
                                                                   args.tier2_ratio));
    cfg.num_iterations = args.iterations;
    cfg.threads_per_block = args.threads_per_block;
    cfg.metrics_csv = args.metrics_csv;
    cfg.predictive_resize = args.predictive_resize || (PREDICTIVE_RESIZE != 0);
    cfg.load_factor_resize = (DYNAMIC_RESIZE != 0);
    cfg.adaptive_resize = (ADAPTIVE_RESIZE != 0);

    std::cout << "TieredHive lookup benchmark\n"
              << "  T1 buckets: " << cfg.tier1_buckets << "\n"
              << "  T2 buckets: " << cfg.tier2_buckets << "\n"
              << "  prefill records: " << prefill_ops.size() << "\n"
              << "  lookup ops: " << lookup_ops.size() << "\n"
              << "  lookup exist ratio: " << args.exist_ratio << "\n"
              << "  predictive resize: " << cfg.predictive_resize << "\n"
              << "  load-factor resize: " << cfg.load_factor_resize << "\n"
              << "  adaptive resize: " << cfg.adaptive_resize << "\n";

    TieredHiveMetrics m = tiered_hive_run_lookup_after_prefill(prefill_ops, lookup_ops, cfg);
    std::cout << "Average/last lookup batch time: " << m.elapsed_ms << " ms\n"
              << "Lookup throughput: " << m.throughput_mops << " Mops/s\n"
              << "T1 load factor: " << (m.tier1_load_factor * 100.0) << "%\n"
              << "T2 load factor: " << (m.tier2_load_factor * 100.0) << "%\n"
              << "Redirected T1 buckets: " << m.redirected_buckets << "\n"
              << "Stash used: " << m.stash_used << "\n"
              << "Found lookups: " << m.successful_ops << "\n"
              << "Missed lookups: " << m.failed_ops << "\n";
    return 0;
}
