#include "tiered_hive_api.h"

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Args {
    size_t tier1_buckets = 1u << 20;
    double tier2_ratio = 0.25;
    size_t n_operations = 0;
    double load_factor = 0.80;
    double insert_ratio = 1.0;
    double lookup_ratio = 0.0;
    double delete_ratio = 0.0;
    size_t iterations = 1;
    size_t threads_per_block = 256;
    std::string distribution = "uniform";
    std::string metrics_csv;
    bool predictive_resize = false;
    bool load_factor_resize = false;
};

void print_help() {
    std::cout
        << "Usage: tiered_hive_benchmark [options]\n"
        << "  --tier1_buckets N       Tier 1 bucket count (default 2^20)\n"
        << "  --num_buckets N         Alias for --tier1_buckets\n"
        << "  --table_size P          Alias for tier1_buckets=2^P\n"
        << "  --tier2_ratio R         Initial T2 buckets = R*T1 buckets (default 0.25)\n"
        << "  --n_operations N        Number of operations (default load_factor*T1 slots)\n"
        << "  --num_ops N             Alias for --n_operations\n"
        << "  --load_factor F         Used only when n_operations is omitted\n"
        << "  --insert_ratio R        Insert ratio (default 1.0)\n"
        << "  --lookup_ratio R        Lookup ratio (default 0.0)\n"
        << "  --delete_ratio R        Delete ratio (default 0.0)\n"
        << "  --distribution NAME     uniform, unique, or zipf (default uniform)\n"
        << "  --num_iterations N      Batch iterations (default 1)\n"
        << "  --threads-per-block N   CUDA threads per block (default 256)\n"
        << "  --metrics_csv PATH      Append per-iteration metrics CSV\n"
        << "  --predictive_resize 0|1 Enable predictive Tier 2 growth\n"
        << "  --load_factor_resize 0|1 Enable reactive Tier 2 load-factor growth\n";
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
        if (a == "--tier1_buckets" || a == "--num_buckets") {
            args.tier1_buckets = std::stoull(next());
        }
        else if (a == "--table_size") args.tier1_buckets = size_t{1} << std::stoull(next());
        else if (a == "--tier2_ratio") args.tier2_ratio = std::stod(next());
        else if (a == "--n_operations" || a == "--num_ops") {
            args.n_operations = std::stoull(next());
        }
        else if (a == "--load_factor") args.load_factor = std::stod(next());
        else if (a == "--insert_ratio") args.insert_ratio = std::stod(next());
        else if (a == "--lookup_ratio") args.lookup_ratio = std::stod(next());
        else if (a == "--delete_ratio") args.delete_ratio = std::stod(next());
        else if (a == "--distribution") args.distribution = next();
        else if (a == "--num_iterations") args.iterations = std::stoull(next());
        else if (a == "--threads-per-block") args.threads_per_block = std::stoull(next());
        else if (a == "--metrics_csv") args.metrics_csv = next();
        else if (a == "--predictive_resize") args.predictive_resize = std::stoi(next()) != 0;
        else if (a == "--load_factor_resize") args.load_factor_resize = std::stoi(next()) != 0;
        else if (a == "--help") {
            print_help();
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_help();
            std::exit(1);
        }
    }
    return args;
}

uint32_t zipf_key(std::mt19937& rng, uint32_t max_key) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double x = u(rng);
    // Cheap heavy-tail approximation: many small keys, occasional large keys.
    uint32_t k = static_cast<uint32_t>(std::pow(x, 2.0) * max_key) + 1;
    return k > max_key ? max_key : k;
}

std::vector<Operation> make_ops(const Args& args) {
    size_t n = args.n_operations;
    if (n == 0) {
        n = static_cast<size_t>(args.tier1_buckets * TieredSingleTable::SLOTS *
                                args.load_factor);
    }
    uint32_t max_key = static_cast<uint32_t>(std::max<size_t>(n, 1));
    std::vector<Operation> ops;
    ops.reserve(n);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> choice(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> uniform_key(1, max_key);
    std::vector<uint32_t> unique_keys;
    if (args.distribution == "unique") {
        unique_keys.resize(n);
        std::iota(unique_keys.begin(), unique_keys.end(), 1u);
        std::shuffle(unique_keys.begin(), unique_keys.end(), rng);
    }

    for (size_t i = 0; i < n; ++i) {
        double r = choice(rng);
        OperationType type = OperationType::INSERT;
        if (r < args.insert_ratio) type = OperationType::INSERT;
        else if (r < args.insert_ratio + args.lookup_ratio) type = OperationType::LOOKUP;
        else type = OperationType::DELETE;

        uint32_t key = 0;
        if (args.distribution == "unique") {
            key = unique_keys[i];
        } else if (args.distribution == "zipf" || args.distribution == "skewed") {
            key = zipf_key(rng, max_key);
        } else {
            key = uniform_key(rng);
        }
        ops.push_back(Operation{type, key});
    }
    return ops;
}

}  // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    std::vector<Operation> ops = make_ops(args);

    TieredHiveRunConfig cfg;
    cfg.tier1_buckets = args.tier1_buckets;
    cfg.tier2_buckets = std::max<size_t>(1024, static_cast<size_t>(args.tier1_buckets *
                                                                   args.tier2_ratio));
    cfg.num_iterations = args.iterations;
    cfg.threads_per_block = args.threads_per_block;
    cfg.metrics_csv = args.metrics_csv;
    cfg.predictive_resize = args.predictive_resize || (PREDICTIVE_RESIZE != 0);
    cfg.load_factor_resize = args.load_factor_resize || (DYNAMIC_RESIZE != 0);
    cfg.adaptive_resize = (ADAPTIVE_RESIZE != 0);

    std::cout << "TieredHive benchmark\n"
              << "  T1 buckets: " << cfg.tier1_buckets << "\n"
              << "  T2 buckets: " << cfg.tier2_buckets << "\n"
              << "  operations: " << ops.size() << "\n"
              << "  distribution: " << args.distribution << "\n"
              << "  predictive resize: " << cfg.predictive_resize << "\n"
              << "  load-factor resize: " << cfg.load_factor_resize << "\n"
              << "  adaptive resize: " << cfg.adaptive_resize << "\n";

    TieredHiveMetrics m = tiered_hive_run(ops, cfg);
    std::cout << "Average/last batch time: " << m.elapsed_ms << " ms\n"
              << "Throughput: " << m.throughput_mops << " Mops/s\n"
              << "T1 load factor: " << (m.tier1_load_factor * 100.0) << "%\n"
              << "T2 load factor: " << (m.tier2_load_factor * 100.0) << "%\n"
              << "Redirected T1 buckets: " << m.redirected_buckets << "\n"
              << "Stash used: " << m.stash_used << "\n"
              << "Successful ops: " << m.successful_ops << "\n"
              << "Failed ops: " << m.failed_ops << "\n";
    return 0;
}
