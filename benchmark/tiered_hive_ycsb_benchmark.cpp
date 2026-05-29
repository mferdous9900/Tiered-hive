#include "tiered_hive_api.h"
#include "zipf_distribution.h"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct Args {
    size_t tier1_buckets = 1u << 20;
    double tier2_ratio = 0.05;
    double load_factor = 0.80;
    size_t n_operations = 1u << 20;
    std::string workload = "A";
    size_t iterations = 1;
    size_t threads_per_block = 256;
    double recent_route_min_lf = 0.93;
    int route_recent_to_t2_override = -1;
    int recent_window_override = -1;
    std::string metrics_csv;
    bool predictive_resize = false;
    uint64_t seed = 123;
    double zipf_theta = 1.5;
};

void print_help()
{
    std::cout
        << "Usage: tiered_hive_ycsb [options]\n"
        << "  --tier1_buckets N          Tier 1 bucket count (default 2^20)\n"
        << "  --table_size P             Alias for tier1_buckets=2^P\n"
        << "  --tier2_ratio R            Initial T2 buckets = R*T1 buckets (default 0.05)\n"
        << "  --load_factor F            Prefill fraction of T1 slots (default 0.80)\n"
        << "  --num_operations_ycsb N    Timed YCSB workload operations (default 2^20)\n"
        << "  --ycsb_workload_type A|B|C|D|F\n"
        << "  --num_iterations N         Timed workload iterations (default 1)\n"
        << "  --threads-per-block N      CUDA threads per block (default 256)\n"
        << "  --recent_window 0|1        Use direct append/latest window for D (default 1)\n"
        << "  --recent_route_min_lf F    Route D latest keys to T2 only at/above F (default 0.93)\n"
        << "  --route_recent_to_t2 0|1   Override adaptive latest-key routing\n"
        << "  --metrics_csv PATH         Append per-iteration metrics CSV\n"
        << "  --predictive_resize 0|1    Enable predictive Tier 2 growth\n"
        << "  --seed N                   Deterministic YCSB-style Zipf/shuffle seed (default 123)\n"
        << "  --zipf_theta F             Key skew parameter; 0 means uniform (default 1.5)\n";
}

Args parse_args(int argc, char** argv)
{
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
        else if (a == "--num_operations_ycsb") args.n_operations = std::stoull(next());
        else if (a == "--ycsb_workload_type") args.workload = next();
        else if (a == "--num_iterations") args.iterations = std::stoull(next());
        else if (a == "--threads-per-block") args.threads_per_block = std::stoull(next());
        else if (a == "--recent_window") args.recent_window_override = std::stoi(next());
        else if (a == "--recent_route_min_lf") args.recent_route_min_lf = std::stod(next());
        else if (a == "--route_recent_to_t2") args.route_recent_to_t2_override = std::stoi(next());
        else if (a == "--metrics_csv") args.metrics_csv = next();
        else if (a == "--predictive_resize") args.predictive_resize = std::stoi(next()) != 0;
        else if (a == "--seed") args.seed = std::stoull(next());
        else if (a == "--zipf_theta") args.zipf_theta = std::stod(next());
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

std::vector<Operation> make_prefill(size_t record_count)
{
    std::vector<Operation> ops;
    ops.reserve(record_count);
    for (uint32_t key = 1; key <= static_cast<uint32_t>(record_count); ++key) {
        ops.push_back(Operation{OperationType::INSERT, key});
    }
    return ops;
}

std::vector<Operation> make_ycsb_workload(const Args& args, size_t record_count)
{
    double read_ratio = 0.5;
    double update_ratio = 0.5;
    double rmw_ratio = 0.0;
    double latest_insert_ratio = 0.0;

    if (args.workload == "B") {
        read_ratio = 0.95;
        update_ratio = 0.05;
    } else if (args.workload == "C") {
        read_ratio = 1.0;
        update_ratio = 0.0;
    } else if (args.workload == "D") {
        read_ratio = 0.95;
        update_ratio = 0.0;
        latest_insert_ratio = 0.05;
    } else if (args.workload == "F") {
        read_ratio = 0.5;
        update_ratio = 0.0;
        rmw_ratio = 0.5;
    }

    size_t num_reads = std::min(static_cast<size_t>(args.n_operations * read_ratio),
                                record_count);
    size_t num_updates = std::min(static_cast<size_t>(args.n_operations * update_ratio),
                                  record_count);
    size_t num_rmws = std::min(static_cast<size_t>(args.n_operations * rmw_ratio),
                               record_count);
    size_t num_latest_inserts =
        std::min(static_cast<size_t>(args.n_operations * latest_insert_ratio), record_count);

    std::cout << "YCSB workload ops - reads: " << num_reads
              << ", updates: " << num_updates
              << ", rmws: " << num_rmws
              << ", latest inserts: " << num_latest_inserts << "\n";

    std::vector<Operation> ops;
    ops.reserve(num_reads + num_updates + num_rmws + num_latest_inserts);
    TieredZipfAlias zipf(std::max<size_t>(record_count, 2), args.zipf_theta > 0.0 ? args.zipf_theta : 1.0, args.seed);
    std::mt19937 key_rng(static_cast<uint32_t>(args.seed ^ 0x9e3779b9U));
    std::uniform_int_distribution<uint32_t> uniform_key(1, static_cast<uint32_t>(record_count));
    auto sample_existing_key = [&]() -> uint64_t {
        if (args.zipf_theta <= 0.0) {
            return uniform_key(key_rng);
        }
        return zipf.sample();
    };

    std::vector<uint64_t> latest_insert_keys;
    latest_insert_keys.reserve(num_latest_inserts);
    for (size_t i = 0; i < num_latest_inserts; ++i) {
        uint64_t key = record_count + i + 1;
        ops.push_back(Operation{OperationType::INSERT, key});
        latest_insert_keys.push_back(key);
    }

    for (size_t i = 0; i < num_reads; ++i) {
        uint64_t key = 0;
        if (args.workload == "D" && !latest_insert_keys.empty()) {
            key = latest_insert_keys[i % latest_insert_keys.size()];
        } else {
            key = sample_existing_key();
        }
        ops.push_back(Operation{OperationType::LOOKUP, key});
    }

    for (size_t i = 0; i < num_updates; ++i) {
        ops.push_back(Operation{OperationType::INSERT, sample_existing_key()});
    }

    for (size_t i = 0; i < num_rmws; ++i) {
        // TieredHive currently treats RMW as an update-style insert so YCSB-F
        // remains executable without adding a separate atomic increment path.
        ops.push_back(Operation{OperationType::INSERT, sample_existing_key()});
    }

    std::mt19937 rng(static_cast<uint32_t>(args.seed));
    std::shuffle(ops.begin(), ops.end(), rng);
    return ops;
}

}  // namespace

int main(int argc, char** argv)
{
    Args args = parse_args(argc, argv);
    size_t record_count = static_cast<size_t>(args.tier1_buckets *
                                              TieredSingleTable::SLOTS *
                                              args.load_factor);
    size_t recent_window_capacity = 0;
    if (args.workload == "D") {
        recent_window_capacity =
            std::min(static_cast<size_t>(args.n_operations * 0.05), record_count);
    }
    auto prefill_ops = make_prefill(record_count);
    auto workload_ops = make_ycsb_workload(args, record_count);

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
    if (args.workload == "D") {
        cfg.use_recent_window = true;
        if (args.recent_window_override >= 0) {
            cfg.use_recent_window = args.recent_window_override != 0;
        }
        cfg.recent_window_capacity = cfg.use_recent_window ? recent_window_capacity : 0;

        cfg.route_recent_to_t2 =
            !cfg.use_recent_window && args.load_factor >= args.recent_route_min_lf;
        if (args.route_recent_to_t2_override >= 0) {
            cfg.route_recent_to_t2 = args.route_recent_to_t2_override != 0;
        }
        cfg.recent_key_threshold = static_cast<uint32_t>(record_count);
    }

    std::cout << "TieredHive YCSB workload " << args.workload << "\n"
              << "  T1 buckets: " << cfg.tier1_buckets << "\n"
              << "  T2 buckets: " << cfg.tier2_buckets << "\n"
              << "  prefill records: " << prefill_ops.size() << "\n"
              << "  timed workload ops: " << workload_ops.size() << "\n"
              << "  zipf theta: " << args.zipf_theta << "\n"
              << "  recent window: " << cfg.use_recent_window
              << " (" << cfg.recent_window_capacity << " slots)\n"
              << "  route recent keys to T2: " << cfg.route_recent_to_t2 << "\n"
              << "  predictive resize: " << cfg.predictive_resize << "\n"
              << "  load-factor resize: " << cfg.load_factor_resize << "\n"
              << "  adaptive resize: " << cfg.adaptive_resize << "\n"
              << "  vectorized scan: " << TIERED_USE_VECTORIZED_SCAN << "\n"
              << "  early update exit: " << TIERED_USE_EARLY_UPDATE_EXIT << "\n";

    TieredHiveMetrics m = tiered_hive_run_after_prefill(prefill_ops, workload_ops, cfg);
    std::cout << "Average/last workload time: " << m.elapsed_ms << " ms\n"
              << "Throughput: " << m.throughput_mops << " Mops/s\n"
              << "T1 load factor: " << (m.tier1_load_factor * 100.0) << "%\n"
              << "T2 load factor: " << (m.tier2_load_factor * 100.0) << "%\n"
              << "T1 occupied slots: " << m.tier1_occupied << "\n"
              << "T2 occupied slots: " << m.tier2_occupied << "\n"
              << "Redirected T1 buckets: " << m.redirected_buckets << "\n"
              << "Stash used: " << m.stash_used << "\n"
              << "Recent window slots: " << m.recent_window_capacity << "\n"
              << "Estimated memory bytes: " << m.total_memory_bytes << "\n"
              << "Estimated memory MiB: "
              << (static_cast<double>(m.total_memory_bytes) / (1024.0 * 1024.0)) << "\n"
              << "Successful ops: " << m.successful_ops << "\n"
              << "Failed ops: " << m.failed_ops << "\n";
#if VERIFY_DUPLICATES
    if (m.duplicate_count == 0) {
        std::cout << "Duplicate check: PASS (" << m.duplicate_unique_keys
                  << " unique keys)\n";
    } else {
        std::cout << "Duplicate check: FAIL (" << m.duplicate_count
                  << " duplicates found)\n";
        std::cout << "First duplicate keys:";
        for (uint32_t key : m.duplicate_samples) {
            std::cout << ' ' << key;
        }
        std::cout << "\n";
    }
#endif
#if FILTER_STATS_ENABLED
    std::cout << "filter_checks: " << m.filter_stats.filter_checks << "\n"
              << "filter_passed: " << m.filter_stats.filter_passed << "\n"
              << "filter_rejected: " << m.filter_stats.filter_rejected << "\n"
              << "filter_true_pos: " << m.filter_stats.filter_true_pos << "\n"
              << "filter_false_pos: " << m.filter_stats.filter_false_pos << "\n";
#endif
#if INSERT_COUNTERS_ENABLED
    double avg_t2_probe_steps = 0.0;
    unsigned long long t2_insert_attempts =
        m.insert_counters.promoted_t2 + m.insert_counters.updated_t2 +
        m.insert_counters.stashed + m.insert_counters.failed;
    if (t2_insert_attempts != 0) {
        avg_t2_probe_steps =
            static_cast<double>(m.insert_counters.t2_linear_probe_steps) /
            static_cast<double>(t2_insert_attempts);
    }
    std::cout << "insert_replaced_t1: " << m.insert_counters.replaced_t1 << "\n"
              << "insert_claimed_t1: " << m.insert_counters.claimed_t1 << "\n"
              << "insert_promoted_t2: " << m.insert_counters.promoted_t2 << "\n"
              << "insert_updated_t2: " << m.insert_counters.updated_t2 << "\n"
              << "insert_stashed: " << m.insert_counters.stashed << "\n"
              << "insert_failed: " << m.insert_counters.failed << "\n"
              << "insert_t2_claim_direct: " << m.insert_counters.t2_claim_direct << "\n"
              << "insert_t2_linear_probe_steps: "
              << m.insert_counters.t2_linear_probe_steps << "\n"
              << "insert_avg_t2_probe_steps: " << avg_t2_probe_steps << "\n"
              << "bloom_insert_cas_retries: "
              << m.insert_counters.bloom_insert_cas_retries << "\n"
              << "bloom_delete_cas_retries: "
              << m.insert_counters.bloom_delete_cas_retries << "\n"
              << "t2_count_saturated_events: "
              << m.insert_counters.t2_count_saturated_events << "\n";
#endif
    return 0;
}
