#include "tiered_hive_api.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

struct Args {
    size_t tier1_buckets = 1u << 20;
    double tier2_ratio = 0.05;
    double prefill_load_factor = 0.80;
    size_t batch_ops = 1u << 19;
    size_t num_batches = 4;
    uint64_t first_key = 1;
    size_t threads_per_block = 256;
    std::string metrics_csv;
    bool predictive_resize = false;
    bool load_factor_resize = false;
    bool adaptive_resize = false;
    double tier2_resize_threshold = 0.72;
    double tier2_predict_threshold = 0.82;
    double tier2_adaptive_target_load = 0.68;
    int predict_ahead_batches = 2;
};

void print_help()
{
    std::cout
        << "Usage: tiered_hive_growth [options]\n"
        << "  --tier1_buckets N        Tier 1 bucket count (default 2^20)\n"
        << "  --table_size P           Alias for tier1_buckets=2^P\n"
        << "  --tier2_ratio R          Initial T2 buckets = R*T1 buckets (default 0.05)\n"
        << "  --prefill_load_factor F  Untimed insert prefill fraction of T1 slots\n"
        << "  --batch_ops N            Fresh unique inserts per timed growth batch\n"
        << "  --num_batches N          Timed growth batches after prefill\n"
        << "  --first_key N            First sequential key to insert (default 1)\n"
        << "  --threads-per-block N    CUDA threads per block (default 256)\n"
        << "  --metrics_csv PATH       Append per-growth-batch metrics CSV\n"
        << "  --predictive_resize 0|1  Enable predictive Tier 2 growth\n"
        << "  --load_factor_resize 0|1 Enable reactive Tier 2 load-factor growth\n"
        << "  --adaptive_resize 0|1    Enable memory-aware adaptive Tier 2 growth\n"
        << "  --tier2_resize_threshold F       Reactive resize trigger (default 0.72)\n"
        << "  --tier2_predict_threshold F      Predictive danger threshold (default 0.82)\n"
        << "  --tier2_adaptive_target_load F   Adaptive post-grow target (default 0.68)\n"
        << "  --predict_ahead_batches N        Predictive lookahead horizon (default 2)\n";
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
        else if (a == "--prefill_load_factor") args.prefill_load_factor = std::stod(next());
        else if (a == "--batch_ops") args.batch_ops = std::stoull(next());
        else if (a == "--num_batches") args.num_batches = std::stoull(next());
        else if (a == "--first_key") args.first_key = std::stoull(next());
        else if (a == "--threads-per-block") args.threads_per_block = std::stoull(next());
        else if (a == "--metrics_csv") args.metrics_csv = next();
        else if (a == "--predictive_resize") args.predictive_resize = std::stoi(next()) != 0;
        else if (a == "--load_factor_resize") args.load_factor_resize = std::stoi(next()) != 0;
        else if (a == "--adaptive_resize") args.adaptive_resize = std::stoi(next()) != 0;
        else if (a == "--tier2_resize_threshold") args.tier2_resize_threshold = std::stod(next());
        else if (a == "--tier2_predict_threshold") args.tier2_predict_threshold = std::stod(next());
        else if (a == "--tier2_adaptive_target_load") {
            args.tier2_adaptive_target_load = std::stod(next());
        }
        else if (a == "--predict_ahead_batches") args.predict_ahead_batches = std::stoi(next());
        else if (a == "--help") {
            print_help();
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_help();
            std::exit(1);
        }
    }
    if (args.batch_ops == 0 || args.num_batches == 0) {
        std::cerr << "--batch_ops and --num_batches must be positive\n";
        std::exit(1);
    }
    return args;
}

}  // namespace

int main(int argc, char** argv)
{
    Args args = parse_args(argc, argv);
    size_t tier1_slots = args.tier1_buckets * TieredSingleTable::SLOTS;
    size_t prefill_records = static_cast<size_t>(tier1_slots * args.prefill_load_factor);

    TieredHiveRunConfig cfg;
    cfg.tier1_buckets = args.tier1_buckets;
    cfg.tier2_buckets = std::max<size_t>(1024, static_cast<size_t>(args.tier1_buckets *
                                                                   args.tier2_ratio));
    cfg.num_iterations = 1;
    cfg.threads_per_block = args.threads_per_block;
    cfg.metrics_csv = args.metrics_csv;
    cfg.predictive_resize = args.predictive_resize || (PREDICTIVE_RESIZE != 0);
    cfg.load_factor_resize = args.load_factor_resize || (DYNAMIC_RESIZE != 0);
    cfg.adaptive_resize = args.adaptive_resize || (ADAPTIVE_RESIZE != 0);
    cfg.tier2_resize_threshold = args.tier2_resize_threshold;
    cfg.tier2_predict_threshold = args.tier2_predict_threshold;
    cfg.tier2_adaptive_target_load = args.tier2_adaptive_target_load;
    cfg.predict_ahead_batches = args.predict_ahead_batches;

    std::cout << "TieredHive growth pressure benchmark\n"
              << "  T1 buckets: " << cfg.tier1_buckets << "\n"
              << "  T2 buckets: " << cfg.tier2_buckets << "\n"
              << "  prefill records: " << prefill_records << "\n"
              << "  growth batches: " << args.num_batches << "\n"
              << "  batch ops: " << args.batch_ops << "\n"
              << "  timed growth ops: " << (args.batch_ops * args.num_batches) << "\n"
              << "  predictive resize: " << cfg.predictive_resize << "\n"
              << "  load-factor resize: " << cfg.load_factor_resize << "\n"
              << "  adaptive resize: " << cfg.adaptive_resize << "\n"
              << "  resize threshold: " << cfg.tier2_resize_threshold << "\n"
              << "  predict threshold: " << cfg.tier2_predict_threshold << "\n"
              << "  adaptive target load: " << cfg.tier2_adaptive_target_load << "\n"
              << "  predict ahead batches: " << cfg.predict_ahead_batches << "\n"
              << "  vectorized scan: " << TIERED_USE_VECTORIZED_SCAN << "\n"
              << "  early update exit: " << TIERED_USE_EARLY_UPDATE_EXIT << "\n";

    TieredHiveMetrics m = tiered_hive_run_insert_growth(
        prefill_records, args.batch_ops, args.num_batches, args.first_key, cfg);

    std::cout << "Last growth batch time: " << m.elapsed_ms << " ms\n"
              << "Last growth batch throughput: " << m.throughput_mops << " Mops/s\n"
              << "T1 load factor: " << (m.tier1_load_factor * 100.0) << "%\n"
              << "T2 load factor: " << (m.tier2_load_factor * 100.0) << "%\n"
              << "T1 occupied slots: " << m.tier1_occupied << "\n"
              << "T2 occupied slots: " << m.tier2_occupied << "\n"
              << "Redirected T1 buckets: " << m.redirected_buckets << "\n"
              << "Stash used: " << m.stash_used << "\n"
              << "Estimated memory bytes: " << m.total_memory_bytes << "\n"
              << "Estimated memory MiB: "
              << (static_cast<double>(m.total_memory_bytes) / (1024.0 * 1024.0)) << "\n"
              << "Last batch successful ops: " << m.successful_ops << "\n"
              << "Last batch failed ops: " << m.failed_ops << "\n";
    return 0;
}
