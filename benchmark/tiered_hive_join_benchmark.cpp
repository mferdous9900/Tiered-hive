#include "HashPolicies.cuh"
#include "cuda_helper.cuh"
#include "tiered_hive_api.h"
#include "tiered_hive_kernels.cuh"
#include "zipf_distribution.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Args {
    size_t tier1_buckets = 1u << 20;
    double tier2_ratio = 0.05;
    size_t build_size = 0;
    size_t probe_size = 1u << 20;
    double build_load_factor = 0.80;
    double overlap_ratio = 0.50;
    double zipf_theta = 0.0;
    size_t iterations = 1;
    size_t threads_per_block = 256;
    std::string metrics_csv;
};

void print_help()
{
    std::cout
        << "Usage: tiered_hive_join [options]\n"
        << "  --tier1_buckets N       Tier 1 bucket count (default 2^20)\n"
        << "  --table_size P          Alias for tier1_buckets=2^P\n"
        << "  --tier2_ratio R         T2 buckets = R*T1 buckets (default 0.05)\n"
        << "  --build_size N          Inner relation rows (default load_factor*T1 slots)\n"
        << "  --probe_size N          Outer relation rows (default 2^20)\n"
        << "  --build_load_factor F   Used when build_size is omitted (default 0.80)\n"
        << "  --overlap_ratio R       Fraction of probe keys present in build (default 0.50)\n"
        << "  --zipf THETA            Use Zipf-skewed probe keys when THETA > 0\n"
        << "  --num_iterations N      Probe iterations after one build (default 1)\n"
        << "  --threads-per-block N   CUDA threads per block (default 256)\n"
        << "  --metrics_csv PATH      Append result row to CSV\n";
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
        else if (a == "--build_size") args.build_size = std::stoull(next());
        else if (a == "--probe_size") args.probe_size = std::stoull(next());
        else if (a == "--build_load_factor") args.build_load_factor = std::stod(next());
        else if (a == "--overlap_ratio") args.overlap_ratio = std::stod(next());
        else if (a == "--zipf") args.zipf_theta = std::stod(next());
        else if (a == "--num_iterations") args.iterations = std::stoull(next());
        else if (a == "--threads-per-block") args.threads_per_block = std::stoull(next());
        else if (a == "--metrics_csv") args.metrics_csv = next();
        else if (a == "--help") {
            print_help();
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_help();
            std::exit(1);
        }
    }
    args.overlap_ratio = std::clamp(args.overlap_ratio, 0.0, 1.0);
    return args;
}

std::vector<Operation> make_build_ops(size_t count)
{
    std::vector<Operation> ops;
    ops.reserve(count);
    for (size_t i = 1; i <= count; ++i) {
        ops.push_back(Operation{OperationType::INSERT, static_cast<uint64_t>(i)});
    }
    return ops;
}

uint64_t sample_key(size_t domain, TieredZipfAlias* zipf, size_t offset, size_t fallback_idx)
{
    if (domain == 0) return static_cast<uint64_t>(offset + 1);
    if (zipf != nullptr && domain > 1) {
        return static_cast<uint64_t>(offset + zipf->sample());
    }
    return static_cast<uint64_t>(offset + (fallback_idx % domain) + 1);
}

std::vector<Operation> make_probe_ops(size_t build_size,
                                      size_t probe_size,
                                      double overlap_ratio,
                                      double zipf_theta)
{
    size_t matches = std::min(build_size, static_cast<size_t>(probe_size * overlap_ratio));
    size_t misses = probe_size - matches;
    std::vector<Operation> ops;
    ops.reserve(probe_size);
    std::unique_ptr<TieredZipfAlias> hit_zipf;
    std::unique_ptr<TieredZipfAlias> miss_zipf;
    if (zipf_theta > 0.0) {
        if (build_size > 1) hit_zipf.reset(new TieredZipfAlias(build_size, zipf_theta, 12345));
        if (misses > 1) miss_zipf.reset(new TieredZipfAlias(misses, zipf_theta, 67890));
    }
    for (size_t i = 0; i < matches; ++i) {
        uint64_t key = sample_key(build_size, hit_zipf.get(), 0, i);
        ops.push_back(Operation{OperationType::LOOKUP, key});
    }
    for (size_t i = matches; i < probe_size; ++i) {
        uint64_t key = sample_key(misses, miss_zipf.get(), build_size, i - matches);
        ops.push_back(Operation{OperationType::LOOKUP, key});
    }
    std::mt19937 rng(123);
    std::shuffle(ops.begin(), ops.end(), rng);
    return ops;
}

double run_kernel(TieredHiveTable* device_table,
                  Operation* d_ops,
                  uint64_t* d_results,
                  const std::vector<Operation>& ops,
                  size_t threads_per_block)
{
    CUDA_CHECK(cudaMemcpy(d_ops, ops.data(), sizeof(Operation) * ops.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_results, 0, sizeof(uint64_t) * ops.size()));
    CoarseGrainedGPUTimer timer;
    const size_t tiles_per_block = threads_per_block / TILE_SIZE;
    const int blocks = static_cast<int>((ops.size() + tiles_per_block - 1) / tiles_per_block);
    timer.start();
#if BATCH_PROMOTION_ENABLED
    tiered_hive_mixed_kernel_batched<Default2HashPolicy, Tier2HashPolicy>
        <<<blocks, static_cast<int>(threads_per_block)>>>(device_table,
                                                          d_ops,
                                                          ops.size(),
                                                          d_results);
#else
    tiered_hive_mixed_kernel<Default2HashPolicy, Tier2HashPolicy>
        <<<blocks, static_cast<int>(threads_per_block)>>>(device_table,
                                                          d_ops,
                                                          ops.size(),
                                                          d_results);
#endif
    timer.stop();
    CUDA_CHECK(cudaGetLastError());
    return timer.getElapsedTime();
}

uint64_t count_matches(uint64_t* d_results, size_t count)
{
    std::vector<uint64_t> results(count);
    CUDA_CHECK(cudaMemcpy(results.data(), d_results, sizeof(uint64_t) * count,
                          cudaMemcpyDeviceToHost));
    return static_cast<uint64_t>(std::count_if(results.begin(), results.end(),
                                               [](uint64_t v) { return v != 0; }));
}

void reset_join_counters(TieredHiveTable& host_table)
{
#if FILTER_STATS_ENABLED
    if (host_table.filter_stats) CUDA_CHECK(cudaMemset(host_table.filter_stats, 0, sizeof(FilterStats)));
#endif
#if INSERT_COUNTERS_ENABLED
    if (host_table.insert_counters) {
        CUDA_CHECK(cudaMemset(host_table.insert_counters, 0, sizeof(InsertPathCounters)));
    }
#endif
}

FilterStats read_filter_stats(TieredHiveTable& host_table)
{
    FilterStats fs{};
#if FILTER_STATS_ENABLED
    if (host_table.filter_stats) fs = *host_table.filter_stats;
#else
    (void)host_table;
#endif
    return fs;
}

void print_filter_stats(const FilterStats& fs)
{
#if FILTER_STATS_ENABLED
    std::cout << "Filter checks: " << fs.filter_checks << "\n"
              << "Filter passed: " << fs.filter_passed << "\n"
              << "Filter rejected: " << fs.filter_rejected << "\n"
              << "Filter true positives: " << fs.filter_true_pos << "\n"
              << "Filter false positives: " << fs.filter_false_pos << "\n";
    if (fs.filter_passed > 0) {
        double fp_rate = static_cast<double>(fs.filter_false_pos) /
                         static_cast<double>(fs.filter_passed);
        std::cout << "Filter false positive rate: " << (fp_rate * 100.0) << "%\n";
    }
#else
    (void)fs;
#endif
}

void append_csv(const Args& args,
                size_t tier2_buckets,
                size_t build_size,
                size_t probe_size,
                double build_ms,
                double build_mops,
                uint64_t build_successes,
                double probe_ms,
                double probe_mops,
                uint64_t matches,
                double end_to_end_ms,
                double end_to_end_mops,
                const FilterStats& fs)
{
    if (args.metrics_csv.empty()) return;
    std::ifstream check(args.metrics_csv);
    bool needs_header =
        !check.good() || check.peek() == std::ifstream::traits_type::eof();
    check.close();

    std::ofstream out(args.metrics_csv, std::ios::app);
    if (needs_header) {
        out << "tier1_buckets,tier2_buckets,build_size,probe_size,"
               "overlap_ratio,zipf_theta,build_ms,build_mops,build_successes,"
               "probe_ms,probe_mops,probe_matches,end_to_end_ms,end_to_end_mops,"
               "filter_checks,filter_passed,filter_rejected,filter_true_pos,"
               "filter_false_pos\n";
    }
    out << args.tier1_buckets << ',' << tier2_buckets << ','
        << build_size << ',' << probe_size << ','
        << args.overlap_ratio << ',' << args.zipf_theta << ','
        << build_ms << ',' << build_mops << ',' << build_successes << ','
        << probe_ms << ',' << probe_mops << ',' << matches << ','
        << end_to_end_ms << ',' << end_to_end_mops << ','
        << fs.filter_checks << ',' << fs.filter_passed << ','
        << fs.filter_rejected << ',' << fs.filter_true_pos << ','
        << fs.filter_false_pos << '\n';
}

}  // namespace

int main(int argc, char** argv)
{
    Args args = parse_args(argc, argv);
    if (args.build_size == 0) {
        args.build_size = static_cast<size_t>(args.tier1_buckets * TieredSingleTable::SLOTS *
                                              args.build_load_factor);
    }

    std::vector<Operation> build_ops = make_build_ops(args.build_size);
    std::vector<Operation> probe_ops =
        make_probe_ops(args.build_size, args.probe_size, args.overlap_ratio, args.zipf_theta);

    TieredHiveTable host_table{};
    TieredHiveTable* device_table = nullptr;
    size_t tier2_buckets = std::max<size_t>(1024, static_cast<size_t>(args.tier1_buckets *
                                                                      args.tier2_ratio));
    tiered_hive_create(host_table, &device_table, args.tier1_buckets, tier2_buckets);

    size_t max_ops = std::max(build_ops.size(), probe_ops.size());
    Operation* d_ops = nullptr;
    uint64_t* d_results = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ops, sizeof(Operation) * max_ops));
    CUDA_CHECK(cudaMalloc(&d_results, sizeof(uint64_t) * max_ops));

    std::cout << "TieredHive hash join benchmark\n"
              << "  T1 buckets: " << args.tier1_buckets << "\n"
              << "  T2 buckets: " << tier2_buckets << "\n"
              << "  build rows: " << build_ops.size() << "\n"
              << "  probe rows: " << probe_ops.size() << "\n"
              << "  overlap ratio: " << args.overlap_ratio << "\n"
              << "  zipf theta: " << args.zipf_theta << "\n"
              << "  probe timing: CUDA events around mixed-kernel execution only; "
              << "5 warmups excluded\n";

    double build_ms = run_kernel(device_table, d_ops, d_results, build_ops,
                                 args.threads_per_block);
    uint64_t build_successes = count_matches(d_results, build_ops.size());
    reset_join_counters(host_table);

    constexpr size_t num_warmup = 5;
    for (size_t warmup = 0; warmup < num_warmup; ++warmup) {
        (void)run_kernel(device_table, d_ops, d_results, probe_ops,
                         args.threads_per_block);
    }
    reset_join_counters(host_table);

    double total_probe_ms = 0.0;
    uint64_t matches = 0;
    size_t timed_iterations = std::max<size_t>(1, args.iterations);
    for (size_t iter = 0; iter < timed_iterations; ++iter) {
        double iter_probe_ms = run_kernel(device_table, d_ops, d_results, probe_ops,
                                          args.threads_per_block);
        total_probe_ms += iter_probe_ms;
        matches = count_matches(d_results, probe_ops.size());
    }
    FilterStats filter_stats = read_filter_stats(host_table);
    double avg_probe_ms = total_probe_ms / static_cast<double>(timed_iterations);

    double build_mops =
        (static_cast<double>(build_ops.size()) / (build_ms / 1000.0)) / 1e6;
    double probe_mops =
        (static_cast<double>(probe_ops.size()) / (avg_probe_ms / 1000.0)) / 1e6;
    double end_to_end_ms = build_ms + avg_probe_ms;
    double end_to_end_mops =
        (static_cast<double>(build_ops.size() + probe_ops.size()) /
         (end_to_end_ms / 1000.0)) /
        1e6;

    std::cout << "Build time: " << build_ms << " ms\n"
              << "Build throughput: " << build_mops << " Mops/s\n"
              << "Build successful inserts: " << build_successes << "\n"
              << "Probe time: " << avg_probe_ms << " ms\n"
              << "Probe throughput: " << probe_mops << " Mops/s\n"
              << "Join matches: " << matches << "\n"
              << "End-to-end time: " << end_to_end_ms << " ms\n"
              << "End-to-end throughput: " << end_to_end_mops << " Mops/s\n";
    print_filter_stats(filter_stats);
    append_csv(args, tier2_buckets, build_ops.size(), probe_ops.size(),
               build_ms, build_mops, build_successes, avg_probe_ms, probe_mops,
               matches, end_to_end_ms, end_to_end_mops, filter_stats);

    CUDA_CHECK(cudaFree(d_ops));
    CUDA_CHECK(cudaFree(d_results));
    tiered_hive_destroy(host_table, device_table);
    CUDA_CHECK(cudaDeviceReset());
    return 0;
}
