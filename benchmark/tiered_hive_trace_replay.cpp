#include "tiered_hive_api.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kMagic[4] = {'T', 'H', 'A', 'T'};
constexpr uint32_t kVersion = 1;

struct Args {
    std::string trace_path;
    size_t tier1_buckets = 1u << 20;
    double tier2_ratio = 0.05;
    size_t iterations = 5;
    size_t threads_per_block = 256;
    size_t repeat_ops = 1;
    bool predictive_resize = false;
    std::string metrics_csv;
};

struct TraceData {
    std::vector<Operation> prefill_ops;
    std::vector<Operation> workload_ops;
    size_t original_workload_ops = 0;
};

void print_help()
{
    std::cout
        << "Usage: tiered_hive_trace_replay --trace PATH [options]\n"
        << "  --trace PATH              Binary trace from convert_trace_to_binary.py\n"
        << "  --tier1_buckets N         Tier 1 bucket count (default 2^20)\n"
        << "  --table_size P            Alias for tier1_buckets=2^P\n"
        << "  --tier2_ratio R           Initial T2 buckets = R*T1 buckets (default 0.05)\n"
        << "  --num_iterations N        Timed replay iterations (default 5)\n"
        << "  --threads-per-block N     CUDA threads per block (default 256)\n"
        << "  --repeat_ops N            Repeat timed trace N times for stable GPU timing\n"
        << "  --predictive_resize 0|1   Enable predictive Tier 2 growth\n"
        << "  --metrics_csv PATH        Append per-iteration metrics CSV\n";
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
        if (a == "--trace") args.trace_path = next();
        else if (a == "--tier1_buckets") args.tier1_buckets = std::stoull(next());
        else if (a == "--table_size") args.tier1_buckets = size_t{1} << std::stoull(next());
        else if (a == "--tier2_ratio") args.tier2_ratio = std::stod(next());
        else if (a == "--num_iterations") args.iterations = std::stoull(next());
        else if (a == "--threads-per-block") args.threads_per_block = std::stoull(next());
        else if (a == "--repeat_ops") args.repeat_ops = std::max<size_t>(1, std::stoull(next()));
        else if (a == "--predictive_resize") args.predictive_resize = std::stoi(next()) != 0;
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
    if (args.trace_path.empty()) {
        std::cerr << "--trace is required\n";
        print_help();
        std::exit(1);
    }
    return args;
}

template <typename T>
T read_pod(std::ifstream& in, const char* label)
{
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw std::runtime_error(std::string("Short trace while reading ") + label);
    }
    return value;
}

OperationType map_op(uint8_t code)
{
    switch (code) {
    case 0: return OperationType::LOOKUP;
    case 1: return OperationType::INSERT;
    case 2: return OperationType::INSERT;  // update is a blind insert/update in TieredHive.
    case 3: return OperationType::DELETE;
    default: return OperationType::LOOKUP;
    }
}

TraceData read_trace(const std::string& path, size_t repeat_ops)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Could not open trace: " + path);
    }

    char magic[4]{};
    in.read(magic, 4);
    if (!in || !std::equal(magic, magic + 4, kMagic)) {
        throw std::runtime_error("Bad trace magic; expected THAT");
    }
    uint32_t version = read_pod<uint32_t>(in, "version");
    if (version != kVersion) {
        throw std::runtime_error("Unsupported trace version: " + std::to_string(version));
    }
    uint32_t num_prefill = read_pod<uint32_t>(in, "num_prefill");
    uint32_t num_ops = read_pod<uint32_t>(in, "num_ops");

    TraceData trace;
    trace.prefill_ops.reserve(num_prefill);
    for (uint32_t i = 0; i < num_prefill; ++i) {
        uint32_t key = read_pod<uint32_t>(in, "prefill key");
        trace.prefill_ops.push_back(Operation{OperationType::INSERT, key});
    }

    std::vector<Operation> one_pass;
    one_pass.reserve(num_ops);
    for (uint32_t i = 0; i < num_ops; ++i) {
        uint32_t key = read_pod<uint32_t>(in, "op key");
        (void)read_pod<uint32_t>(in, "op value");
        uint8_t op = read_pod<uint8_t>(in, "op code");
        (void)read_pod<uint8_t>(in, "agent id");
        (void)read_pod<uint16_t>(in, "reserved");
        one_pass.push_back(Operation{map_op(op), key});
    }
    trace.original_workload_ops = one_pass.size();
    trace.workload_ops.reserve(one_pass.size() * repeat_ops);
    for (size_t r = 0; r < repeat_ops; ++r) {
        trace.workload_ops.insert(trace.workload_ops.end(), one_pass.begin(), one_pass.end());
    }
    return trace;
}

void print_metrics(const TieredHiveMetrics& m)
{
    std::cout << "Average/last replay time: " << m.elapsed_ms << " ms\n"
              << "Throughput: " << m.throughput_mops << " Mops/s\n"
              << "T1 load factor: " << (m.tier1_load_factor * 100.0) << "%\n"
              << "T2 load factor: " << (m.tier2_load_factor * 100.0) << "%\n"
              << "T1 occupied slots: " << m.tier1_occupied << "\n"
              << "T2 occupied slots: " << m.tier2_occupied << "\n"
              << "Redirected T1 buckets: " << m.redirected_buckets << "\n"
              << "Stash used: " << m.stash_used << "\n"
              << "Estimated memory bytes: " << m.total_memory_bytes << "\n"
              << "Estimated memory MiB: "
              << (static_cast<double>(m.total_memory_bytes) / (1024.0 * 1024.0)) << "\n"
              << "Successful ops: " << m.successful_ops << "\n"
              << "Failed ops: " << m.failed_ops << "\n";
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        Args args = parse_args(argc, argv);
        TraceData trace = read_trace(args.trace_path, args.repeat_ops);

        TieredHiveRunConfig cfg;
        cfg.tier1_buckets = args.tier1_buckets;
        cfg.tier2_buckets =
            std::max<size_t>(1024, static_cast<size_t>(args.tier1_buckets * args.tier2_ratio));
        cfg.num_iterations = args.iterations;
        cfg.threads_per_block = args.threads_per_block;
        cfg.metrics_csv = args.metrics_csv;
        cfg.predictive_resize = args.predictive_resize || (PREDICTIVE_RESIZE != 0);
        cfg.load_factor_resize = (DYNAMIC_RESIZE != 0);
        cfg.adaptive_resize = (ADAPTIVE_RESIZE != 0);

        std::cout << "TieredHive trace replay\n"
                  << "  trace: " << args.trace_path << "\n"
                  << "  T1 buckets: " << cfg.tier1_buckets << "\n"
                  << "  T2 buckets: " << cfg.tier2_buckets << "\n"
                  << "  prefill records: " << trace.prefill_ops.size() << "\n"
                  << "  timed trace ops: " << trace.original_workload_ops << "\n"
                  << "  repeat ops: " << args.repeat_ops << "\n"
                  << "  timed replay ops: " << trace.workload_ops.size() << "\n"
                  << "  predictive resize: " << cfg.predictive_resize << "\n";

        TieredHiveMetrics m = tiered_hive_run_after_prefill(trace.prefill_ops, trace.workload_ops, cfg);
        print_metrics(m);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "trace replay error: " << ex.what() << "\n";
        return 1;
    }
}
