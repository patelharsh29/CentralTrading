// ct_engine: command-line front end to the backtesting engine.
//
//   ct_engine backtest --bars bars.csv [--config cfg.txt] [--set key=value]...
//   ct_engine backtest --bars - < bars.csv          (read bars from stdin)
//   ct_engine sweep --bars bars.csv --grid vol_target=0.1,0.15,0.2 --grid rules=ewmac:8:32,ewmac:16:64
//                   [--threads N] [--config cfg.txt] [--set key=value]...
//   ct_engine version
//
// Results are a single JSON document on stdout; errors go to stderr with
// exit code 2. The Python backend drives the engine via this interface
// (see backend/central_trading/engine_client).
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#include "ct/backtester.hpp"
#include "ct/io.hpp"
#include "ct/rules.hpp"
#include "ct/sweep.hpp"

namespace {

constexpr const char* kVersion = "0.1.0";

int usage() {
    std::cerr << "usage: ct_engine backtest --bars <file|-> [--config <file>] [--set key=value]...\n"
                 "       ct_engine sweep --bars <file|-> --grid key=v1,v2[,..]... [--threads N] [--set key=value]...\n"
                 "       ct_engine version\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string command = argv[1];
    if (command == "version") {
        std::cout << kVersion << "\n";
        return 0;
    }
    if (command != "backtest" && command != "sweep") return usage();

    try {
        ct::Config config;
        config.rules = ct::parse_rules("ewmac:16:64,ewmac:32:128,tsmom:252,sentiment");
        std::string bars_path;
        ct::Grid grid;
        unsigned threads = 0;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (i + 1 >= argc) return usage();
            const std::string value = argv[++i];
            if (arg == "--bars") {
                bars_path = value;
            } else if (arg == "--config") {
                std::ifstream f(value);
                if (!f) throw std::runtime_error("cannot open config " + value);
                ct::apply_config_file(config, f);
            } else if (arg == "--grid" && command == "sweep") {
                // key=v1,v2,...  (rules values use ';' between rules, since ',' splits values)
                const auto eq = value.find('=');
                if (eq == std::string::npos) throw std::invalid_argument("--grid expects key=v1,v2");
                std::vector<std::string> values;
                std::string cur;
                for (char c : value.substr(eq + 1)) {
                    if (c == ',') { values.push_back(cur); cur.clear(); } else { cur += (c == ';' ? ',' : c); }
                }
                values.push_back(cur);
                grid.emplace_back(value.substr(0, eq), values);
            } else if (arg == "--threads" && command == "sweep") {
                threads = static_cast<unsigned>(std::stoul(value));
            } else if (arg == "--set") {
                const auto eq = value.find('=');
                if (eq == std::string::npos) throw std::invalid_argument("--set expects key=value");
                ct::apply_setting(config, value.substr(0, eq), value.substr(eq + 1));
            } else {
                return usage();
            }
        }
        if (bars_path.empty()) return usage();

        ct::BarSet data;
        if (bars_path == "-") {
            data = ct::read_bars_csv(std::cin);
        } else {
            std::ifstream f(bars_path);
            if (!f) throw std::runtime_error("cannot open bars " + bars_path);
            data = ct::read_bars_csv(f);
        }
        if (data.bars.empty()) throw std::runtime_error("no bars supplied");
        if (command == "sweep") {
            if (grid.empty()) throw std::invalid_argument("sweep needs at least one --grid");
            const unsigned used = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
            const auto t0 = std::chrono::steady_clock::now();
            const auto points = ct::run_sweep(data.bars, data.symbols, config, grid, threads);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::cout << ct::sweep_to_json(points, used, ms) << "\n";
            return 0;
        }
        const auto result = ct::run_backtest(data.bars, data.symbols, config);
        std::cout << ct::to_json(result, config) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
