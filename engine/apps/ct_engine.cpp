// ct_engine: command-line front end to the backtesting engine.
//
//   ct_engine backtest --bars bars.csv [--config cfg.txt] [--set key=value]...
//   ct_engine backtest --bars - < bars.csv          (read bars from stdin)
//   ct_engine version
//
// Results are a single JSON document on stdout; errors go to stderr with
// exit code 2. The Python backend drives the engine via this interface
// (see backend/central_trading/engine_client).
#include <fstream>
#include <iostream>
#include <string>

#include "ct/backtester.hpp"
#include "ct/io.hpp"
#include "ct/rules.hpp"

namespace {

constexpr const char* kVersion = "0.1.0";

int usage() {
    std::cerr << "usage: ct_engine backtest --bars <file|-> [--config <file>] [--set key=value]...\n"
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
    if (command != "backtest") return usage();

    try {
        ct::Config config;
        config.rules = ct::parse_rules("ewmac:16:64,ewmac:32:128,tsmom:252,sentiment");
        std::string bars_path;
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
        const auto result = ct::run_backtest(data.bars, data.symbols, config);
        std::cout << ct::to_json(result, config) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
