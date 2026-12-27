// Lets the generate command tests link without the benchmark implementation.
#include "benchmark_cli.hpp"

namespace quantleak {
int run_benchmark_cli(int, const char* const[], std::ostream&, std::ostream&) { return 99; }
} // namespace quantleak
