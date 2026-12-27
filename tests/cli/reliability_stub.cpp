// Lets the generate command tests link without the reliability implementation.
#include "reliability_cli.hpp"

namespace quantleak {
int run_reliability_cli(int, const char* const[], std::ostream&, std::ostream&) { return 98; }
} // namespace quantleak
