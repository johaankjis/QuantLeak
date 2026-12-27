#ifndef QUANTLEAK_RELIABILITY_CLI_HPP
#define QUANTLEAK_RELIABILITY_CLI_HPP

// Frozen entry point of the Milestone 3 reliability command. Worker C owns the
// implementation and may add a services overload for tests, like
// benchmark_cli.hpp. See docs/milestones/m3-contract.md, section "Command".

#include <iosfwd>

namespace quantleak {

// argv is the full process argument vector, with "reliability" at index 1.
int run_reliability_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err);

} // namespace quantleak

#endif
