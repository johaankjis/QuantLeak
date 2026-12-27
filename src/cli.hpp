#ifndef QUANTLEAK_CLI_HPP
#define QUANTLEAK_CLI_HPP

#include <iosfwd>

namespace quantleak {
int run_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err);
}

#endif
