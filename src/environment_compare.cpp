#include "quantleak/environment.hpp"
#include <algorithm>
#include <span>
#include <string_view>

namespace quantleak {
namespace {
using Json = nlohmann::json;
struct Section {
    const char* name;
    std::vector<const char*> strict;
    std::vector<const char*> recorded_change;
};
const std::vector<Section>& environment_sections() {
    static const std::vector<Section> sections{
        {"executable", {"status","sha256"}, {}},
        {"build", {"source_revision","source_dirty","llama_cpp_revision","build_type","compiler","cuda_compiled","cuda_toolkit_version","cuda_architectures_requested","ggml_system_info"}, {}},
        {"gpu", {"status","cuda_device","name","memory_total_bytes","compute_capability","driver_version","cuda_driver_version","cuda_runtime_version"}, {"uuid","pci_bus_id","nvml_index"}},
        {"host", {"architecture","cpu_model","logical_cpus","usable_cpus"}, {"total_memory_bytes","os_name","os_distribution","kernel_release"}},
    };
    return sections;
}
const Json& member(const Json& j, const char* key) {
    static const Json null;
    if (!j.is_object()) return null;
    auto it = j.find(key);
    return it == j.end() ? null : *it;
}
// JSON equality per Amendment A2: numbers compare by value; a boolean never equals a number.
bool json_equal(const Json& a, const Json& b) {
    if (a.is_boolean() || b.is_boolean()) return a.is_boolean() && b.is_boolean() && a == b;
    if (a.is_number() && b.is_number()) return a == b;
    if (a.type() != b.type()) return false;
    if (a.is_object()) {
        if (a.size() != b.size()) return false;
        for (auto it = a.begin(); it != a.end(); ++it) {
            auto other = b.find(it.key());
            if (other == b.end() || !json_equal(it.value(), *other)) return false;
        }
        return true;
    }
    if (a.is_array()) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (!json_equal(a[i], b[i])) return false;
        return true;
    }
    return a == b;
}
// gpu.status rule (A1/A2): a side whose resolved backend is cuda requires "available".
bool gpu_status_ok(const Json& status, const Json& document) {
    const auto& execution = member(document, "resolved_execution");
    if (member(execution, "backend") == "cuda") return status == "available";
    return status == "available" || status == "not_applicable";
}
struct Comparator {
    const Json& recorded_doc;
    const Json& current_doc;
    EnvironmentComparison result;
    void field(const Json& a, const Json& b, const std::string& path, bool change = false) {
        if (change) {
            if (!json_equal(a, b)) result.recorded_changes.push_back({path, "different", a, b});
            return;
        }
        std::string kind;
        if (a.is_null() || b.is_null()) kind = "missing";
        else if (path == "environment.executable.status" &&
                 (a != "available" || b != "available")) kind = "unavailable";
        else if (path == "environment.gpu.status" &&
                 (!gpu_status_ok(a, recorded_doc) || !gpu_status_ok(b, current_doc))) kind = "unavailable";
        else if (!json_equal(a, b)) kind = "different";
        if (!kind.empty()) result.incompatible.push_back({path, kind, a, b});
    }
    bool section(const Json& a, const Json& b, const std::string& path) {
        if (!a.is_object() || !b.is_object()) {
            result.incompatible.push_back({path, "missing", a, b}); return false;
        }
        return true;
    }
    void fields(const Json& a, const Json& b, const std::string& path,
                std::span<const char* const> strict, std::span<const char* const> changes = {}) {
        if (!section(a, b, path)) return;
        for (auto key : strict) field(member(a,key),member(b,key),path+"."+key);
        for (auto key : changes) field(member(a,key),member(b,key),path+"."+key,true);
    }
};
}
EnvironmentComparison compare_environment(const Json& recorded, const Json& current) {
    Comparator c{recorded, current, {}};
    const auto& a = member(recorded,"environment"); const auto& b = member(current,"environment");
    if (c.section(a,b,"environment")) {
        c.field(member(a,"fingerprint_version"),member(b,"fingerprint_version"),"environment.fingerprint_version");
        for (const auto& section : environment_sections())
            c.fields(member(a,section.name),member(b,section.name),std::string("environment.")+section.name,section.strict,section.recorded_change);
    }
    c.fields(member(recorded,"resolved_execution"),member(current,"resolved_execution"),"resolved_execution",resolved_execution_fields);
    auto sort = [](auto& v) { std::sort(v.begin(),v.end(),[](const auto& x,const auto& y){return x.field < y.field;}); };
    sort(c.result.incompatible); sort(c.result.recorded_changes);
    return c.result;
}
std::string format_difference(const EnvironmentDifference& d) {
    return d.field + ": recorded " + d.recorded.dump() + ", current " + d.current.dump() + " (" + d.kind + ")";
}
Json strict_environment(const Json& environment) {
    Json out = Json::object();
    if (!environment.is_object()) return out;
    const auto copy = [](const Json& from, Json& to, const char* key) {
        if (auto it = from.find(key); it != from.end()) to[key] = *it;
    };
    copy(environment, out, "fingerprint_version");
    for (const auto& section : environment_sections()) {
        const auto& from = member(environment, section.name);
        if (!from.is_object()) continue;
        out[section.name] = Json::object();
        for (auto key : section.strict) copy(from, out[section.name], key);
    }
    return out;
}
}
