// tests/models/qwen4exp/lora_path_coverage_test.cpp - the runtime LoRA's PATH-COVERAGE gate, host only.
//
// WHY THIS TEST EXISTS.  The verify decode path (what the live server decodes through) carried zero LoRA
// hooks for its entire first life: the feature was built and unit-tested against the single-token session
// path, the parity test exercised the KERNEL and never the call sites, and nothing proved the epilogue
// fired on the path that actually generates tokens (worklog 5l/5m).  This gate is the process lesson:
// every decode path that computes a hooked matmul must either CALL the delta epilogue (WIRED) or be a
// documented, deliberate deferral (DEFERRED - wiring it later must update this gate on purpose).  A new
// or renamed path file that references a hooked weight name without a table entry FAILS - the drift check
// below - so a path can never be silently missed again.
//
// The gate is STRUCTURAL (reachability), not numerical: the epilogues' correctness against independent
// references is lora_activation_parity's job (GPU); this proves the call sites exist on every path.
// Checks, per entry: WIRED - the file contains the epilogue call (and, for the dense families, the rule
// name the site resolves under); DEFERRED - the file does NOT contain the epilogue call (if it does, the
// gate fails until the wiring is reviewed and the entry updated) and names its reason; REFERENCE - the
// file exists (it names the weight for a table, a prefetch list or a sizing check, and computes nothing).
// Drift: every source file under decode/ and prefill/ that references a hooked weight name must have an
// entry.  Rule literals: every resident_lora_dense_slot("X") in those trees must name a real kRules entry.
// Path completeness: the session and the verify path each wire all three dense families and the experts.
// The CPU expert pool lives OUTSIDE the scanned tree (src/kernels/cpu); two focused assertions guard it.
#include "models/qwen4exp/load/lora_internal.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace li = basalt::models::qwen4exp::lora_internal;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// ---- the families.  A dense family's weight name is what the drift scan looks for; its rule is the
// module suffix the call sites resolve the site under.  The experts family has no literal weight name
// (the routed experts run through the grouped kernels), so it is tabled explicitly, not drift-scanned.
enum Family { SsmOut, Attention, Shared, Experts, kFamilies };
struct FamilyInfo {
    const char* name;
    const char* weight;           // the literal the drift scan greps for (Experts: nullptr - no drift scan)
    const char* rule;             // the kRules module suffix (Experts: nullptr)
    const char* marker;           // the epilogue call the WIRED entries must contain
};
static const FamilyInfo kFam[kFamilies] = {
    {"ssm_out", "ssm_out.weight", "linear_attn.out_proj", "lora_delta_epilogue"},
    {"attn_output", "attn_output.weight", "self_attn.o_proj", "lora_delta_epilogue"},
    {"shared_expert_down", "ffn_down_shexp", "mlp.shared_expert.down_proj", "lora_delta_epilogue"},
    {"routed_experts", nullptr, nullptr, "lora_delta_experts_epilogue"},
};

enum Role { Wired, Deferred, Reference };
enum Path { Session, Verify, Prefill, Unknown };
struct Entry {
    const char* file;   // relative to src/models/qwen4exp/
    Family fam;
    Role role;
    Path path;
    const char* why;    // DEFERRED: the reason; others: may be null
};

// The coverage contract.  Every entry is a claim this gate holds the tree to.
static const Entry kTable[] = {
    // ---- WIRED: the session path (single-token decode)
    {"decode/layer_ops.cpp", SsmOut, Wired, Session, nullptr},
    {"decode/layer_ops.cpp", Shared, Wired, Session, nullptr},
    {"decode/layer_run.cpp", Attention, Wired, Session, nullptr},
    {"decode/expert_dispatch.cpp", Experts, Wired, Session, nullptr},
    {"decode/session_loop.cpp", Experts, Wired, Session, nullptr},
    // ---- WIRED: the verify path (the MTP/verify decode the live server runs)
    {"decode/verify/record_gdn.cpp", SsmOut, Wired, Verify, nullptr},
    {"decode/verify/record_layer.cpp", SsmOut, Wired, Verify, nullptr},   // the mid chain (and its A3B variant)
    {"decode/verify/record_qsa.cpp", Attention, Wired, Verify, nullptr},
    {"decode/verify/record_layer.cpp", Shared, Wired, Verify, nullptr},
    {"decode/verify/record_moe.cpp", Experts, Wired, Verify, nullptr},
    // ---- DEFERRED: compute the site, deliberately carry no delta (yet)
    {"decode/verify/gdn_split.cpp", SsmOut, Deferred, Verify,
     "dual-GPU head split: each card computes a partial ssm_out over packed heads; the full adapter's delta "
     "would need per-card column slices of A - deferred with the session path's peer/CPU tier gap"},
    {"prefill/gdn.cpp", SsmOut, Deferred, Prefill, "prefill deferred by decision (worklog 5m)"},
    {"prefill/qsa.cpp", Attention, Deferred, Prefill, "prefill deferred by decision (worklog 5m)"},
    {"prefill/shared_expert.cpp", Shared, Deferred, Prefill, "prefill deferred by decision (worklog 5m)"},
    {"prefill/routing.cpp", Shared, Deferred, Prefill, "prefill deferred by decision (worklog 5m)"},
    // ---- REFERENCE: name the weight for a table, a loader, a prefetch list or a sizing check
    {"decode/layout.cpp", SsmOut, Reference, Unknown, nullptr},
    {"decode/layout.cpp", Attention, Reference, Unknown, nullptr},
    {"decode/layout.cpp", Shared, Reference, Unknown, nullptr},
    {"decode/native_dense.cpp", SsmOut, Reference, Unknown, nullptr},
    {"decode/native_dense.cpp", Attention, Reference, Unknown, nullptr},
    {"decode/native_dense.cpp", Shared, Reference, Unknown, nullptr},
    {"decode/layer_internal.hpp", Shared, Reference, Unknown, nullptr},
    {"decode/dflash2_load.cpp", Attention, Reference, Unknown, nullptr},
    {"decode/verify/lifecycle.cpp", SsmOut, Reference, Unknown, nullptr},
    {"decode/verify/read_ahead.hpp", SsmOut, Reference, Unknown, nullptr},
    {"decode/verify/read_ahead.hpp", Attention, Reference, Unknown, nullptr},
    {"decode/verify/record_moe.cpp", SsmOut, Reference, Unknown, nullptr},    // the L2 prefetch name list
    {"decode/verify/record_moe.cpp", Attention, Reference, Unknown, nullptr},
};

static std::string read_file(const fs::path& p) {
    std::ifstream f(p);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main() {
    const fs::path root = fs::path(BASALT_SOURCE_DIR) / "src" / "models" / "qwen4exp";
    check(fs::is_directory(root), "the source tree is reachable (BASALT_SOURCE_DIR)");
    if (failures) {
        std::printf("%s\n", "FAILURES");
        return 1;
    }

    // ---- the table itself: every entry's file exists, and the roles are coherent
    for (const Entry& e : kTable) {
        const fs::path p = root / e.file;
        const bool exists = fs::is_regular_file(p);
        check(exists, std::string("table: ") + e.file + " exists");
        if (!exists) continue;
        const std::string src = read_file(p);
        const FamilyInfo& f = kFam[e.fam];
        if (e.role == Wired) {
            check(src.find(f.marker) != std::string::npos,
                  std::string("wired: ") + e.file + " calls " + f.marker);
            if (f.rule)
                check(src.find(f.rule) != std::string::npos,
                      std::string("wired: ") + e.file + " resolves the rule \"" + f.rule + "\"");
            if (f.weight)
                check(src.find(f.weight) != std::string::npos,
                      std::string("wired: ") + e.file + " references " + f.weight);
        } else if (e.role == Deferred) {
            check(e.why != nullptr && e.why[0] != '\0',
                  std::string("deferred: ") + e.file + " names its reason");
            // the gate fails if a deferred site gains the epilogue: wiring it must update this table
            // deliberately, with the placement reviewed
            check(src.find(f.marker) == std::string::npos,
                  std::string("deferred: ") + e.file + " still carries no " + f.marker +
                      " - if it now does, the wiring must be reviewed and this entry updated");
        }
    }

    // ---- the prefill tree defers the experts family as a whole (its expert compute lives in the
    // expert_*/moe_fused* files, which name no hooked weight - the tree-level assertion is the guard)
    {
        bool any = false;
        for (const auto& de : fs::recursive_directory_iterator(root / "prefill")) {
            if (de.is_regular_file() && read_file(de.path()).find("lora_delta_experts_epilogue") != std::string::npos)
                any = true;
        }
        check(!any, "deferred: no prefill file carries lora_delta_experts_epilogue - wiring prefill's experts "
                    "must update this gate");
    }

    // ---- the CPU expert path lives OUTSIDE the scanned tree (src/kernels/cpu), which is exactly how
    // the runtime LoRA's expert hole went unnoticed: the drift scan only walks decode/ and prefill/, and
    // the pool's CPU expert compute names no hooked weight.  These two focused assertions are the guard:
    // the pool must apply the delta (expert_lora_delta_apply, called from lora_delta_done), and the
    // engine side must supply it (resident_lora_expert_delta reads the resident adapter's host image).
    // Rewiring or renaming either must update this gate on purpose.
    {
        const fs::path pool_cpp = fs::path(BASALT_SOURCE_DIR) / "src" / "kernels" / "cpu" / "pool.cpp";
        const bool pool_ok = fs::is_regular_file(pool_cpp) &&
                             read_file(pool_cpp).find("expert_lora_delta_apply") != std::string::npos;
        check(pool_ok, "wired: the CPU expert pool (src/kernels/cpu/pool.cpp) applies the runtime LoRA delta "
                       "via expert_lora_delta_apply");
        const fs::path hooks_cpp = root / "load" / "lora_hooks.cpp";
        const bool hooks_ok = fs::is_regular_file(hooks_cpp) &&
                              read_file(hooks_cpp).find("resident_lora_expert_delta") != std::string::npos;
        check(hooks_ok, "wired: lora_hooks.cpp provides resident_lora_expert_delta (the host-image delta the "
                        "CPU pool consumes)");
    }

    // ---- drift: every source file under decode/ and prefill/ that references a hooked weight name must
    // have a table entry.  A new path (or a rename) that computes a hooked site without the epilogue and
    // without an entry fails HERE - the silent-miss guard.
    static const char* kExts[] = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".inc"};
    auto tabled = [&](const std::string& rel, Family fam) {
        for (const Entry& e : kTable)
            if (e.fam == fam && std::string(e.file) == rel) return true;
        return false;
    };
    for (const char* dir : {"decode", "prefill"}) {
        for (const auto& de : fs::recursive_directory_iterator(root / dir)) {
            if (!de.is_regular_file()) continue;
            const std::string ext = de.path().extension().string();
            bool known_ext = false;
            for (const char* x : kExts)
                if (ext == x) known_ext = true;
            if (!known_ext) continue;
            const std::string rel = fs::relative(de.path(), root).generic_string();
            const std::string src = read_file(de.path());
            for (int i = 0; i < 3; ++i) {   // the dense families only; the experts have no literal name
                if (src.find(kFam[i].weight) == std::string::npos) continue;
                check(tabled(rel, static_cast<Family>(i)),
                      "drift: " + rel + " references " + kFam[i].weight + " and is tabled");
            }
        }
    }

    // ---- rule literals: every resident_lora_dense_slot("X") in the trees names a real kRules entry
    {
        std::vector<std::string> rules;
        for (const li::ModuleRule& r : li::kRules) rules.emplace_back(r.suffix);
        bool checked_any = false;
        for (const char* dir : {"decode", "prefill"}) {
            for (const auto& de : fs::recursive_directory_iterator(root / dir)) {
                if (!de.is_regular_file()) continue;
                const std::string ext = de.path().extension().string();
                bool known_ext = false;
                for (const char* x : kExts)
                    if (ext == x) known_ext = true;
                if (!known_ext) continue;
                const std::string src = read_file(de.path());
                size_t at = 0;
                const std::string needle = "resident_lora_dense_slot(\"";
                while ((at = src.find(needle, at)) != std::string::npos) {
                    at += needle.size();
                    const size_t end = src.find('"', at);
                    if (end == std::string::npos) break;
                    const std::string lit = src.substr(at, end - at);
                    bool known = false;
                    for (const std::string& r : rules)
                        if (r == lit) known = true;
                    check(known, "rules: " + fs::relative(de.path(), root).generic_string() +
                                     " resolves \"" + lit + "\" to a kRules entry");
                    checked_any = true;
                    at = end;
                }
            }
        }
        check(checked_any, "rules: the scan found call sites to check");
    }

    // ---- path completeness: the session and the verify path each wire every family
    for (Path p : {Session, Verify}) {
        for (int i = 0; i < kFamilies; ++i) {
            bool wired = false;
            for (const Entry& e : kTable)
                if (e.role == Wired && e.path == p && e.fam == static_cast<Family>(i)) wired = true;
            check(wired, std::string("completeness: the ") + (p == Session ? "session" : "verify") +
                             " path wires " + kFam[i].name);
        }
    }

    std::printf("%s\n", failures ? "FAILURES" : "all ok");
    return failures ? 1 : 0;
}