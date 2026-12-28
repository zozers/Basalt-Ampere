// src/program/serve/request.cpp - ordered execution of one request.
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::execute() {
    if (basalt::core::diagnostics().decode_timing) first_token_timing.emplace(Clock::now());
    struct Scope {   // what tells the idle conversations' parking where this request works, until it ends
        Runtime& r;
        ~Scope() { r.solo_out = nullptr; r.solo_busy = false; r.park_keep = -1; }
    } scope{runtime_};
    auto finish_request = [&](Flow flow) -> Flow {
        if (flow == Flow::next) {
            runtime_.admit_slot = -1;
            if (!leave_in_slot()) {
                std::printf("ERR %s\n", runtime_.err.c_str());
                std::fflush(stdout);
                return Flow::error;
            }
            runtime_.release_unheld_slots();   // what the request's slot no longer keeps goes back to the KV pool
            std::fflush(stdout);
        } else if (flow == Flow::error) {
            std::fflush(stdout);
        }
        return flow;
    };
    if (const Flow flow = parse(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = admit_lora(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = prepare_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = restore(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = read_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = decode(); flow != Flow::proceed) return finish_request(flow);
    return finish_request(complete());
}

// The request's adapter state (lora=on|off) takes effect at a batch boundary: every in-flight slot's windows
// read the engine's active slot table at each step, so a request whose state differs from the active one waits
// for the running slots to drain (one active adapter state per engine batch), then the toggle flips for this
// request's decode windows and every window after - the MTP drafter reads no adapter-targeted tensor, and the
// verify windows read the flipped table like any other decode window. No adapter resident, or the table
// already holds this request's state: nothing to do (the common path).
Flow Request::admit_lora() {
    auto& session = runtime_.slot_session(runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0);
    const int state = session.runtime_lora_state();
    if (state < 0) {   // no runtime adapter: the field is inert
        basalt::log::info("basalt lora", "request lora=%s: no runtime adapter resident, field inert",
                          req_lora ? "on" : "off");
        return Flow::proceed;
    }
    if ((state != 0) == req_lora) {   // the active table already holds this state
        basalt::log::info("basalt lora", "request lora=%s: table already %s, no switch",
                          req_lora ? "on" : "off", (state != 0) ? "on" : "off");
        return Flow::proceed;
    }
    basalt::log::info("basalt lora", "request lora=%s: draining other slots, switching table %s -> %s",
                      req_lora ? "on" : "off", (state != 0) ? "on" : "off", req_lora ? "on" : "off");
    for (;;) {   // other slots decode: their windows would flip with the table - wait for them to drain
        bool company = false;
        for (const BSlot& sl : runtime_.bs) {
            if (sl.active) { company = true; break; }
        }
        if (!company) break;
        if (runtime_.stdin_lost.load()) return Flow::quit;   // the server is gone: end as the idle path does
        if (!runtime_.next_batch_window()) return Flow::error;
    }
    const auto r = session.set_runtime_lora_active(req_lora);
    if (!r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

}  // namespace basalt::program::serve
