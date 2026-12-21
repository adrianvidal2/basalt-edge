// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/file_reads.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/peer_direct.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = false;
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    uint16_t* d_ff_tab = nullptr;          // [layer][n_expert] per-expert n_ff when v8 ragged is active (null when uniform)
    std::vector<cpu::NativeFmt> expert_fmt; // [layer * n_expert] per-expert CPU formats when v8 ragged is active
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by the layer's second card
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    bool tables = false;
    // the tier's own tables as the last rebuild read them. The places an expert has change in them, except the card slots'
    // addresses, which change only where slots are lent or taken back, and the code that does that rebuilds (prompt_begin)
    std::vector<int32_t> seen_res, seen_ram;
    std::vector<std::vector<int32_t>> seen_peer;
    bool seen_failed = false;
    std::unique_ptr<PeerDirect> pd;      // the second cards' pairs card to card (null: through the host)
    bool direct_on = false;              // the window being built runs card to card
    // the windows' choices: device [layer][pairs] and pinned host; the rows of the window whose log is pending
    cudaEvent_t log_done = nullptr;
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    // the MTP drafter's choices (layer learn_layers): up to kMaxDrafts steps of k experts
    bool mtp_adapt = false;
    cudaEvent_t draft_done = nullptr;
    int32_t* d_draft_log = nullptr;
    int32_t* h_draft_log = nullptr;
    int draft_log_rows = 0;
    core::FileReads mtp_direct_reads;
    std::vector<core::FileReads::Blob> mtp_blobs;
    std::vector<int> mtp_fetch_ids;
    std::vector<std::pair<int32_t, uint8_t*>> mtp_fetch_slots;
    uint64_t mtp_lookups = 0, mtp_vram_hits = 0, mtp_ssd_reads = 0, mtp_promoted = 0;
    std::vector<uint64_t> before;        // [pairs] the recency of a layer's distinct choices before their lookup
    std::vector<uint8_t> row_kept;       // [rows_cap] the pending window's rows its sessions kept (0 until they settle)
    int layers_per_event = 1;
    std::vector<cudaEvent_t> done_ev;    // after the last merge in each group
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [rows_cap][kNativeActBytes]
    std::vector<uint8_t> quant;          // [rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    bool use_direct = false;
    core::FileReads direct_reads;
    uint8_t* direct_arena = nullptr;
    uint64_t direct_stride = 0;
    int direct_slots = 0;
    struct ColdPair { int e, r, p; };
    std::vector<ColdPair> cold_pairs;
    std::vector<int> cold_ids;
    std::vector<int> cold_slot;
    std::vector<core::FileReads::Blob> cold_blobs;
    std::vector<int32_t> cold_ram_slot[2];
    std::vector<uint8_t*> cold_dst[2];
    std::vector<int> cold_ready;
    std::vector<uint8_t> cold_committed;
    std::vector<uint8_t> cold_in_batch;
    uint64_t cold_stream_layers = 0, cold_stream_waves = 0;
    kernels::NativeExpertLayout layout{};   // the card's experts' kernels, which a second card runs too (same bits)
    std::vector<int32_t> kind;              // [pairs] a visit's pairs the second card computes (2)
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_ff_tab) cudaFree(d_ff_tab);
        if (log_done) cudaEventDestroy(log_done);
        if (d_log) cudaFree(d_log);
        if (draft_done) cudaEventDestroy(draft_done);
        if (d_draft_log) cudaFree(d_draft_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log, (void*) h_draft_log})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
        if (direct_reads.is_open()) {
            std::string rerr;
            direct_reads.wait(rerr);
        }
        if (mtp_direct_reads.is_open()) {
            std::string rerr;
            mtp_direct_reads.wait(rerr);
        }
        if (direct_arena) platform::free_aligned(direct_arena);
        if (cold_stream_layers > 0) {
            basalt::log::info("basalt mistral5",
                              "O_DIRECT CQE streaming: %llu cold layers overlapped across %llu CPU waves (%.2f waves/layer)",
                              (unsigned long long) cold_stream_layers, (unsigned long long) cold_stream_waves,
                              (double) cold_stream_waves / (double) cold_stream_layers);
        }
        if (mtp_lookups > 0) {
            basalt::log::info("basalt mistral5",
                              "MTP layer %d adaptive cache: %llu lookups, %.1f%% VRAM hit (%llu hits), %llu SSD reads, %llu promoted",
                              learn_layers, (unsigned long long) mtp_lookups,
                              100.0 * (double) mtp_vram_hits / (double) mtp_lookups,
                              (unsigned long long) mtp_vram_hits, (unsigned long long) mtp_ssd_reads,
                              (unsigned long long) mtp_promoted);
        }
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows, bool peer_only) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
        core::PeerExperts* peer = tier->peer_for(layer);
        bool peer_on = false;
        if (peer) {
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                kind[p] = e >= 0 && e < n_expert && on_peer[base + e] ? 2 : 0;
                peer_on = peer_on || kind[p] == 2;
            }
            std::string err;
            if (peer_on && !peer->launch_layout(layer, layout, x_m, ids_m, rows, k, kind.data(), err, out_m)) {
                fail("the second card: " + err);
                return;
            }
        }
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        cold_pairs.clear();
        cold_ids.clear();
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (peer_only || e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e]) continue;
            quant[(size_t) r] = 1;
            const uint8_t* bptr = blob[base + e];
            if (!bptr) {
                if (use_direct) {
                    if (cold_slot[(size_t) e] < 0) {
                        cold_slot[(size_t) e] = (int) cold_ids.size();
                        cold_ids.push_back(e);
                    }
                    cold_pairs.push_back({e, r, p});
                }
                continue;
            }
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                if (j < 0 && tier->direct_ram_cache()) tier->note_direct_ram_hit(layer, e);
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = bptr;
                if (!expert_fmt.empty()) jobs[(size_t) j].fmt = &expert_fmt[base + e];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
        }
        const bool adapt_ram = tier->direct_ram_cache();
        auto start_cold_batch = [&](size_t b0, size_t b1, int buf) {
            uint8_t* dst_base = direct_arena + (size_t) buf * (size_t) direct_slots * (size_t) direct_stride;
            cold_blobs.clear();
            for (size_t i = b0; i < b1; ++i) {
                const int e = cold_ids[i];
                const size_t kslot = i - b0;
                int32_t rslot = -1, evicted = -1, evicted_layer = -1;
                uint8_t* dst = adapt_ram ? tier->direct_ram_reserve(layer, e, ids_m, n, rslot, evicted, evicted_layer) : nullptr;
                if (dst) {
                    if (evicted >= 0 && evicted_layer >= 0)
                        blob[(size_t) evicted_layer * (size_t) n_expert + (size_t) evicted] = nullptr;
                } else {
                    dst = dst_base + kslot * (size_t) direct_stride;
                }
                cold_ram_slot[buf][kslot] = rslot;
                cold_dst[buf][kslot] = dst;
                cold_blobs.push_back({tier->blob_file_offset(layer, e), tier->blob_bytes(layer, e), dst});
            }
            direct_reads.start(cold_blobs);
        };
        if (!cold_ids.empty()) start_cold_batch(0, std::min<size_t>(cold_ids.size(), (size_t) direct_slots), 0);
        const cpu::NativeFmt& f = tier->fmt(layer);
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        if (nj > 0) {
            tier->pool()->start_split_multi_native(f, jobs.data(), nj);
            tier->pool()->finish_split_multi_native();
        }
        if (!cold_ids.empty()) {
            if (cold_ids.size() <= (size_t) direct_slots) {
                // Single-batch decode fast path: stream per-blob completions from FileReads so CPU workers
                // immediately compute each landed expert while remaining cold experts continue reading from NVMe.
                const size_t n_cold = cold_ids.size();
                cold_committed.assign(n_cold, 0);
                cold_in_batch.assign(n_cold, 0);
                std::string rerr;
                uint64_t waves = 0;
                for (;;) {
                    const int nr = direct_reads.wait_ready(cold_ready, rerr);
                    if (nr < 0) {
                        for (size_t i = 0; i < n_cold; ++i) {
                            if (!cold_committed[i] && cold_ram_slot[0][i] >= 0)
                                tier->direct_ram_commit(layer, cold_ids[i], cold_ram_slot[0][i], false);
                        }
                        for (int e : cold_ids) cold_slot[(size_t) e] = -1;
                        fail(rerr);
                        return;
                    }
                    if (nr == 0) break;
                    for (int kslot : cold_ready) {
                        if (kslot < 0 || (size_t) kslot >= n_cold) continue;
                        cold_in_batch[(size_t) kslot] = 1;
                        const int32_t rs = cold_ram_slot[0][(size_t) kslot];
                        if (rs >= 0 && !cold_committed[(size_t) kslot]) {
                            tier->direct_ram_commit(layer, cold_ids[(size_t) kslot], rs, true);
                            blob[base + (size_t) cold_ids[(size_t) kslot]] = cold_dst[0][(size_t) kslot];
                            cold_committed[(size_t) kslot] = 1;
                        }
                    }
                    std::fill(job_of.begin(), job_of.end(), -1);
                    int cnj = 0;
                    for (const ColdPair& cp : cold_pairs) {
                        const int idx = cold_slot[(size_t) cp.e];
                        if (idx < 0 || (size_t) idx >= n_cold || !cold_in_batch[(size_t) idx]) continue;
                        int& j = job_of[(size_t) cp.e];
                        if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                            j = cnj++;
                            jobs[(size_t) j] = cpu::ExpertJobMulti{};
                            jobs[(size_t) j].blob = cold_dst[0][(size_t) idx];
                            if (!expert_fmt.empty()) jobs[(size_t) j].fmt = &expert_fmt[base + cp.e];
                        }
                        cpu::ExpertJobMulti& job = jobs[(size_t) j];
                        job.nact[job.nt] = acts + (size_t) cp.r * cpu::kNativeActBytes;
                        job.out[job.nt++] = out_m + (size_t) cp.p * width;
                    }
                    for (int kslot : cold_ready)
                        if (kslot >= 0 && (size_t) kslot < n_cold) cold_in_batch[(size_t) kslot] = 0;
                    if (cnj > 0) {
                        tier->pool()->start_split_multi_native(f, jobs.data(), cnj);
                        tier->pool()->finish_split_multi_native();
                        ++waves;
                    }
                }
                if (waves > 0) {
                    ++cold_stream_layers;
                    cold_stream_waves += waves;
                }
            } else {
                for (size_t b0 = 0, ci = 0; b0 < cold_ids.size(); b0 += (size_t) direct_slots, ++ci) {
                    const int buf = (int) (ci & 1);
                    const size_t b1 = std::min(cold_ids.size(), b0 + (size_t) direct_slots);
                    std::string rerr;
                    if (!direct_reads.wait(rerr)) {
                        for (size_t i = b0; i < b1; ++i) {
                            const int32_t rs = cold_ram_slot[buf][i - b0];
                            if (rs >= 0) tier->direct_ram_commit(layer, cold_ids[i], rs, false);
                        }
                        for (int e : cold_ids) cold_slot[(size_t) e] = -1;
                        fail(rerr);
                        return;
                    }
                    for (size_t i = b0; i < b1; ++i) {
                        const size_t kslot = i - b0;
                        const int32_t rs = cold_ram_slot[buf][kslot];
                        if (rs >= 0) {
                            tier->direct_ram_commit(layer, cold_ids[i], rs, true);
                            blob[base + (size_t) cold_ids[i]] = cold_dst[buf][kslot];
                        }
                    }
                    if (b1 < cold_ids.size()) {
                        const size_t nb1 = std::min(cold_ids.size(), b1 + (size_t) direct_slots);
                        start_cold_batch(b1, nb1, 1 - buf);
                    }
                    std::fill(job_of.begin(), job_of.end(), -1);
                    int cnj = 0;
                    for (const ColdPair& cp : cold_pairs) {
                        const int idx = cold_slot[(size_t) cp.e];
                        if (idx < (int) b0 || idx >= (int) b1) continue;
                        int& j = job_of[(size_t) cp.e];
                        if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                            j = cnj++;
                            jobs[(size_t) j] = cpu::ExpertJobMulti{};
                            jobs[(size_t) j].blob = cold_dst[buf][(size_t) (idx - (int) b0)];
                            if (!expert_fmt.empty()) jobs[(size_t) j].fmt = &expert_fmt[base + cp.e];
                        }
                        cpu::ExpertJobMulti& job = jobs[(size_t) j];
                        job.nact[job.nt] = acts + (size_t) cp.r * cpu::kNativeActBytes;
                        job.out[job.nt++] = out_m + (size_t) cp.p * width;
                    }
                    if (cnj > 0) {
                        tier->pool()->start_split_multi_native(f, jobs.data(), cnj);
                        tier->pool()->finish_split_multi_native();
                    }
                }
            }
            for (int e : cold_ids) cold_slot[(size_t) e] = -1;
        }
        std::string err;
        if (peer_on && !peer->finish(out_m, err)) fail("the second card: " + err);
    }

    void serve() {
        // Stay off the main device: switching away from it can block behind a launch waiting for our merge.
        if (auto* peer = tier->peer()) {
            if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
                fail(std::string("selecting the peer: ") + cudaGetErrorString(ce));
                return;
            }
        }
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0);
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    size_t tab_n() const { return (size_t) n_layers * n_expert; }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err, bool window = false) {
        const auto& res = tier->residency_table();
        const bool incremental = window && tables && same_backing();
        if (incremental && res == seen_res) return true;
        bool changed = !tables;
        tables = false;   // a failed rebuild or upload must force a full write on retry
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (incremental && res[base + e] == seen_res[base + e]) continue;
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (!s.peer) {
                    hb = tier->host_blob(l, e);
                    if (!hb && !use_direct) {
                        err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                        return false;
                    }
                }
                changed = changed || h_tab[base + e] != t;
                if (pd) pd->set(l, e, s.dev ? nullptr : s.peer);
                h_tab[base + e] = t;
                on_card[base + e] = t != 0;
                on_peer[base + e] = !s.dev && s.peer;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
                blob[base + e] = hb;
            }
        }
        if (pd && !pd->push(stream, stream == nullptr, err)) return false;
        if (changed) {
            // With no peers the ring table stays all ones after the full upload.
            const size_t words = (incremental && tier->peers().empty() ? 1 : 2) * tab_n();
            const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, words * sizeof(unsigned long long),
                                                    cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (incremental) seen_res = res;
        else remember();
        tables = true;
        return true;
    }

    // The copies the window before carried land and the tables take them.
    bool ready(cudaStream_t stream, std::string& err, bool window = false) {
        tier->settle();
        return place(stream, err, window);
    }

    void remember() {
        seen_res = tier->residency_table();
        seen_ram = tier->ram_table();
        seen_failed = tier->tier_failed();
        const auto& ps = tier->peers();
        seen_peer.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) seen_peer[i] = ps[i]->residency();
    }

    // Between windows, when RAM and the peer cards have stayed put, only a changed primary slot index
    // needs a new lookup. Lending, reclaiming or resizing slots can change their addresses at the same
    // index, so those paths call prompt_begin for a full rebuild.
    bool same_backing() const {
        if (tier->tier_failed() != seen_failed || tier->ram_table() != seen_ram) return false;
        const auto& ps = tier->peers();
        if (ps.size() != seen_peer.size()) return false;
        for (size_t i = 0; i < ps.size(); ++i)
            if (ps[i]->residency() != seen_peer[i]) return false;
        return true;
    }

    // The pending window's choices through the tier's lookups and promotions (layers 0..learn_layers-1).
    bool learn_main(std::string& err, bool& token_begun) {
        token_begun = false;
        if (log_rows <= 0) return true;
        // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
        if (const cudaError_t ce = core::window_sync::host_sync(log_done); ce != cudaSuccess) {
            err = std::string("choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        const int n = log_rows * k;
        tier->begin_token(log_rows);
        token_begun = true;
        for (int l = 0; l < learn_layers; ++l) {
            const int32_t* ids = h_log + (size_t) l * pairs;
            int nu = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0) continue;
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen) uniq[nu++] = e;
            }
            if (nu == 0) continue;
            tier->stamps_of(l, uniq.data(), nu, before.data());
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, uniq.data(), nu, lk, err)) return false;
            tier->promote(l, lk);
            tier->stamp_rows(l, ids, log_rows, k, row_kept.data(), uniq.data(), nu, before.data());
        }
        log_rows = 0;
        return true;
    }

    // The drafter's layer (learn_layers) adaptive VRAM promotion: runs AFTER main layers' issue_after()
    // so main-layer H2D promotions are never delayed by cold MTP O_DIRECT reads.
    bool learn_mtp(std::string& err, bool token_begun) {
        if (!mtp_adapt || draft_log_rows <= 0 || n_layers != learn_layers + 1) return true;
        if (const cudaError_t ce = core::window_sync::host_sync(draft_done); ce != cudaSuccess) {
            err = std::string("draft choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!token_begun) tier->begin_token(draft_log_rows);
        const int mtp = learn_layers;
        const int dn = draft_log_rows * k;
        const auto& res = tier->residency_table();
        const size_t base = (size_t) mtp * (size_t) n_expert;
        int nu = 0;
        for (int i = 0; i < dn; ++i) {
            const int32_t e = h_draft_log[i];
            if (e < 0 || e >= n_expert) continue;
            ++mtp_lookups;
            if (res[base + (size_t) e] >= 0) ++mtp_vram_hits;
            bool seen = false;
            for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
            if (!seen) uniq[nu++] = e;
        }
        draft_log_rows = 0;
        if (nu == 0) return true;
        core::ExpertTier::Lookup lk;
        if (!tier->lookup(mtp, uniq.data(), nu, lk, err)) return false;
        if (mtp_direct_reads.is_open() && tier->direct_ram_cache()) {
            mtp_blobs.clear();
            mtp_fetch_ids.clear();
            mtp_fetch_slots.clear();
            constexpr int kMaxMtpColdPerWin = 2;
            for (int i = 0; i < lk.k && (int) mtp_fetch_ids.size() < kMaxMtpColdPerWin; ++i) {
                if (lk.dev[i] || lk.host[i] || lk.dropped[i] || !lk.again[i]) continue;
                const int e = lk.experts[i];
                if (!tier->would_promote(mtp, e)) continue;
                int32_t rslot = -1, evicted = -1, evicted_layer = -1;
                uint8_t* dst = tier->direct_ram_reserve(mtp, e, uniq.data(), nu, rslot, evicted, evicted_layer);
                if (!dst) break;
                if (evicted >= 0 && evicted_layer >= 0)
                    blob[(size_t) evicted_layer * (size_t) n_expert + (size_t) evicted] = nullptr;
                mtp_fetch_ids.push_back(e);
                mtp_fetch_slots.push_back({rslot, dst});
                mtp_blobs.push_back({tier->blob_file_offset(mtp, e), tier->blob_bytes(mtp, e), dst});
            }
            if (!mtp_blobs.empty()) {
                mtp_direct_reads.start(mtp_blobs);
                std::string rerr;
                const bool rok = mtp_direct_reads.wait(rerr);
                for (size_t i = 0; i < mtp_fetch_ids.size(); ++i) {
                    const int e = mtp_fetch_ids[i];
                    tier->direct_ram_commit(mtp, e, mtp_fetch_slots[i].first, rok);
                    if (rok) {
                        blob[base + (size_t) e] = mtp_fetch_slots[i].second;
                        ++mtp_ssd_reads;
                    }
                }
                if (!rok) {
                    err = rerr;
                    return false;
                }
            }
        }
        const uint64_t p0 = tier->promoted_count();
        tier->promote(mtp, lk);
        mtp_promoted += tier->promoted_count() - p0;
        return true;
    }

    bool learn(std::string& err, bool with_mtp = true) {
        if (!with_mtp && draft_log_rows > 0) {
            (void) core::window_sync::host_sync(draft_done);
            draft_log_rows = 0;
        }
        bool begun = false;
        if (!learn_main(err, begun)) return false;
        if (with_mtp && !learn_mtp(err, begun)) return false;
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_used > 16 || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.rows_cap = rows_cap;
    p.pairs = rows_cap * g.n_used;
    p.quant.assign((size_t) rows_cap, 0);
    p.row_kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.on_peer.assign(tab_n, 0);
    p.layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(p.layout, g.clamp);
    p.blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) rows_cap * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.log_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) rows_cap * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) p.pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    // RAM promotions can wait for several merges, saving external event nodes in the graph.
    // Keep the peer refill and doorbell order unchanged, with a release at every layer.
    p.learn_layers = g.n_moe;
    p.mtp_adapt = (p.n_layers == p.learn_layers + 1) && !tier.frozen();
    if (p.mtp_adapt) {
        const size_t dbytes = (size_t) kMaxDrafts * (size_t) g.n_used * sizeof(int32_t);
        if (cudaEventCreateWithFlags(&p.draft_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaMalloc(&p.d_draft_log, dbytes) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_draft_log, dbytes, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            err = "mistral5: cannot set up the MTP drafter's choice log";
            return nullptr;
        }
    }
    p.layers_per_event = tier.peers().empty() ? 4 : 1;
    p.done_ev.assign((size_t) ((p.learn_layers + p.layers_per_event - 1) / p.layers_per_event), nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!tier.peers().empty()) {
        std::string why;
        p.pd = PeerDirect::make(tier, g, why);
        if (!p.pd) basalt::log::warn("basalt mistral5", "peer exchange through the host: %s", why.c_str());
    }
    if (m.ragged_experts()) {
        p.expert_fmt.resize(tab_n);
        std::vector<uint16_t> h_ff(tab_n, (uint16_t) g.n_ff_exp);
        for (int l = 0; l < p.n_layers; ++l) {
            const ExpertLayer& el = m.pack().experts[(size_t) l];
            for (int e = 0; e < p.n_expert; ++e) {
                const int ff = el.n_ff_at(e, g.n_ff_exp);
                h_ff[(size_t) l * p.n_expert + e] = (uint16_t) ff;
                cpu::NativeFmt nf;
                if (!cpu::native_fmt(39, 39, g.n_latent, ff, nf, err)) return nullptr;
                cpu::native_fmt_gateless(nf, g.clamp);
                p.expert_fmt[(size_t) l * p.n_expert + e] = nf;
            }
        }
        if (cudaMalloc(&p.d_ff_tab, tab_n * sizeof(uint16_t)) != cudaSuccess ||
            cudaMemcpy(p.d_ff_tab, h_ff.data(), tab_n * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "mistral5: cannot upload ragged expert width table";
            return nullptr;
        }
    }
    p.use_direct = tier.direct_file_io() && tier.spill().experts > 0;
    if (p.use_direct) {
        const uint64_t align = platform::DirectFile::alignment();
        p.direct_stride = (m.stage_slot() + align - 1) & ~(align - 1);
        p.direct_slots = std::min(p.pairs, 16);
        p.direct_arena = (uint8_t*) platform::alloc_aligned(2 * (size_t) p.direct_slots * (size_t) p.direct_stride, align);
        if (!p.direct_arena || !p.direct_reads.open(m.flags().paths.front(), m.fd(), err, /*mapped_elsewhere=*/false)) {
            if (err.empty()) err = "mistral5: cannot set up O_DIRECT expert scratch";
            return nullptr;
        }
        p.cold_slot.assign((size_t) g.n_expert, -1);
        p.cold_pairs.reserve((size_t) p.pairs);
        p.cold_ids.reserve((size_t) p.pairs);
        p.cold_blobs.reserve((size_t) p.direct_slots);
        p.cold_ram_slot[0].assign((size_t) p.direct_slots, -1);
        p.cold_ram_slot[1].assign((size_t) p.direct_slots, -1);
        p.cold_dst[0].assign((size_t) p.direct_slots, nullptr);
        p.cold_dst[1].assign((size_t) p.direct_slots, nullptr);
        p.cold_ready.reserve((size_t) p.direct_slots);
        p.cold_committed.reserve((size_t) p.direct_slots);
        p.cold_in_batch.reserve((size_t) p.direct_slots);
        if (p.mtp_adapt) {
            if (!p.mtp_direct_reads.open(m.flags().paths.front(), m.fd(), err, /*mapped_elsewhere=*/false)) {
                if (err.empty()) err = "mistral5: cannot set up O_DIRECT MTP expert reads";
                return nullptr;
            }
            p.mtp_blobs.reserve(4);
            p.mtp_fetch_ids.reserve(4);
            p.mtp_fetch_slots.reserve(4);
        }
    }
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.off = true;
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "",
                          p.use_direct ? (p.direct_reads.unbuffered()
                                              ? (tier.direct_ram_cache() ? ", O_DIRECT adaptive RAM cache" : ", O_DIRECT spill")
                                              : ", async file spill")
                                       : "");
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }
const uint16_t* TierExperts::ff_tab(int l) const {
    return impl_->d_ff_tab ? impl_->d_ff_tab + (size_t) l * impl_->n_expert : nullptr;
}

int32_t* TierExperts::choices(int l) const { return impl_->d_log + (size_t) l * impl_->pairs; }

int32_t* TierExperts::draft_choices(int step) const {
    const Impl& p = *impl_;
    if (!p.mtp_adapt || !p.d_draft_log || step < 0 || step >= kMaxDrafts) return nullptr;
    return p.d_draft_log + (size_t) step * (size_t) p.k;
}

void TierExperts::end_draft(int steps, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off || !p.mtp_adapt || !p.d_draft_log || steps <= 0) return;
    const int n = std::min(steps, kMaxDrafts);
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_draft_log, p.d_draft_log, (size_t) n * (size_t) p.k * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess) {
        p.fail(std::string("draft choice log read-back: ") + cudaGetErrorString(ce));
        return;
    }
    if (const cudaError_t ce = cudaEventRecord(p.draft_done, stream); ce != cudaSuccess) {
        p.fail(std::string("draft choice log event: ") + cudaGetErrorString(ce));
        return;
    }
    p.draft_log_rows = n;
}

bool TierExperts::begin_window(cudaStream_t stream, std::string& err, bool draft) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.wake();
    // The drafter uses the final layer. Land only its own promotions and upload its 4 KiB table slice if changed,
    // leaving earlier layers' copies in flight until the next main window.
    if (draft && p.tables && p.tier->peers().empty() && !p.tier->tier_failed() &&
        (p.same_backing() || p.tier->direct_ram_cache()) &&
        p.n_layers == p.learn_layers + 1) {
        const int mtp = p.learn_layers;
        if (p.mtp_adapt) p.tier->land_layer(mtp);
        const auto& res = p.tier->residency_table();
        const size_t base = (size_t) mtp * (size_t) p.n_expert;
        if (res.size() == p.seen_res.size() && res.size() == p.tab_n()) {
            bool changed = false;
            for (int e = 0; e < p.n_expert; ++e) {
                if (res[base + (size_t) e] == p.seen_res[base + (size_t) e]) continue;
                const core::ExpertTier::Source s = p.tier->locate(mtp, e);
                const unsigned long long t = s.dev ? (unsigned long long) s.dev : 0ull;
                p.h_tab[base + (size_t) e] = t;
                p.on_card[base + (size_t) e] = t != 0;
                p.blob[base + (size_t) e] = s.dev ? nullptr : p.tier->host_blob(mtp, e);
                p.seen_res[base + (size_t) e] = res[base + (size_t) e];
                changed = true;
            }
            if (changed) {
                const cudaError_t ce = cudaMemcpyAsync(p.d_tab + base, p.h_tab + base,
                                                       (size_t) p.n_expert * sizeof(unsigned long long),
                                                       cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) {
                    err = std::string("mistral5: mtp expert table: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            return true;
        }
    }
    return p.ready(stream, err, true);
}

bool TierExperts::launch_peers(int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.pd || rows > kPeerRows) return true;
    if (failed(err) || !p.pd->post(rows, err)) return false;   // queued by a thread of its own while this one launches the window
    p.direct_on = true;
    return true;
}

void TierExperts::peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.direct_on && l < p.pd->layers()) mistral5::peer_send(p.pd->link(l), ids, x, rows, p.k, p.width, stream);
}

void TierExperts::ring(int l, int rows, const float* x, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(choices(l), rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr);
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    moe_merge(choices(l), rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
              p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{});
    if ((l + 1) % p.layers_per_event && l + 1 < p.learn_layers) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    const cudaEvent_t done = p.done_ev[(size_t) (l / p.layers_per_event)];
    if (const cudaError_t ce = cudaEventRecordWithFlags(done, stream,
                                                       cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    // Queue main layers' promotions first so they are never delayed behind cold MTP SSD reads.
    bool begun = false;
    if (std::string err; !p.learn_main(err, begun)) p.fail(err);
    for (int l = 0; l < p.learn_layers; ++l)
        p.tier->issue_after(l, p.done_ev[(size_t) (l / p.layers_per_event)]);
    if (p.mtp_adapt) {
        if (std::string err; !p.learn_mtp(err, begun)) p.fail(err);
        p.tier->issue_layer(p.learn_layers);
    }
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    p.log_rows = rows;
    if (p.direct_on) {
        if (std::string e; !p.pd->settle(e)) p.fail(e);
        p.pd->end(stream);
        p.direct_on = false;
    }
    std::fill(p.row_kept.begin(), p.row_kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    if (const cudaError_t ce = cudaEventRecord(p.log_done, stream); ce != cudaSuccess)
        p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    if (!p.off || p.log_rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < p.log_rows; ++r) p.row_kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    return p.ready(stream, err) && p.learn(err, false);
}

bool TierExperts::failed(std::string& err) const {
    if (impl_->pd) {
        if (const int word = impl_->pd->lost(); word != 0) {
            const int layer = (word >> 8) - 1;   // the wait's number in the low byte, its layer plus one above it
            err = "mistral5: a wait for the second card gave up (wait " + std::to_string(word & 255) +
                  (layer >= 0 ? ", layer " + std::to_string(layer) : std::string()) + ")";
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::models::mistral5
