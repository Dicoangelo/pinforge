// PinForge v1.1.0 native C++17 quantum decoder kernel.
// Zero external dependencies: standard C++17 + <thread>/<atomic>.
// Exposes C ABI functions callable from Python via ctypes:
//   - pinforge_abi_version
//   - relay_bp_batch        (exact Numba-parity mode=0 & turbo fast-path mode=1)
//   - hybrid_corr_fastpath  (fast Leg-0 exit + multi-leg relay + OSD/fallback)
//   - osd0_batch            (native bitpacked uint64_t GF(2) OSD-0 / OSD-CS)
//   - naive_bp_batch              (undamped flooding min-sum BP baseline)
//   - relay_bp_ensemble_osd_batch (v1.2: per-iter disordered memory Relay-BP +
//                                  ensemble-averaged cavity marginal ranking +
//                                  bitpacked uint64_t GF(2) OSD-CS order 1..4)
//   - relay_bp_ensemble_osd_v13_batch (v1.3: exact sparse memory queue,
//                                      branchless min-sum, adaptive low-weight
//                                      fast-exit, configurable conv0_extra_legs,
//                                      and widened uint64_t OSD-CS sweep)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

namespace {

inline int32_t ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int32_t n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

[[maybe_unused]] inline int32_t popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int32_t c = 0;
    while (x) {
        x &= (x - 1ULL);
        ++c;
    }
    return c;
#endif
}

inline float hash_rand_f32(uint64_t seed) {
    uint64_t x = seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x *= 2685821657736338717ULL;
    return static_cast<float>((x >> 40) & 0xFFFFFFULL) / 16777216.0f;
}

inline bool is_trivial_syndrome(const uint8_t* syn, int32_t n_det) {
    int32_t d = 0;
    while (d + 8 <= n_det) {
        uint64_t w;
        std::memcpy(&w, syn + d, 8);
        if (w != 0ULL) return false;
        d += 8;
    }
    for (; d < n_det; ++d) {
        if (syn[d] != 0) return false;
    }
    return true;
}

inline int32_t count_syndrome_weight(const uint8_t* syn, int32_t n_det) {
    int32_t w = 0;
    for (int32_t d = 0; d < n_det; ++d) {
        w += (syn[d] != 0) ? 1 : 0;
    }
    return w;
}

template <typename Fn>
inline void parallel_for_dynamic(int32_t n_shots, int32_t n_threads, Fn&& fn) {
    if (n_shots <= 0) return;
    int32_t nt = n_threads;
    if (nt < 1) nt = 1;
    if (nt > n_shots) nt = n_shots;
    if (nt > 64) nt = 64;

    if (nt == 1 || n_shots < 64) {
        fn(0, n_shots);
        return;
    }

    int32_t chunk = n_shots / (nt * 8);
    if (chunk < 1) chunk = 1;
    if (chunk > 64) chunk = 64;

    std::atomic<int32_t> next_idx{0};
    auto worker = [&]() {
        while (true) {
            int32_t start = next_idx.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= n_shots) break;
            int32_t end = start + chunk;
            if (end > n_shots) end = n_shots;
            fn(start, end);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt - 1));
    for (int32_t t = 1; t < nt; ++t) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto& th : threads) {
        th.join();
    }
}

struct ReorderedGraph {
    int32_t n_det;
    int32_t n_err;
    int32_t K;
    const int32_t* c_ptr;
    const int32_t* v_cptr;
    const int32_t* v_checks;
    const float* prior_llr;
    const uint64_t* obs_mask;
    std::vector<int32_t> ce_v;  // edge_v reordered contiguously in check CSR order
    std::vector<int32_t> base_order;
    std::vector<float> base_c2v0;  // noiseless iter-0 check-to-var messages (for turbo mode)
    std::vector<float> base_tot0;  // noiseless iter-0 posterior LLRs
    std::vector<int32_t> sorted_prior_order;
};

ReorderedGraph build_reordered_graph(
    int32_t n_det,
    int32_t n_err,
    const int32_t* c_ptr,
    const int32_t* c_idx,
    const int32_t* edge_v,
    const int32_t* v_cptr,
    const int32_t* v_checks,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const int32_t* base_order_in,
    float scale,
    float llr_clip,
    bool need_base_cavity
) {
    ReorderedGraph g;
    g.n_det = n_det;
    g.n_err = n_err;
    g.K = (n_det > 0) ? c_ptr[n_det] : 0;
    g.c_ptr = c_ptr;
    g.v_cptr = v_cptr;
    g.v_checks = v_checks;
    g.prior_llr = prior_llr;
    g.obs_mask = obs_mask;

    g.ce_v.resize(static_cast<size_t>(g.K));
    for (int32_t p = 0; p < g.K; ++p) {
        g.ce_v[static_cast<size_t>(p)] = edge_v[c_idx[p]];
    }

    g.base_order.resize(static_cast<size_t>(n_det));
    if (base_order_in != nullptr) {
        std::memcpy(g.base_order.data(), base_order_in, static_cast<size_t>(n_det) * sizeof(int32_t));
    } else {
        std::iota(g.base_order.begin(), g.base_order.end(), 0);
    }

    if (need_base_cavity) {
        // Compute one-shot noiseless (syn=0) serial iter-0 cavity background.
        // Because all prior_llr > 0 in QEC, this shifts innocent qubits cleanly
        // without running per-shot checks over satisfied regions.
        g.base_c2v0.assign(static_cast<size_t>(g.K), 0.0f);
        g.base_tot0.assign(prior_llr, prior_llr + n_err);
        for (int32_t oi = 0; oi < n_det; ++oi) {
            int32_t c = g.base_order[static_cast<size_t>(oi)];
            int32_t s = c_ptr[c];
            int32_t e = c_ptr[c + 1];
            if (e == s) continue;
            float sgn = 1.0f;
            float min1 = 1e30f;
            float min2 = 1e30f;
            int32_t idx1 = -1;
            for (int32_t p = s; p < e; ++p) {
                float val = g.base_tot0[static_cast<size_t>(g.ce_v[static_cast<size_t>(p)])];
                float av;
                if (val < 0.0f) {
                    sgn = -sgn;
                    av = -val;
                } else {
                    av = val;
                }
                if (av < min1) {
                    min2 = min1;
                    min1 = av;
                    idx1 = p;
                } else if (av < min2) {
                    min2 = av;
                }
            }
            for (int32_t p = s; p < e; ++p) {
                int32_t v = g.ce_v[static_cast<size_t>(p)];
                float val = g.base_tot0[static_cast<size_t>(v)];
                float msgn = (val < 0.0f) ? -sgn : sgn;
                float mag = (p == idx1) ? min2 : min1;
                float nm = msgn * scale * mag;
                if (nm > llr_clip) nm = llr_clip;
                else if (nm < -llr_clip) nm = -llr_clip;
                g.base_c2v0[static_cast<size_t>(p)] = nm;
                g.base_tot0[static_cast<size_t>(v)] += nm;
            }
        }
    }

    return g;
}

struct OsdScratch {
    std::vector<int32_t> order;
    std::vector<int32_t> piv_idx;   // [n_det] -> rank index k or -1
    std::vector<int32_t> piv_col;   // [max_rank] -> error column index
    std::vector<uint64_t> e_vec;    // [max_rank * n_words]
    std::vector<uint64_t> u_vec;    // [max_rank * u_words]
    std::vector<uint64_t> h;        // [n_words]
    std::vector<uint64_t> u;        // [u_words]
    std::vector<uint64_t> s_bp;     // [n_words]
    std::vector<int32_t> free_cols;
    std::vector<uint64_t> free_u;
    std::vector<float> free_e;
    std::vector<uint64_t> free_o;
    std::vector<int32_t> active_k;  // sparse list of set bits in u
};

void ensure_osd_scratch(OsdScratch& sc, int32_t n_det, int32_t n_err, int32_t n_words, int32_t max_rank, int32_t cs_order) {
    int32_t u_words = std::max(1, (max_rank + 63) / 64);
    int32_t free_cap = std::max(1, cs_order);
    if (static_cast<int32_t>(sc.order.size()) < n_err) sc.order.resize(static_cast<size_t>(n_err));
    if (static_cast<int32_t>(sc.piv_idx.size()) < n_det) sc.piv_idx.resize(static_cast<size_t>(n_det));
    if (static_cast<int32_t>(sc.piv_col.size()) < max_rank) sc.piv_col.resize(static_cast<size_t>(max_rank));
    if (static_cast<int32_t>(sc.e_vec.size()) < max_rank * n_words) {
        sc.e_vec.resize(static_cast<size_t>(max_rank) * static_cast<size_t>(n_words));
    }
    if (static_cast<int32_t>(sc.u_vec.size()) < max_rank * u_words) {
        sc.u_vec.resize(static_cast<size_t>(max_rank) * static_cast<size_t>(u_words));
    }
    if (static_cast<int32_t>(sc.h.size()) < n_words) sc.h.resize(static_cast<size_t>(n_words));
    if (static_cast<int32_t>(sc.u.size()) < u_words) sc.u.resize(static_cast<size_t>(u_words));
    if (static_cast<int32_t>(sc.s_bp.size()) < n_words) sc.s_bp.resize(static_cast<size_t>(n_words));
    if (static_cast<int32_t>(sc.free_cols.size()) < free_cap) sc.free_cols.resize(static_cast<size_t>(free_cap));
    if (static_cast<int32_t>(sc.free_u.size()) < free_cap * u_words) {
        sc.free_u.resize(static_cast<size_t>(free_cap) * static_cast<size_t>(u_words));
    }
    if (static_cast<int32_t>(sc.free_e.size()) < free_cap) sc.free_e.resize(static_cast<size_t>(free_cap));
    if (static_cast<int32_t>(sc.free_o.size()) < free_cap) sc.free_o.resize(static_cast<size_t>(free_cap));
}

// Bitpacked uint64_t GF(2) OSD-0 / OSD-CS using lowest-set-bit ctz64 pivot lookup.
// Returns true iff syndrome lies in the column space of H and was solved exactly.
bool solve_osd_cs_bitpacked(
    const uint8_t* syn,
    int32_t n_det,
    int32_t n_err,
    int32_t n_words,
    int32_t max_rank,
    const float* soft_llr,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const uint64_t* H_cols_bp,
    int32_t cs_order,
    OsdScratch& sc,
    uint64_t& out_obs,
    float& out_energy
) {
    const int32_t rank_cap = std::max(1, std::min(max_rank, n_det));
    const int32_t u_words = std::max(1, (rank_cap + 63) / 64);
    ensure_osd_scratch(sc, n_det, n_err, n_words, rank_cap, cs_order);

    std::fill_n(sc.s_bp.data(), n_words, 0ULL);
    for (int32_t d = 0; d < n_det; ++d) {
        if (syn[d]) {
            sc.s_bp[static_cast<size_t>(d >> 6)] |= (1ULL << (d & 63));
        }
    }

    std::iota(sc.order.begin(), sc.order.begin() + n_err, 0);
    if (soft_llr != nullptr) {
        std::sort(sc.order.begin(), sc.order.begin() + n_err, [soft_llr](int32_t a, int32_t b) {
            float va = soft_llr[a];
            float vb = soft_llr[b];
            return (va < vb) || (va == vb && a < b);
        });
    } else {
        std::sort(sc.order.begin(), sc.order.begin() + n_err, [prior_llr](int32_t a, int32_t b) {
            float va = prior_llr[a];
            float vb = prior_llr[b];
            return (va < vb) || (va == vb && a < b);
        });
    }

    std::fill_n(sc.piv_idx.data(), n_det, -1);
    int32_t rank = 0;
    int32_t n_free = 0;

    uint64_t* h = sc.h.data();
    uint64_t* u = sc.u.data();

    for (int32_t idx = 0; idx < n_err; ++idx) {
        int32_t ei = sc.order[static_cast<size_t>(idx)];
        const uint64_t* col = H_cols_bp + static_cast<size_t>(ei) * static_cast<size_t>(n_words);
        std::memcpy(h, col, static_cast<size_t>(n_words) * sizeof(uint64_t));
        std::fill_n(u, u_words, 0ULL);

        int32_t found = -1;
        for (int32_t w = 0; w < n_words; ++w) {
            uint64_t val = h[w];
            while (val != 0ULL) {
                int32_t b = ctz64(val);
                int32_t r = (w << 6) + b;
                int32_t pk = sc.piv_idx[static_cast<size_t>(r)];
                if (pk >= 0) {
                    const uint64_t* ep = sc.e_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(n_words);
                    const uint64_t* up = sc.u_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(u_words);
                    for (int32_t ww = w; ww < n_words; ++ww) h[ww] ^= ep[ww];
                    for (int32_t ww = 0; ww < u_words; ++ww) u[ww] ^= up[ww];
                    val = h[w];
                } else {
                    found = r;
                    break;
                }
            }
            if (found >= 0) break;
        }

        if (found >= 0 && rank < rank_cap) {
            u[rank >> 6] |= (1ULL << (rank & 63));
            uint64_t* ep = sc.e_vec.data() + static_cast<size_t>(rank) * static_cast<size_t>(n_words);
            uint64_t* up = sc.u_vec.data() + static_cast<size_t>(rank) * static_cast<size_t>(u_words);
            std::memcpy(ep, h, static_cast<size_t>(n_words) * sizeof(uint64_t));
            std::memcpy(up, u, static_cast<size_t>(u_words) * sizeof(uint64_t));
            sc.piv_idx[static_cast<size_t>(found)] = rank;
            sc.piv_col[static_cast<size_t>(rank)] = ei;
            ++rank;
            if (rank == rank_cap && n_free >= cs_order) {
                break;
            }
        } else if (n_free < cs_order) {
            sc.free_cols[static_cast<size_t>(n_free)] = ei;
            ++n_free;
        }
    }

    // Back-substitute syndrome s_bp
    std::memcpy(h, sc.s_bp.data(), static_cast<size_t>(n_words) * sizeof(uint64_t));
    std::fill_n(u, u_words, 0ULL);
    for (int32_t w = 0; w < n_words; ++w) {
        uint64_t val = h[w];
        while (val != 0ULL) {
            int32_t b = ctz64(val);
            int32_t r = (w << 6) + b;
            int32_t pk = sc.piv_idx[static_cast<size_t>(r)];
            if (pk < 0) {
                out_obs = 0ULL;
                out_energy = 1e30f;
                return false;
            }
            const uint64_t* ep = sc.e_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(n_words);
            const uint64_t* up = sc.u_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(u_words);
            for (int32_t ww = w; ww < n_words; ++ww) h[ww] ^= ep[ww];
            for (int32_t ww = 0; ww < u_words; ++ww) u[ww] ^= up[ww];
            val = h[w];
        }
    }
    for (int32_t w = 0; w < n_words; ++w) {
        if (h[w] != 0ULL) {
            out_obs = 0ULL;
            out_energy = 1e30f;
            return false;
        }
    }

    // Evaluate OSD-0 base solution using ctz64 over set bits of u
    float best_e = 0.0f;
    uint64_t best_o = 0ULL;
    for (int32_t w = 0; w < u_words; ++w) {
        uint64_t bits = u[w];
        while (bits != 0ULL) {
            int32_t b = ctz64(bits);
            int32_t k = (w << 6) + b;
            if (k < rank) {
                int32_t ei = sc.piv_col[static_cast<size_t>(k)];
                best_e += prior_llr[ei];
                best_o ^= obs_mask[ei];
            }
            bits &= (bits - 1ULL);
        }
    }

    // Optional OSD-CS order-1 and top-20 order-2 combination sweep
    if (cs_order > 0 && n_free > 0) {
        for (int32_t fi = 0; fi < n_free; ++fi) {
            int32_t ei = sc.free_cols[static_cast<size_t>(fi)];
            sc.free_e[static_cast<size_t>(fi)] = prior_llr[ei];
            sc.free_o[static_cast<size_t>(fi)] = obs_mask[ei];
            const uint64_t* col = H_cols_bp + static_cast<size_t>(ei) * static_cast<size_t>(n_words);
            std::memcpy(h, col, static_cast<size_t>(n_words) * sizeof(uint64_t));
            uint64_t* fu = sc.free_u.data() + static_cast<size_t>(fi) * static_cast<size_t>(u_words);
            std::fill_n(fu, u_words, 0ULL);

            bool span_ok = true;
            for (int32_t w = 0; w < n_words; ++w) {
                uint64_t val = h[w];
                while (val != 0ULL) {
                    int32_t b = ctz64(val);
                    int32_t r = (w << 6) + b;
                    int32_t pk = sc.piv_idx[static_cast<size_t>(r)];
                    if (pk < 0) {
                        span_ok = false;
                        break;
                    }
                    const uint64_t* ep = sc.e_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(n_words);
                    const uint64_t* up = sc.u_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(u_words);
                    for (int32_t ww = w; ww < n_words; ++ww) h[ww] ^= ep[ww];
                    for (int32_t ww = 0; ww < u_words; ++ww) fu[ww] ^= up[ww];
                    val = h[w];
                }
                if (!span_ok) break;
            }
            if (!span_ok) {
                sc.free_e[static_cast<size_t>(fi)] = 1e30f;
                continue;
            }

            float en = sc.free_e[static_cast<size_t>(fi)];
            uint64_t ob = sc.free_o[static_cast<size_t>(fi)];
            for (int32_t w = 0; w < u_words; ++w) {
                uint64_t bits = u[w] ^ fu[w];
                while (bits != 0ULL) {
                    int32_t b = ctz64(bits);
                    int32_t k = (w << 6) + b;
                    if (k < rank) {
                        int32_t ei_b = sc.piv_col[static_cast<size_t>(k)];
                        en += prior_llr[ei_b];
                        ob ^= obs_mask[ei_b];
                    }
                    bits &= (bits - 1ULL);
                }
            }
            if (en < best_e) {
                best_e = en;
                best_o = ob;
            }
        }

        int32_t n_pair = std::min(n_free, 20);
        for (int32_t f1 = 0; f1 < n_pair; ++f1) {
            if (sc.free_e[static_cast<size_t>(f1)] > 1e20f) continue;
            const uint64_t* fu1 = sc.free_u.data() + static_cast<size_t>(f1) * static_cast<size_t>(u_words);
            for (int32_t f2 = f1 + 1; f2 < n_pair; ++f2) {
                if (sc.free_e[static_cast<size_t>(f2)] > 1e20f) continue;
                const uint64_t* fu2 = sc.free_u.data() + static_cast<size_t>(f2) * static_cast<size_t>(u_words);
                float en = sc.free_e[static_cast<size_t>(f1)] + sc.free_e[static_cast<size_t>(f2)];
                uint64_t ob = sc.free_o[static_cast<size_t>(f1)] ^ sc.free_o[static_cast<size_t>(f2)];
                for (int32_t w = 0; w < u_words; ++w) {
                    uint64_t bits = u[w] ^ fu1[w] ^ fu2[w];
                    while (bits != 0ULL) {
                        int32_t b = ctz64(bits);
                        int32_t k = (w << 6) + b;
                        if (k < rank) {
                            int32_t ei_b = sc.piv_col[static_cast<size_t>(k)];
                            en += prior_llr[ei_b];
                            ob ^= obs_mask[ei_b];
                        }
                        bits &= (bits - 1ULL);
                    }
                }
                if (en < best_e) {
                    best_e = en;
                    best_o = ob;
                }
            }
        }
    }

    out_obs = best_o;
    out_energy = best_e;
    return true;
}

struct RelayScratch {
    std::vector<float> c2v;
    std::vector<float> tot_llr;
    std::vector<float> leg0_llr;
    std::vector<float> eff_prior;
    std::vector<float> prev_margin;
    std::vector<float> v2c_heap;
    std::vector<uint8_t> hard;
    std::vector<uint8_t> syn_res;
    std::vector<uint8_t> dirty;
    std::vector<uint8_t> next_dirty;
    std::vector<int32_t> order;
    // Sparse lazy-epoch active-cone structures for turbo mode
    std::vector<int32_t> dirty_q;
    std::vector<int32_t> next_dirty_q;
    std::vector<int32_t> touched_v;
    std::vector<uint32_t> dirty_epoch;
    std::vector<uint32_t> c_touch_epoch;
    std::vector<uint32_t> v_touch_epoch;
    uint32_t epoch = 1;
    uint32_t touch_epoch = 1;
    OsdScratch osd;
};

void init_relay_scratch(RelayScratch& sc, int32_t n_det, int32_t n_err, int32_t K) {
    sc.c2v.resize(static_cast<size_t>(K));
    sc.tot_llr.resize(static_cast<size_t>(n_err));
    sc.leg0_llr.resize(static_cast<size_t>(n_err));
    sc.eff_prior.resize(static_cast<size_t>(n_err));
    sc.prev_margin.resize(static_cast<size_t>(n_err));
    sc.v2c_heap.resize(128);
    sc.hard.resize(static_cast<size_t>(n_err));
    sc.syn_res.resize(static_cast<size_t>(n_det));
    sc.dirty.resize(static_cast<size_t>(n_det));
    sc.next_dirty.resize(static_cast<size_t>(n_det));
    sc.order.resize(static_cast<size_t>(n_det));
    sc.dirty_q.reserve(static_cast<size_t>(n_det));
    sc.next_dirty_q.reserve(static_cast<size_t>(n_det));
    sc.touched_v.reserve(static_cast<size_t>(std::min(n_err, 4096)));
    sc.dirty_epoch.assign(static_cast<size_t>(n_det), 0U);
    sc.c_touch_epoch.assign(static_cast<size_t>(n_det), 0U);
    sc.v_touch_epoch.assign(static_cast<size_t>(n_err), 0U);
    sc.epoch = 1U;
    sc.touch_epoch = 1U;
}

// Exact dirty-bit serial damped normalized min-sum Relay-BP leg (parity with Numba).
inline bool dirty_relay_leg_exact(
    const uint8_t* syn,
    const ReorderedGraph& g,
    const float* eff_prior,
    int32_t max_iters,
    float scale,
    float damping,
    float llr_clip,
    float dirty_eps,
    const int32_t* check_order,
    RelayScratch& sc,
    uint64_t& out_ob,
    float& out_en
) {
    const int32_t n_det = g.n_det;
    const int32_t n_err = g.n_err;
    const int32_t K = g.K;
    const int32_t* c_ptr = g.c_ptr;
    const int32_t* ce_v = g.ce_v.data();
    const int32_t* v_cptr = g.v_cptr;
    const int32_t* v_checks = g.v_checks;
    const float* prior_llr = g.prior_llr;
    const uint64_t* obs_mask = g.obs_mask;

    float* c2v = sc.c2v.data();
    float* tot_llr = sc.tot_llr.data();
    uint8_t* hard = sc.hard.data();
    uint8_t* syn_res = sc.syn_res.data();
    uint8_t* dirty = sc.dirty.data();
    uint8_t* next_dirty = sc.next_dirty.data();

    std::memset(c2v, 0, static_cast<size_t>(K) * sizeof(float));

    int32_t n_unsat = 0;
    for (int32_t c = 0; c < n_det; ++c) {
        uint8_t sv = syn[c];
        syn_res[c] = sv;
        n_unsat += sv;
        dirty[c] = 1;
        next_dirty[c] = 0;
    }

    for (int32_t v = 0; v < n_err; ++v) {
        float ep = eff_prior[v];
        tot_llr[v] = ep;
        if (ep < 0.0f) {
            hard[v] = 1;
            int32_t vs = v_cptr[v];
            int32_t ve = v_cptr[v + 1];
            for (int32_t q = vs; q < ve; ++q) {
                int32_t cc = v_checks[q];
                if (syn_res[cc]) {
                    syn_res[cc] = 0;
                    --n_unsat;
                } else {
                    syn_res[cc] = 1;
                    ++n_unsat;
                }
            }
        } else {
            hard[v] = 0;
        }
    }

    if (n_unsat == 0) {
        float en = 0.0f;
        uint64_t ob = 0ULL;
        for (int32_t v = 0; v < n_err; ++v) {
            if (hard[v]) {
                en += prior_llr[v];
                ob ^= obs_mask[v];
            }
        }
        out_ob = ob;
        out_en = en;
        return true;
    }

    const float od_f = 1.0f - damping;
    const bool use_damp = (damping > 0.0f);
    float v2c_stack[128];

    for (int32_t it = 0; it < max_iters; ++it) {
        bool any_dirty = false;
        const bool damp_now = use_damp && (it > 0);
        for (int32_t oi = 0; oi < n_det; ++oi) {
            int32_t c = check_order[oi];
            if (!dirty[c]) continue;
            int32_t s = c_ptr[c];
            int32_t e = c_ptr[c + 1];
            int32_t deg = e - s;
            if (deg == 0) continue;

            float* v2c = v2c_stack;
            if (deg > 128) {
                if (static_cast<int32_t>(sc.v2c_heap.size()) < deg) sc.v2c_heap.resize(static_cast<size_t>(deg));
                v2c = sc.v2c_heap.data();
            }

            float sgn = syn[c] ? -1.0f : 1.0f;
            float min1 = 1e30f;
            float min2 = 1e30f;
            int32_t idx1 = -1;
            for (int32_t j = 0; j < deg; ++j) {
                int32_t p = s + j;
                float val = tot_llr[ce_v[p]] - c2v[p];
                v2c[j] = val;
                float av;
                if (val < 0.0f) {
                    sgn = -sgn;
                    av = -val;
                } else {
                    av = val;
                }
                if (av < min1) {
                    min2 = min1;
                    min1 = av;
                    idx1 = j;
                } else if (av < min2) {
                    min2 = av;
                }
            }

            for (int32_t j = 0; j < deg; ++j) {
                int32_t p = s + j;
                float val = v2c[j];
                float msgn = (val < 0.0f) ? -sgn : sgn;
                float mag = (j == idx1) ? min2 : min1;
                float nm = msgn * scale * mag;
                if (nm > llr_clip) nm = llr_clip;
                else if (nm < -llr_clip) nm = -llr_clip;
                float old_c = c2v[p];
                if (damp_now) {
                    nm = damping * old_c + od_f * nm;
                }
                float delta = nm - old_c;
                if (delta > dirty_eps || delta < -dirty_eps) {
                    int32_t v = ce_v[p];
                    c2v[p] = nm;
                    float new_t = tot_llr[v] + delta;
                    tot_llr[v] = new_t;
                    uint8_t new_h = (new_t < 0.0f) ? 1 : 0;
                    int32_t vs = v_cptr[v];
                    int32_t ve = v_cptr[v + 1];
                    if (new_h != hard[v]) {
                        hard[v] = new_h;
                        for (int32_t q = vs; q < ve; ++q) {
                            int32_t cc = v_checks[q];
                            if (syn_res[cc]) {
                                syn_res[cc] = 0;
                                --n_unsat;
                            } else {
                                syn_res[cc] = 1;
                                ++n_unsat;
                            }
                            next_dirty[cc] = 1;
                        }
                    } else {
                        for (int32_t q = vs; q < ve; ++q) {
                            next_dirty[v_checks[q]] = 1;
                        }
                    }
                    any_dirty = true;
                }
            }
            if (n_unsat == 0) {
                float en = 0.0f;
                uint64_t ob = 0ULL;
                for (int32_t v = 0; v < n_err; ++v) {
                    if (hard[v]) {
                        en += prior_llr[v];
                        ob ^= obs_mask[v];
                    }
                }
                out_ob = ob;
                out_en = en;
                return true;
            }
        }
        if (!any_dirty) break;
        std::swap(dirty, next_dirty);
        std::memset(next_dirty, 0, static_cast<size_t>(n_det));
    }
    out_ob = 0ULL;
    out_en = 1e30f;
    return false;
}

// Lazy-epoch sparse active-cone Leg-0: ZERO memset over K or n_err.
// Starts solely from active syndrome checks (syn[c] == 1) and lazily initializes
// c2v/tot_llr/hard per check/variable via monotonically bumped touch_epoch.
// Returns true on exact zero-residual syndrome satisfaction.
inline bool dirty_relay_leg_sparse(
    const uint8_t* syn,
    const ReorderedGraph& g,
    int32_t max_iters,
    float scale,
    float damping,
    float llr_clip,
    float dirty_eps,
    RelayScratch& sc,
    uint64_t& out_ob,
    float& out_en,
    uint32_t& out_te
) {
    const int32_t n_det = g.n_det;
    const int32_t n_err = g.n_err;
    const int32_t* c_ptr = g.c_ptr;
    const int32_t* ce_v = g.ce_v.data();
    const int32_t* v_cptr = g.v_cptr;
    const int32_t* v_checks = g.v_checks;
    const float* prior_llr = g.prior_llr;
    const uint64_t* obs_mask = g.obs_mask;

    float* c2v = sc.c2v.data();
    float* tot_llr = sc.tot_llr.data();
    uint8_t* hard = sc.hard.data();
    uint8_t* syn_res = sc.syn_res.data();
    uint32_t* c_te = sc.c_touch_epoch.data();
    uint32_t* v_te = sc.v_touch_epoch.data();

    uint32_t te = ++sc.touch_epoch;
    if (te == 0U) {
        std::fill(sc.c_touch_epoch.begin(), sc.c_touch_epoch.end(), 0U);
        std::fill(sc.v_touch_epoch.begin(), sc.v_touch_epoch.end(), 0U);
        te = ++sc.touch_epoch;
    }
    out_te = te;
    sc.touched_v.clear();
    sc.dirty_q.clear();
    sc.next_dirty_q.clear();

    int32_t n_unsat = 0;
    for (int32_t c = 0; c < n_det; ++c) {
        uint8_t sv = syn[c];
        syn_res[c] = sv;
        if (sv) {
            ++n_unsat;
            sc.dirty_q.push_back(c);
        }
    }
    if (n_unsat == 0) {
        out_ob = 0ULL;
        out_en = 0.0f;
        return true;
    }

    const float od_f = 1.0f - damping;
    const bool use_damp = (damping > 0.0f);
    float v2c_stack[128];
    const float wake_eps = dirty_eps * 1.5f;

    for (int32_t it = 0; it < max_iters; ++it) {
        if (sc.dirty_q.empty()) break;
        const bool damp_now = use_damp && (it > 0);
        uint32_t ep = ++sc.epoch;
        if (ep == 0U) {
            std::fill(sc.dirty_epoch.begin(), sc.dirty_epoch.end(), 0U);
            ep = ++sc.epoch;
        }
        sc.next_dirty_q.clear();

        for (size_t qi = 0; qi < sc.dirty_q.size(); ++qi) {
            int32_t c = sc.dirty_q[qi];
            int32_t s = c_ptr[c];
            int32_t e = c_ptr[c + 1];
            int32_t deg = e - s;
            if (deg == 0) continue;

            if (c_te[c] != te) {
                c_te[c] = te;
                std::memset(c2v + s, 0, static_cast<size_t>(deg) * sizeof(float));
            }

            float* v2c = v2c_stack;
            if (deg > 128) {
                if (static_cast<int32_t>(sc.v2c_heap.size()) < deg) sc.v2c_heap.resize(static_cast<size_t>(deg));
                v2c = sc.v2c_heap.data();
            }

            float sgn = syn[c] ? -1.0f : 1.0f;
            float min1 = 1e30f;
            float min2 = 1e30f;
            int32_t idx1 = -1;
            for (int32_t j = 0; j < deg; ++j) {
                int32_t p = s + j;
                int32_t v = ce_v[p];
                if (v_te[v] != te) {
                    v_te[v] = te;
                    tot_llr[v] = prior_llr[v];
                    hard[v] = 0;
                    sc.touched_v.push_back(v);
                }
                float val = tot_llr[v] - c2v[p];
                v2c[j] = val;
                float av;
                if (val < 0.0f) {
                    sgn = -sgn;
                    av = -val;
                } else {
                    av = val;
                }
                if (av < min1) {
                    min2 = min1;
                    min1 = av;
                    idx1 = j;
                } else if (av < min2) {
                    min2 = av;
                }
            }

            for (int32_t j = 0; j < deg; ++j) {
                int32_t p = s + j;
                float val = v2c[j];
                float msgn = (val < 0.0f) ? -sgn : sgn;
                float mag = (j == idx1) ? min2 : min1;
                float nm = msgn * scale * mag;
                if (nm > llr_clip) nm = llr_clip;
                else if (nm < -llr_clip) nm = -llr_clip;
                float old_c = c2v[p];
                if (damp_now) {
                    nm = damping * old_c + od_f * nm;
                }
                float delta = nm - old_c;
                if (delta > dirty_eps || delta < -dirty_eps) {
                    int32_t v = ce_v[p];
                    c2v[p] = nm;
                    float new_t = tot_llr[v] + delta;
                    tot_llr[v] = new_t;
                    uint8_t new_h = (new_t < 0.0f) ? 1 : 0;
                    int32_t vs = v_cptr[v];
                    int32_t ve = v_cptr[v + 1];
                    if (new_h != hard[v]) {
                        hard[v] = new_h;
                        for (int32_t q = vs; q < ve; ++q) {
                            int32_t cc = v_checks[q];
                            if (syn_res[cc]) {
                                syn_res[cc] = 0;
                                --n_unsat;
                            } else {
                                syn_res[cc] = 1;
                                ++n_unsat;
                            }
                            if (sc.dirty_epoch[static_cast<size_t>(cc)] != ep) {
                                sc.dirty_epoch[static_cast<size_t>(cc)] = ep;
                                sc.next_dirty_q.push_back(cc);
                            }
                        }
                    } else if (delta > wake_eps || delta < -wake_eps) {
                        for (int32_t q = vs; q < ve; ++q) {
                            int32_t cc = v_checks[q];
                            if (syn_res[cc] || new_t < 4.0f || c_te[cc] == te) {
                                if (sc.dirty_epoch[static_cast<size_t>(cc)] != ep) {
                                    sc.dirty_epoch[static_cast<size_t>(cc)] = ep;
                                    sc.next_dirty_q.push_back(cc);
                                }
                            }
                        }
                    }
                }
            }

            if (n_unsat == 0) {
                float en = 0.0f;
                uint64_t ob = 0ULL;
                for (int32_t v : sc.touched_v) {
                    if (hard[v]) {
                        en += prior_llr[v];
                        ob ^= obs_mask[v];
                    }
                }
                out_ob = ob;
                out_en = en;
                return true;
            }
        }
        sc.dirty_q.swap(sc.next_dirty_q);
    }

    (void)n_err;
    out_ob = 0ULL;
    out_en = 1e30f;
    return false;
}

int32_t run_relay_impl(
    int32_t n_shots,
    const uint8_t* dets,
    const uint64_t* fallback_mask,
    int32_t n_det,
    int32_t n_err,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const int32_t* c_ptr,
    const int32_t* c_idx,
    const int32_t* edge_v,
    const int32_t* v_cptr,
    const int32_t* v_checks,
    const uint64_t* H_cols_bp,
    int32_t n_words,
    int32_t max_rank,
    int32_t n_legs,
    int32_t leg0_iters,
    int32_t leg_iters,
    int32_t max_solutions,
    float scale,
    float damping,
    float gamma_low,
    float gamma_high,
    float energy_gate,
    float dirty_eps,
    float llr_clip,
    int32_t use_osd_fallback,
    int32_t osd_cs_order,
    const int32_t* base_order,
    uint64_t seed,
    int32_t n_threads,
    int32_t mode,
    uint64_t* out_preds_mask,
    uint8_t* out_conv
) {
    if (n_shots <= 0 || n_det <= 0 || n_err <= 0) return -1;
    if (use_osd_fallback && H_cols_bp == nullptr) return -2;

    const bool turbo = (mode == 1);
    const bool turbo_fast_exit = (mode == 1 || mode == 2);
    ReorderedGraph g = build_reordered_graph(
        n_det, n_err, c_ptr, c_idx, edge_v, v_cptr, v_checks,
        prior_llr, obs_mask, base_order, scale, llr_clip, false
    );

    const float g_span = gamma_high - gamma_low;
    const int32_t rank_lim = (max_rank > 0 && max_rank <= n_det) ? max_rank : n_det;
    const int32_t nw = (n_words > 0) ? n_words : std::max(1, (n_det + 63) / 64);

    // Compute median prior LLR once for adaptive syndrome-weight energy gate in turbo mode.
    float typical_llr = 5.0f;
    if (turbo_fast_exit && n_err > 0) {
        std::vector<float> tmp(prior_llr, prior_llr + n_err);
        std::nth_element(tmp.begin(), tmp.begin() + (n_err / 2), tmp.end());
        typical_llr = std::max(0.5f, tmp[static_cast<size_t>(n_err / 2)]);
    }

    parallel_for_dynamic(n_shots, n_threads, [&](int32_t start, int32_t end) {
        RelayScratch sc;
        init_relay_scratch(sc, n_det, n_err, g.K);

        for (int32_t i = start; i < end; ++i) {
            const uint8_t* syn = dets + static_cast<size_t>(i) * static_cast<size_t>(n_det);
            if (is_trivial_syndrome(syn, n_det)) {
                out_preds_mask[i] = 0ULL;
                out_conv[i] = 1;
                continue;
            }

            uint64_t best_ob = 0ULL;
            float best_en = 1e30f;
            int32_t n_sols = 0;
            bool conv0 = false;
            uint64_t ob0 = 0ULL;
            float en0 = 1e30f;

            uint32_t leg0_te = 0U;
            if (turbo) {
                // Fast-path: lazy-epoch sparse active-syndrome cone Leg-0 (zero memset over K/n_err).
                conv0 = dirty_relay_leg_sparse(
                    syn, g, leg0_iters, scale, damping, llr_clip, dirty_eps, sc, ob0, en0, leg0_te
                );
                if (conv0) {
                    float gate = energy_gate;
                    if (gate >= 900.0f) {
                        out_preds_mask[i] = ob0;
                        out_conv[i] = 1;
                        continue;
                    }
                    if (en0 <= gate) {
                        out_preds_mask[i] = ob0;
                        out_conv[i] = 1;
                        continue;
                    }
                    best_en = en0;
                    best_ob = ob0;
                    n_sols = 1;
                }
            } else {
                std::memcpy(sc.order.data(), g.base_order.data(), static_cast<size_t>(n_det) * sizeof(int32_t));
                std::memcpy(sc.eff_prior.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
                std::memcpy(sc.prev_margin.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));

                conv0 = dirty_relay_leg_exact(
                    syn, g, sc.eff_prior.data(), leg0_iters, scale, damping, llr_clip, dirty_eps,
                    sc.order.data(), sc, ob0, en0
                );
                if (conv0) {
                    best_en = en0;
                    best_ob = ob0;
                    n_sols = 1;
                    float gate = energy_gate;
                    if (mode == 2 && gate >= 900.0f) {
                        int32_t sw = count_syndrome_weight(syn, n_det);
                        gate = (0.55f * static_cast<float>(sw) + 1.5f) * typical_llr;
                    }
                    if (en0 <= gate) {
                        out_preds_mask[i] = best_ob;
                        out_conv[i] = 1;
                        continue;
                    }
                }
            }

            // Copy order and materialize untouched tot_llr entries if turbo sparse leg-0 ran.
            if (turbo) {
                std::memcpy(sc.order.data(), g.base_order.data(), static_cast<size_t>(n_det) * sizeof(int32_t));
                std::memcpy(sc.prev_margin.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
                std::memcpy(sc.leg0_llr.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
                for (int32_t v : sc.touched_v) {
                    float m = sc.tot_llr[static_cast<size_t>(v)];
                    if (m > llr_clip) m = llr_clip;
                    else if (m < -llr_clip) m = -llr_clip;
                    sc.prev_margin[static_cast<size_t>(v)] = m;
                    sc.leg0_llr[static_cast<size_t>(v)] = m;
                }
                (void)leg0_te;
            } else {
                for (int32_t v = 0; v < n_err; ++v) {
                    float m = sc.tot_llr[static_cast<size_t>(v)];
                    if (m > llr_clip) m = llr_clip;
                    else if (m < -llr_clip) m = -llr_clip;
                    sc.prev_margin[static_cast<size_t>(v)] = m;
                    sc.leg0_llr[static_cast<size_t>(v)] = m;
                }
            }

            uint64_t rng_state = seed ^ (static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ULL);
            for (int32_t leg = 1; leg < n_legs; ++leg) {
                for (int32_t v = 0; v < n_err; ++v) {
                    rng_state += 0x9E3779B97F4A7C15ULL;
                    float gm = gamma_low + g_span * hash_rand_f32(rng_state);
                    float ep = (1.0f - gm) * prior_llr[v] + gm * sc.prev_margin[static_cast<size_t>(v)];
                    if (ep > llr_clip) ep = llr_clip;
                    else if (ep < -llr_clip) ep = -llr_clip;
                    sc.eff_prior[static_cast<size_t>(v)] = ep;
                }
                for (int32_t idx = n_det - 1; idx > 0; --idx) {
                    rng_state += 0x9E3779B97F4A7C15ULL;
                    int32_t j = static_cast<int32_t>(hash_rand_f32(rng_state) * static_cast<float>(idx + 1));
                    if (j > idx) j = idx;
                    std::swap(sc.order[static_cast<size_t>(idx)], sc.order[static_cast<size_t>(j)]);
                }

                uint64_t ob_l = 0ULL;
                float en_l = 1e30f;
                bool conv_l = dirty_relay_leg_exact(
                    syn, g, sc.eff_prior.data(), leg_iters, scale, damping, llr_clip, dirty_eps,
                    sc.order.data(), sc, ob_l, en_l
                );
                if (conv_l) {
                    ++n_sols;
                    if (en_l < best_en) {
                        best_en = en_l;
                        best_ob = ob_l;
                    }
                    if (n_sols >= max_solutions) break;
                } else {
                    for (int32_t v = 0; v < n_err; ++v) {
                        float m = sc.tot_llr[static_cast<size_t>(v)];
                        if (m > llr_clip) m = llr_clip;
                        else if (m < -llr_clip) m = -llr_clip;
                        sc.prev_margin[static_cast<size_t>(v)] =
                            0.5f * sc.prev_margin[static_cast<size_t>(v)] + 0.5f * m;
                    }
                }
                if (conv0 && leg >= 6) break;
            }

            if (n_sols > 0) {
                out_preds_mask[i] = best_ob;
                out_conv[i] = 1;
            } else if (use_osd_fallback) {
                uint64_t ob_osd = 0ULL;
                float en_osd = 1e30f;
                bool ok = solve_osd_cs_bitpacked(
                    syn, n_det, n_err, nw, rank_lim, sc.leg0_llr.data(),
                    prior_llr, obs_mask, H_cols_bp, osd_cs_order, sc.osd, ob_osd, en_osd
                );
                if (ok) {
                    out_preds_mask[i] = ob_osd;
                } else {
                    out_preds_mask[i] = (fallback_mask != nullptr) ? fallback_mask[i] : 0ULL;
                }
                out_conv[i] = 0;
            } else {
                out_preds_mask[i] = (fallback_mask != nullptr) ? fallback_mask[i] : 0ULL;
                out_conv[i] = 0;
            }
        }
    });

    return 0;
}

// ============================================================================
// PinForge-CavityOSD v1.2:
//   1. Nanosecond uint64_t zero-syndrome skip.
//   2. Per-iteration disordered memory Relay-BP (Leg-0 fast path + multi-leg
//      disordered gamma in [gamma_low, gamma_high], exact dirty-bit serial
//      updates, exact NLL selection across up to max_solutions valid matches).
//   3. Ensemble-averaged cavity marginal ranking L_bar_v = (1/K) sum_l L_v^(l)
//      canceling trapping-set limit-cycle oscillations, feeding an optimized
//      bitpacked uint64_t GF(2) OSD-CS solver (order-1 / order-2 / order-3 /
//      order-4 combination sweep with nonzero-word bounds & lazy prefix sort).
// ============================================================================

inline bool dirty_memory_relay_leg(
    const uint8_t* syn,
    const ReorderedGraph& g,
    const float* init_eff_prior,
    const float* gamma_vec,
    bool use_in_iter_mem,
    int32_t max_iters,
    float scale,
    float damping,
    float llr_clip,
    float dirty_eps,
    const int32_t* check_order,
    RelayScratch& sc,
    uint64_t& out_ob,
    float& out_en
) {
    const int32_t n_det = g.n_det;
    const int32_t n_err = g.n_err;
    const int32_t K = g.K;
    const int32_t* c_ptr = g.c_ptr;
    const int32_t* ce_v = g.ce_v.data();
    const int32_t* v_cptr = g.v_cptr;
    const int32_t* v_checks = g.v_checks;
    const float* prior_llr = g.prior_llr;
    const uint64_t* obs_mask = g.obs_mask;

    float* c2v = sc.c2v.data();
    float* tot_llr = sc.tot_llr.data();
    float* eff_prior = sc.eff_prior.data();
    uint8_t* hard = sc.hard.data();
    uint8_t* syn_res = sc.syn_res.data();
    uint8_t* dirty = sc.dirty.data();
    uint8_t* next_dirty = sc.next_dirty.data();

    std::memset(c2v, 0, static_cast<size_t>(K) * sizeof(float));

    int32_t n_unsat = 0;
    for (int32_t c = 0; c < n_det; ++c) {
        uint8_t sv = syn[c];
        syn_res[c] = sv;
        n_unsat += sv;
        dirty[c] = 1;
        next_dirty[c] = 0;
    }

    for (int32_t v = 0; v < n_err; ++v) {
        float ep = init_eff_prior[v];
        eff_prior[v] = ep;
        tot_llr[v] = ep;
        if (ep < 0.0f) {
            hard[v] = 1;
            int32_t vs = v_cptr[v];
            int32_t ve = v_cptr[v + 1];
            for (int32_t q = vs; q < ve; ++q) {
                int32_t cc = v_checks[q];
                if (syn_res[cc]) {
                    syn_res[cc] = 0;
                    --n_unsat;
                } else {
                    syn_res[cc] = 1;
                    ++n_unsat;
                }
            }
        } else {
            hard[v] = 0;
        }
    }

    auto finish_solution = [&]() {
        float en = 0.0f;
        uint64_t ob = 0ULL;
        for (int32_t v = 0; v < n_err; ++v) {
            if (hard[v]) {
                en += prior_llr[v];
                ob ^= obs_mask[v];
            }
        }
        out_ob = ob;
        out_en = en;
    };

    if (n_unsat == 0) {
        finish_solution();
        return true;
    }

    const float od_f = 1.0f - damping;
    const bool use_damp = (damping > 0.0f);
    float v2c_stack[128];

    for (int32_t it = 0; it < max_iters; ++it) {
        bool any_dirty = false;
        const bool damp_now = use_damp && (it > 0);
        for (int32_t oi = 0; oi < n_det; ++oi) {
            int32_t c = check_order[oi];
            if (!dirty[c]) continue;
            int32_t s = c_ptr[c];
            int32_t e = c_ptr[c + 1];
            int32_t deg = e - s;
            if (deg == 0) continue;

            float* v2c = v2c_stack;
            if (deg > 128) {
                if (static_cast<int32_t>(sc.v2c_heap.size()) < deg) {
                    sc.v2c_heap.resize(static_cast<size_t>(deg));
                }
                v2c = sc.v2c_heap.data();
            }

            float sgn = syn[c] ? -1.0f : 1.0f;
            float min1 = 1e30f;
            float min2 = 1e30f;
            int32_t idx1 = -1;
            for (int32_t j = 0; j < deg; ++j) {
                int32_t p = s + j;
                float val = tot_llr[ce_v[p]] - c2v[p];
                v2c[j] = val;
                float av;
                if (val < 0.0f) {
                    sgn = -sgn;
                    av = -val;
                } else {
                    av = val;
                }
                if (av < min1) {
                    min2 = min1;
                    min1 = av;
                    idx1 = j;
                } else if (av < min2) {
                    min2 = av;
                }
            }

            for (int32_t j = 0; j < deg; ++j) {
                int32_t p = s + j;
                float val = v2c[j];
                float msgn = (val < 0.0f) ? -sgn : sgn;
                float mag = (j == idx1) ? min2 : min1;
                float nm = msgn * scale * mag;
                if (nm > llr_clip) nm = llr_clip;
                else if (nm < -llr_clip) nm = -llr_clip;
                float old_c = c2v[p];
                if (damp_now) {
                    nm = damping * old_c + od_f * nm;
                }
                float delta = nm - old_c;
                if (delta > dirty_eps || delta < -dirty_eps) {
                    int32_t v = ce_v[p];
                    c2v[p] = nm;
                    float new_t = tot_llr[v] + delta;
                    tot_llr[v] = new_t;
                    uint8_t new_h = (new_t < 0.0f) ? 1 : 0;
                    int32_t vs = v_cptr[v];
                    int32_t ve = v_cptr[v + 1];
                    if (new_h != hard[v]) {
                        hard[v] = new_h;
                        for (int32_t q = vs; q < ve; ++q) {
                            int32_t cc = v_checks[q];
                            if (syn_res[cc]) {
                                syn_res[cc] = 0;
                                --n_unsat;
                            } else {
                                syn_res[cc] = 1;
                                ++n_unsat;
                            }
                            next_dirty[cc] = 1;
                        }
                    } else {
                        for (int32_t q = vs; q < ve; ++q) {
                            next_dirty[v_checks[q]] = 1;
                        }
                    }
                    any_dirty = true;
                }
            }
            if (n_unsat == 0) {
                finish_solution();
                return true;
            }
        }

        // Exact IBM-style per-iteration disordered memory-BP update (arXiv:2506.01779).
        if (use_in_iter_mem && gamma_vec != nullptr) {
            for (int32_t v = 0; v < n_err; ++v) {
                float gv = gamma_vec[v];
                if (gv == 0.0f) continue;
                float m_prev = tot_llr[v];
                if (m_prev > llr_clip) m_prev = llr_clip;
                else if (m_prev < -llr_clip) m_prev = -llr_clip;
                float new_ep = (1.0f - gv) * prior_llr[v] + gv * m_prev;
                if (new_ep > llr_clip) new_ep = llr_clip;
                else if (new_ep < -llr_clip) new_ep = -llr_clip;
                float dep = new_ep - eff_prior[v];
                if (dep > dirty_eps || dep < -dirty_eps) {
                    eff_prior[v] = new_ep;
                    float new_t = tot_llr[v] + dep;
                    tot_llr[v] = new_t;
                    uint8_t new_h = (new_t < 0.0f) ? 1 : 0;
                    int32_t vs = v_cptr[v];
                    int32_t ve = v_cptr[v + 1];
                    if (new_h != hard[v]) {
                        hard[v] = new_h;
                        for (int32_t q = vs; q < ve; ++q) {
                            int32_t cc = v_checks[q];
                            if (syn_res[cc]) {
                                syn_res[cc] = 0;
                                --n_unsat;
                            } else {
                                syn_res[cc] = 1;
                                ++n_unsat;
                            }
                            next_dirty[cc] = 1;
                        }
                    } else {
                        for (int32_t q = vs; q < ve; ++q) {
                            next_dirty[v_checks[q]] = 1;
                        }
                    }
                    any_dirty = true;
                }
            }
            if (n_unsat == 0) {
                finish_solution();
                return true;
            }
        }

        if (!any_dirty) break;
        std::swap(dirty, next_dirty);
        std::memset(next_dirty, 0, static_cast<size_t>(n_det));
    }

    out_ob = 0ULL;
    out_en = 1e30f;
    return false;
}

struct OsdV12Scratch {
    std::vector<int32_t> order;
    std::vector<float> rank_key;
    std::vector<int32_t> piv_idx;
    std::vector<int32_t> piv_col;
    std::vector<int32_t> piv_w_lo;
    std::vector<int32_t> piv_w_hi;
    std::vector<uint64_t> e_vec;
    std::vector<uint64_t> u_vec;
    std::vector<uint64_t> h;
    std::vector<uint64_t> u;
    std::vector<uint64_t> s_bp;
    std::vector<uint8_t> free_base_bit;
    std::vector<int32_t> free_cols;
    std::vector<uint64_t> free_u;
    std::vector<float> free_e_delta;
    std::vector<uint64_t> free_o;
    std::vector<uint8_t> free_ok;
    std::vector<uint64_t> tmp_u;
};

void ensure_osd_v12_scratch(
    OsdV12Scratch& sc, int32_t n_det, int32_t n_err, int32_t n_words, int32_t max_rank, int32_t cs_order
) {
    int32_t u_words = std::max(1, (max_rank + 63) / 64);
    int32_t free_cap = std::max(1, cs_order);
    if (static_cast<int32_t>(sc.order.size()) < n_err) sc.order.resize(static_cast<size_t>(n_err));
    if (static_cast<int32_t>(sc.rank_key.size()) < n_err) sc.rank_key.resize(static_cast<size_t>(n_err));
    if (static_cast<int32_t>(sc.piv_idx.size()) < n_det) sc.piv_idx.resize(static_cast<size_t>(n_det));
    if (static_cast<int32_t>(sc.piv_col.size()) < max_rank) sc.piv_col.resize(static_cast<size_t>(max_rank));
    if (static_cast<int32_t>(sc.piv_w_lo.size()) < max_rank) sc.piv_w_lo.resize(static_cast<size_t>(max_rank));
    if (static_cast<int32_t>(sc.piv_w_hi.size()) < max_rank) sc.piv_w_hi.resize(static_cast<size_t>(max_rank));
    if (static_cast<int32_t>(sc.e_vec.size()) < max_rank * n_words) {
        sc.e_vec.resize(static_cast<size_t>(max_rank) * static_cast<size_t>(n_words));
    }
    if (static_cast<int32_t>(sc.u_vec.size()) < max_rank * u_words) {
        sc.u_vec.resize(static_cast<size_t>(max_rank) * static_cast<size_t>(u_words));
    }
    if (static_cast<int32_t>(sc.h.size()) < n_words) sc.h.resize(static_cast<size_t>(n_words));
    if (static_cast<int32_t>(sc.u.size()) < u_words) sc.u.resize(static_cast<size_t>(u_words));
    if (static_cast<int32_t>(sc.s_bp.size()) < n_words) sc.s_bp.resize(static_cast<size_t>(n_words));
    if (static_cast<int32_t>(sc.free_base_bit.size()) < n_err) {
        sc.free_base_bit.resize(static_cast<size_t>(n_err));
    }
    if (static_cast<int32_t>(sc.free_cols.size()) < free_cap) sc.free_cols.resize(static_cast<size_t>(free_cap));
    if (static_cast<int32_t>(sc.free_u.size()) < free_cap * u_words) {
        sc.free_u.resize(static_cast<size_t>(free_cap) * static_cast<size_t>(u_words));
    }
    if (static_cast<int32_t>(sc.free_e_delta.size()) < free_cap) {
        sc.free_e_delta.resize(static_cast<size_t>(free_cap));
    }
    if (static_cast<int32_t>(sc.free_o.size()) < free_cap) sc.free_o.resize(static_cast<size_t>(free_cap));
    if (static_cast<int32_t>(sc.free_ok.size()) < free_cap) sc.free_ok.resize(static_cast<size_t>(free_cap));
    if (static_cast<int32_t>(sc.tmp_u.size()) < u_words) sc.tmp_u.resize(static_cast<size_t>(u_words));
}

// Optimized native C++17 bitpacked uint64_t GF(2) OSD-CS (order 1..4) with:
//   - lazy prefix sorting (exact match to full sort when prefix spans rank)
//   - per-pivot nonzero-word bounds [piv_w_lo, piv_w_hi]
//   - rank_mode=0: signed ensemble LLR ascending, free bits fixed to 0
//   - rank_mode=1: |ensemble LLR| ascending (Roffe ordering), free bits fixed to BP hard decision
bool solve_osd_cs_v12(
    const uint8_t* syn,
    int32_t n_det,
    int32_t n_err,
    int32_t n_words,
    int32_t max_rank,
    const float* ens_llr,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const uint64_t* H_cols_bp,
    int32_t cs_order,
    int32_t cs_max_weight,
    int32_t rank_mode,
    OsdV12Scratch& sc,
    uint64_t& out_obs,
    float& out_energy,
    int32_t n2_cap = 20,
    int32_t n3_cap = 10,
    int32_t n4_cap = 8
) {
    const int32_t rank_cap = std::max(1, std::min(max_rank, n_det));
    const int32_t u_words = std::max(1, (rank_cap + 63) / 64);
    const int32_t cs_cap = std::max(0, cs_order);
    ensure_osd_v12_scratch(sc, n_det, n_err, n_words, rank_cap, std::max(1, cs_cap));

    std::fill_n(sc.s_bp.data(), n_words, 0ULL);
    for (int32_t d = 0; d < n_det; ++d) {
        if (syn[d]) {
            sc.s_bp[static_cast<size_t>(d >> 6)] |= (1ULL << (d & 63));
        }
    }

    const float* src_llr = (ens_llr != nullptr) ? ens_llr : prior_llr;
    const bool use_hard_free = (rank_mode == 1 && ens_llr != nullptr);
    for (int32_t v = 0; v < n_err; ++v) {
        float val = src_llr[v];
        if (use_hard_free) {
            sc.rank_key[static_cast<size_t>(v)] = std::fabs(val);
            sc.free_base_bit[static_cast<size_t>(v)] = (val < 0.0f) ? 1 : 0;
        } else {
            sc.rank_key[static_cast<size_t>(v)] = val;
            sc.free_base_bit[static_cast<size_t>(v)] = 0;
        }
        sc.order[static_cast<size_t>(v)] = v;
    }

    const float* rkey = sc.rank_key.data();
    auto cmp_idx = [rkey](int32_t a, int32_t b) {
        float va = rkey[a];
        float vb = rkey[b];
        return (va < vb) || (va == vb && a < b);
    };

    // Lazy prefix sort: sort only the lowest-key prefix first; extend iff needed.
    int32_t sorted_end = 0;
    int32_t first_chunk = std::min(n_err, std::max(rank_cap + cs_cap + 256, 1024));
    if (first_chunk < n_err) {
        std::nth_element(sc.order.begin(), sc.order.begin() + first_chunk, sc.order.begin() + n_err, cmp_idx);
        std::sort(sc.order.begin(), sc.order.begin() + first_chunk, cmp_idx);
        sorted_end = first_chunk;
    } else {
        std::sort(sc.order.begin(), sc.order.begin() + n_err, cmp_idx);
        sorted_end = n_err;
    }

    std::fill_n(sc.piv_idx.data(), n_det, -1);
    int32_t rank = 0;
    int32_t n_free = 0;
    float base_free_en = 0.0f;
    uint64_t base_free_ob = 0ULL;

    uint64_t* h = sc.h.data();
    uint64_t* u = sc.u.data();

    auto process_range = [&](int32_t idx_start, int32_t idx_end) {
        for (int32_t idx = idx_start; idx < idx_end; ++idx) {
            int32_t ei = sc.order[static_cast<size_t>(idx)];
            const uint64_t* col = H_cols_bp + static_cast<size_t>(ei) * static_cast<size_t>(n_words);
            std::memcpy(h, col, static_cast<size_t>(n_words) * sizeof(uint64_t));
            std::fill_n(u, u_words, 0ULL);

            int32_t found = -1;
            for (int32_t w = 0; w < n_words; ++w) {
                uint64_t val = h[w];
                while (val != 0ULL) {
                    int32_t b = ctz64(val);
                    int32_t r = (w << 6) + b;
                    int32_t pk = sc.piv_idx[static_cast<size_t>(r)];
                    if (pk >= 0) {
                        const uint64_t* ep =
                            sc.e_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(n_words);
                        const uint64_t* up =
                            sc.u_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(u_words);
                        int32_t wh = sc.piv_w_hi[static_cast<size_t>(pk)];
                        for (int32_t ww = w; ww <= wh; ++ww) h[ww] ^= ep[ww];
                        for (int32_t ww = 0; ww < u_words; ++ww) u[ww] ^= up[ww];
                        val = h[w];
                    } else {
                        found = r;
                        break;
                    }
                }
                if (found >= 0) break;
            }

            if (found >= 0 && rank < rank_cap) {
                u[rank >> 6] |= (1ULL << (rank & 63));
                uint64_t* ep = sc.e_vec.data() + static_cast<size_t>(rank) * static_cast<size_t>(n_words);
                uint64_t* up = sc.u_vec.data() + static_cast<size_t>(rank) * static_cast<size_t>(u_words);
                int32_t lo = n_words;
                int32_t hi = -1;
                for (int32_t ww = 0; ww < n_words; ++ww) {
                    ep[ww] = h[ww];
                    if (h[ww] != 0ULL) {
                        if (ww < lo) lo = ww;
                        hi = ww;
                    }
                }
                std::memcpy(up, u, static_cast<size_t>(u_words) * sizeof(uint64_t));
                sc.piv_idx[static_cast<size_t>(found)] = rank;
                sc.piv_col[static_cast<size_t>(rank)] = ei;
                sc.piv_w_lo[static_cast<size_t>(rank)] = (lo <= hi) ? lo : 0;
                sc.piv_w_hi[static_cast<size_t>(rank)] = (lo <= hi) ? hi : 0;
                ++rank;
                if (rank == rank_cap && n_free >= cs_cap) {
                    return;
                }
            } else {
                if (n_free < cs_cap) {
                    sc.free_cols[static_cast<size_t>(n_free)] = ei;
                    ++n_free;
                }
                if (use_hard_free && sc.free_base_bit[static_cast<size_t>(ei)]) {
                    for (int32_t ww = 0; ww < n_words; ++ww) sc.s_bp[static_cast<size_t>(ww)] ^= col[ww];
                    base_free_en += prior_llr[ei];
                    base_free_ob ^= obs_mask[ei];
                }
            }
        }
    };

    process_range(0, sorted_end);
    if ((rank < rank_cap || n_free < cs_cap || use_hard_free) && sorted_end < n_err) {
        if (use_hard_free) {
            // For any remaining free cols with BP hard bit=1, XOR them into s_bp;
            // only sort if rank < rank_cap or n_free < cs_cap.
            if (rank < rank_cap || n_free < cs_cap) {
                std::sort(sc.order.begin() + sorted_end, sc.order.begin() + n_err, cmp_idx);
                process_range(sorted_end, n_err);
            } else {
                for (int32_t idx = sorted_end; idx < n_err; ++idx) {
                    int32_t ei = sc.order[static_cast<size_t>(idx)];
                    if (sc.free_base_bit[static_cast<size_t>(ei)]) {
                        const uint64_t* col =
                            H_cols_bp + static_cast<size_t>(ei) * static_cast<size_t>(n_words);
                        for (int32_t ww = 0; ww < n_words; ++ww) sc.s_bp[static_cast<size_t>(ww)] ^= col[ww];
                        base_free_en += prior_llr[ei];
                        base_free_ob ^= obs_mask[ei];
                    }
                }
            }
        } else {
            std::sort(sc.order.begin() + sorted_end, sc.order.begin() + n_err, cmp_idx);
            process_range(sorted_end, n_err);
        }
    }

    // Back-substitute syndrome s_bp into pivot basis
    std::memcpy(h, sc.s_bp.data(), static_cast<size_t>(n_words) * sizeof(uint64_t));
    std::fill_n(u, u_words, 0ULL);
    for (int32_t w = 0; w < n_words; ++w) {
        uint64_t val = h[w];
        while (val != 0ULL) {
            int32_t b = ctz64(val);
            int32_t r = (w << 6) + b;
            int32_t pk = sc.piv_idx[static_cast<size_t>(r)];
            if (pk < 0) {
                out_obs = 0ULL;
                out_energy = 1e30f;
                return false;
            }
            const uint64_t* ep = sc.e_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(n_words);
            const uint64_t* up = sc.u_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(u_words);
            int32_t wh = sc.piv_w_hi[static_cast<size_t>(pk)];
            for (int32_t ww = w; ww <= wh; ++ww) h[ww] ^= ep[ww];
            for (int32_t ww = 0; ww < u_words; ++ww) u[ww] ^= up[ww];
            val = h[w];
        }
    }
    for (int32_t w = 0; w < n_words; ++w) {
        if (h[w] != 0ULL) {
            out_obs = 0ULL;
            out_energy = 1e30f;
            return false;
        }
    }

    auto eval_candidate = [&](const uint64_t* u_vec, float f_en, uint64_t f_ob, float& best_e, uint64_t& best_o) {
        float en = f_en;
        uint64_t ob = f_ob;
        for (int32_t w = 0; w < u_words; ++w) {
            uint64_t bits = u_vec[w];
            while (bits != 0ULL) {
                int32_t b = ctz64(bits);
                int32_t k = (w << 6) + b;
                if (k < rank) {
                    int32_t ei = sc.piv_col[static_cast<size_t>(k)];
                    en += prior_llr[ei];
                    ob ^= obs_mask[ei];
                }
                bits &= (bits - 1ULL);
            }
        }
        if (en < best_e) {
            best_e = en;
            best_o = ob;
        }
    };

    float best_e = 1e30f;
    uint64_t best_o = 0ULL;
    eval_candidate(u, base_free_en, base_free_ob, best_e, best_o);

    // Precompute free-column representations in pivot coordinates for OSD-CS sweep.
    if (cs_cap > 0 && n_free > 0 && cs_max_weight >= 1) {
        uint64_t* tmp_u = sc.tmp_u.data();
        for (int32_t fi = 0; fi < n_free; ++fi) {
            int32_t ei = sc.free_cols[static_cast<size_t>(fi)];
            // Flipping free bit ei toggles prior_llr[ei] (+/- depending on base bit)
            float delta_e = sc.free_base_bit[static_cast<size_t>(ei)] ? -prior_llr[ei] : prior_llr[ei];
            sc.free_e_delta[static_cast<size_t>(fi)] = delta_e;
            sc.free_o[static_cast<size_t>(fi)] = obs_mask[ei];
            const uint64_t* col = H_cols_bp + static_cast<size_t>(ei) * static_cast<size_t>(n_words);
            std::memcpy(h, col, static_cast<size_t>(n_words) * sizeof(uint64_t));
            uint64_t* fu = sc.free_u.data() + static_cast<size_t>(fi) * static_cast<size_t>(u_words);
            std::fill_n(fu, u_words, 0ULL);

            bool span_ok = true;
            for (int32_t w = 0; w < n_words; ++w) {
                uint64_t val = h[w];
                while (val != 0ULL) {
                    int32_t b = ctz64(val);
                    int32_t r = (w << 6) + b;
                    int32_t pk = sc.piv_idx[static_cast<size_t>(r)];
                    if (pk < 0) {
                        span_ok = false;
                        break;
                    }
                    const uint64_t* ep =
                        sc.e_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(n_words);
                    const uint64_t* up =
                        sc.u_vec.data() + static_cast<size_t>(pk) * static_cast<size_t>(u_words);
                    int32_t wh = sc.piv_w_hi[static_cast<size_t>(pk)];
                    for (int32_t ww = w; ww <= wh; ++ww) h[ww] ^= ep[ww];
                    for (int32_t ww = 0; ww < u_words; ++ww) fu[ww] ^= up[ww];
                    val = h[w];
                }
                if (!span_ok) break;
            }
            sc.free_ok[static_cast<size_t>(fi)] = span_ok ? 1 : 0;
            if (!span_ok) continue;

            // Weight-1 sweep
            for (int32_t w = 0; w < u_words; ++w) tmp_u[w] = u[w] ^ fu[w];
            eval_candidate(tmp_u, base_free_en + delta_e, base_free_ob ^ sc.free_o[static_cast<size_t>(fi)], best_e, best_o);
        }

        // Weight-2 sweep over top min(n_free, n2_cap)
        if (cs_max_weight >= 2) {
            int32_t n2 = std::min(n_free, n2_cap);
            for (int32_t f1 = 0; f1 < n2; ++f1) {
                if (!sc.free_ok[static_cast<size_t>(f1)]) continue;
                const uint64_t* fu1 = sc.free_u.data() + static_cast<size_t>(f1) * static_cast<size_t>(u_words);
                float e1 = base_free_en + sc.free_e_delta[static_cast<size_t>(f1)];
                uint64_t o1 = base_free_ob ^ sc.free_o[static_cast<size_t>(f1)];
                for (int32_t f2 = f1 + 1; f2 < n2; ++f2) {
                    if (!sc.free_ok[static_cast<size_t>(f2)]) continue;
                    const uint64_t* fu2 = sc.free_u.data() + static_cast<size_t>(f2) * static_cast<size_t>(u_words);
                    for (int32_t w = 0; w < u_words; ++w) tmp_u[w] = u[w] ^ fu1[w] ^ fu2[w];
                    eval_candidate(
                        tmp_u,
                        e1 + sc.free_e_delta[static_cast<size_t>(f2)],
                        o1 ^ sc.free_o[static_cast<size_t>(f2)],
                        best_e,
                        best_o
                    );
                }
            }
        }

        // Weight-3 sweep over top min(n_free, n3_cap)
        if (cs_max_weight >= 3) {
            int32_t n3 = std::min(n_free, n3_cap);
            for (int32_t f1 = 0; f1 < n3; ++f1) {
                if (!sc.free_ok[static_cast<size_t>(f1)]) continue;
                const uint64_t* fu1 = sc.free_u.data() + static_cast<size_t>(f1) * static_cast<size_t>(u_words);
                float e1 = base_free_en + sc.free_e_delta[static_cast<size_t>(f1)];
                uint64_t o1 = base_free_ob ^ sc.free_o[static_cast<size_t>(f1)];
                for (int32_t f2 = f1 + 1; f2 < n3; ++f2) {
                    if (!sc.free_ok[static_cast<size_t>(f2)]) continue;
                    const uint64_t* fu2 = sc.free_u.data() + static_cast<size_t>(f2) * static_cast<size_t>(u_words);
                    float e12 = e1 + sc.free_e_delta[static_cast<size_t>(f2)];
                    uint64_t o12 = o1 ^ sc.free_o[static_cast<size_t>(f2)];
                    for (int32_t f3 = f2 + 1; f3 < n3; ++f3) {
                        if (!sc.free_ok[static_cast<size_t>(f3)]) continue;
                        const uint64_t* fu3 = sc.free_u.data() + static_cast<size_t>(f3) * static_cast<size_t>(u_words);
                        for (int32_t w = 0; w < u_words; ++w) tmp_u[w] = u[w] ^ fu1[w] ^ fu2[w] ^ fu3[w];
                        eval_candidate(
                            tmp_u,
                            e12 + sc.free_e_delta[static_cast<size_t>(f3)],
                            o12 ^ sc.free_o[static_cast<size_t>(f3)],
                            best_e,
                            best_o
                        );
                    }
                }
            }
        }

        // Weight-4 sweep over top min(n_free, n4_cap)
        if (cs_max_weight >= 4) {
            int32_t n4 = std::min(n_free, n4_cap);
            for (int32_t f1 = 0; f1 < n4; ++f1) {
                if (!sc.free_ok[static_cast<size_t>(f1)]) continue;
                const uint64_t* fu1 = sc.free_u.data() + static_cast<size_t>(f1) * static_cast<size_t>(u_words);
                float e1 = base_free_en + sc.free_e_delta[static_cast<size_t>(f1)];
                uint64_t o1 = base_free_ob ^ sc.free_o[static_cast<size_t>(f1)];
                for (int32_t f2 = f1 + 1; f2 < n4; ++f2) {
                    if (!sc.free_ok[static_cast<size_t>(f2)]) continue;
                    const uint64_t* fu2 = sc.free_u.data() + static_cast<size_t>(f2) * static_cast<size_t>(u_words);
                    float e12 = e1 + sc.free_e_delta[static_cast<size_t>(f2)];
                    uint64_t o12 = o1 ^ sc.free_o[static_cast<size_t>(f2)];
                    for (int32_t f3 = f2 + 1; f3 < n4; ++f3) {
                        if (!sc.free_ok[static_cast<size_t>(f3)]) continue;
                        const uint64_t* fu3 = sc.free_u.data() + static_cast<size_t>(f3) * static_cast<size_t>(u_words);
                        float e123 = e12 + sc.free_e_delta[static_cast<size_t>(f3)];
                        uint64_t o123 = o12 ^ sc.free_o[static_cast<size_t>(f3)];
                        for (int32_t f4 = f3 + 1; f4 < n4; ++f4) {
                            if (!sc.free_ok[static_cast<size_t>(f4)]) continue;
                            const uint64_t* fu4 = sc.free_u.data() + static_cast<size_t>(f4) * static_cast<size_t>(u_words);
                            for (int32_t w = 0; w < u_words; ++w) {
                                tmp_u[w] = u[w] ^ fu1[w] ^ fu2[w] ^ fu3[w] ^ fu4[w];
                            }
                            eval_candidate(
                                tmp_u,
                                e123 + sc.free_e_delta[static_cast<size_t>(f4)],
                                o123 ^ sc.free_o[static_cast<size_t>(f4)],
                                best_e,
                                best_o
                            );
                        }
                    }
                }
            }
        }
    }

    out_obs = best_o;
    out_energy = best_e;
    return true;
}

// v1.3 scratch buffers for exact sparse memory-BP variable queue.
struct MemQueueScratch {
    std::vector<int32_t> q_cur;
    std::vector<int32_t> q_next;
    std::vector<uint32_t> v_epoch;
    std::vector<uint32_t> v_next_epoch;
    uint32_t cur_ep = 1U;
    uint32_t next_ep = 1U;

    void init(int32_t n_err) {
        q_cur.reserve(static_cast<size_t>(n_err));
        q_next.reserve(static_cast<size_t>(n_err));
        v_epoch.assign(static_cast<size_t>(n_err), 0U);
        v_next_epoch.assign(static_cast<size_t>(n_err), 0U);
        cur_ep = 1U;
        next_ep = 1U;
    }

    inline uint32_t bump_cur() {
        uint32_t ep = ++cur_ep;
        if (ep == 0U) {
            std::fill(v_epoch.begin(), v_epoch.end(), 0U);
            ep = ++cur_ep;
        }
        return ep;
    }

    inline uint32_t bump_next() {
        uint32_t ep = ++next_ep;
        if (ep == 0U) {
            std::fill(v_next_epoch.begin(), v_next_epoch.end(), 0U);
            ep = ++next_ep;
        }
        return ep;
    }

    inline void push_cur(int32_t v, uint32_t ep) {
        if (v_epoch[static_cast<size_t>(v)] != ep) {
            v_epoch[static_cast<size_t>(v)] = ep;
            q_cur.push_back(v);
        }
    }

    inline void push_next(int32_t v, uint32_t ep) {
        if (v_next_epoch[static_cast<size_t>(v)] != ep) {
            v_next_epoch[static_cast<size_t>(v)] = ep;
            q_next.push_back(v);
        }
    }
};

// Exact v1.3 dirty-bit per-iteration disordered memory Relay-BP leg:
//   - branchless integer parity accumulation & std::fabs min-1/min-2 sweep
//   - 8-byte word-skipping finish_solution()
//   - exact sparse dirty-variable queue for in-iteration memory update
//     (mathematically identical to scanning all n_err variables every iter)
inline bool dirty_memory_relay_leg_v13(
    const uint8_t* syn,
    const ReorderedGraph& g,
    const float* init_eff_prior,
    const float* gamma_vec,
    bool use_in_iter_mem,
    int32_t max_iters,
    float scale,
    float damping,
    float llr_clip,
    float dirty_eps,
    const int32_t* check_order,
    RelayScratch& sc,
    MemQueueScratch& mq,
    uint64_t& out_ob,
    float& out_en
) {
    const int32_t n_det = g.n_det;
    const int32_t n_err = g.n_err;
    const int32_t K = g.K;
    const int32_t* c_ptr = g.c_ptr;
    const int32_t* ce_v = g.ce_v.data();
    const int32_t* v_cptr = g.v_cptr;
    const int32_t* v_checks = g.v_checks;
    const float* prior_llr = g.prior_llr;
    const uint64_t* obs_mask = g.obs_mask;

    float* c2v = sc.c2v.data();
    float* tot_llr = sc.tot_llr.data();
    float* eff_prior = sc.eff_prior.data();
    uint8_t* hard = sc.hard.data();
    uint8_t* syn_res = sc.syn_res.data();
    uint8_t* dirty = sc.dirty.data();
    uint8_t* next_dirty = sc.next_dirty.data();

    std::memset(c2v, 0, static_cast<size_t>(K) * sizeof(float));

    int32_t n_unsat = 0;
    for (int32_t c = 0; c < n_det; ++c) {
        uint8_t sv = syn[c];
        syn_res[c] = sv;
        n_unsat += sv;
        dirty[c] = 1;
        next_dirty[c] = 0;
    }

    uint32_t mem_ep = 0U;
    if (use_in_iter_mem && gamma_vec != nullptr) {
        mq.q_cur.clear();
        mem_ep = mq.bump_cur();
    }

    for (int32_t v = 0; v < n_err; ++v) {
        float ep = init_eff_prior[v];
        eff_prior[v] = ep;
        tot_llr[v] = ep;
        if (mem_ep != 0U) {
            float diff = ep - prior_llr[v];
            if (diff > 1e-6f || diff < -1e-6f) {
                mq.push_cur(v, mem_ep);
            }
        }
        if (ep < 0.0f) {
            hard[v] = 1;
            int32_t vs = v_cptr[v];
            int32_t ve = v_cptr[v + 1];
            for (int32_t q = vs; q < ve; ++q) {
                int32_t cc = v_checks[q];
                uint8_t prev = syn_res[cc];
                syn_res[cc] = prev ^ 1U;
                n_unsat += prev ? -1 : 1;
            }
        } else {
            hard[v] = 0;
        }
    }

    auto finish_solution = [&]() {
        float en = 0.0f;
        uint64_t ob = 0ULL;
        int32_t v = 0;
        while (v + 8 <= n_err) {
            uint64_t w;
            std::memcpy(&w, hard + v, 8);
            if (w != 0ULL) {
                for (int32_t k = 0; k < 8; ++k) {
                    if (hard[v + k]) {
                        en += prior_llr[v + k];
                        ob ^= obs_mask[v + k];
                    }
                }
            }
            v += 8;
        }
        for (; v < n_err; ++v) {
            if (hard[v]) {
                en += prior_llr[v];
                ob ^= obs_mask[v];
            }
        }
        out_ob = ob;
        out_en = en;
    };

    if (n_unsat == 0) {
        finish_solution();
        return true;
    }

    const float od_f = 1.0f - damping;
    const bool use_damp = (damping > 0.0f);
    const bool do_mem = (use_in_iter_mem && gamma_vec != nullptr);
    const bool unit_scale = (scale == 1.0f);
    float v2c_stack[256];

    for (int32_t it = 0; it < max_iters; ++it) {
        bool any_dirty = false;
        const bool damp_now = use_damp && (it > 0);
        uint32_t next_mem_ep = 0U;
        if (do_mem) {
            mq.q_next.clear();
            next_mem_ep = mq.bump_next();
        }

        for (int32_t oi = 0; oi < n_det; ++oi) {
            int32_t c = check_order[oi];
            if (!dirty[c]) continue;
            int32_t s = c_ptr[c];
            int32_t deg = c_ptr[c + 1] - s;
            if (deg == 0) continue;

            float* v2c = v2c_stack;
            if (deg > 256) {
                if (static_cast<int32_t>(sc.v2c_heap.size()) < deg) {
                    sc.v2c_heap.resize(static_cast<size_t>(deg));
                }
                v2c = sc.v2c_heap.data();
            }

            const int32_t* ce_s = ce_v + s;
            float* c2v_s = c2v + s;

            uint32_t par = syn[c] ? 1U : 0U;
            float min1 = 1e30f;
            float min2 = 1e30f;
            int32_t idx1 = 0;
            for (int32_t j = 0; j < deg; ++j) {
                float val = tot_llr[ce_s[j]] - c2v_s[j];
                v2c[j] = val;
                par ^= (val < 0.0f) ? 1U : 0U;
                float av = std::fabs(val);
                if (av < min1) {
                    min2 = min1;
                    min1 = av;
                    idx1 = j;
                } else if (av < min2) {
                    min2 = av;
                }
            }

            const float s_min1 = unit_scale ? min1 : (scale * min1);
            const float s_min2 = unit_scale ? min2 : (scale * min2);
            const float c_min1 = (s_min1 > llr_clip) ? llr_clip : s_min1;
            const float c_min2 = (s_min2 > llr_clip) ? llr_clip : s_min2;

            for (int32_t j = 0; j < deg; ++j) {
                float val = v2c[j];
                uint32_t edge_neg = par ^ ((val < 0.0f) ? 1U : 0U);
                float mag = (j == idx1) ? c_min2 : c_min1;
                float nm = edge_neg ? -mag : mag;
                float old_c = c2v_s[j];
                if (damp_now) {
                    nm = damping * old_c + od_f * nm;
                }
                float delta = nm - old_c;
                if (delta > dirty_eps || delta < -dirty_eps) {
                    int32_t v = ce_s[j];
                    c2v_s[j] = nm;
                    float new_t = tot_llr[v] + delta;
                    tot_llr[v] = new_t;
                    if (do_mem) {
                        mq.push_cur(v, mem_ep);
                    }
                    uint8_t new_h = (new_t < 0.0f) ? 1U : 0U;
                    int32_t vs = v_cptr[v];
                    int32_t ve = v_cptr[v + 1];
                    if (new_h != hard[v]) {
                        hard[v] = new_h;
                        for (int32_t q = vs; q < ve; ++q) {
                            int32_t cc = v_checks[q];
                            uint8_t prev = syn_res[cc];
                            syn_res[cc] = prev ^ 1U;
                            n_unsat += prev ? -1 : 1;
                            next_dirty[cc] = 1;
                        }
                    } else {
                        for (int32_t q = vs; q < ve; ++q) {
                            next_dirty[v_checks[q]] = 1;
                        }
                    }
                    any_dirty = true;
                }
            }
            if (n_unsat == 0) {
                finish_solution();
                return true;
            }
        }

        // Exact sparse per-iteration disordered memory-BP update (arXiv:2506.01779).
        if (do_mem) {
            const size_t qn = mq.q_cur.size();
            for (size_t qi = 0; qi < qn; ++qi) {
                int32_t v = mq.q_cur[qi];
                float gv = gamma_vec[v];
                if (gv == 0.0f) continue;
                float m_prev = tot_llr[v];
                if (m_prev > llr_clip) m_prev = llr_clip;
                else if (m_prev < -llr_clip) m_prev = -llr_clip;
                float new_ep = (1.0f - gv) * prior_llr[v] + gv * m_prev;
                if (new_ep > llr_clip) new_ep = llr_clip;
                else if (new_ep < -llr_clip) new_ep = -llr_clip;
                float dep = new_ep - eff_prior[v];
                if (dep > dirty_eps || dep < -dirty_eps) {
                    eff_prior[v] = new_ep;
                    float new_t = tot_llr[v] + dep;
                    tot_llr[v] = new_t;
                    mq.push_next(v, next_mem_ep);
                    uint8_t new_h = (new_t < 0.0f) ? 1U : 0U;
                    int32_t vs = v_cptr[v];
                    int32_t ve = v_cptr[v + 1];
                    if (new_h != hard[v]) {
                        hard[v] = new_h;
                        for (int32_t q = vs; q < ve; ++q) {
                            int32_t cc = v_checks[q];
                            uint8_t prev = syn_res[cc];
                            syn_res[cc] = prev ^ 1U;
                            n_unsat += prev ? -1 : 1;
                            next_dirty[cc] = 1;
                        }
                    } else {
                        for (int32_t q = vs; q < ve; ++q) {
                            next_dirty[v_checks[q]] = 1;
                        }
                    }
                    any_dirty = true;
                }
            }
            if (n_unsat == 0) {
                finish_solution();
                return true;
            }
            mq.q_cur.swap(mq.q_next);
            std::swap(mq.v_epoch, mq.v_next_epoch);
            std::swap(mq.cur_ep, mq.next_ep);
            mem_ep = next_mem_ep;
        }

        if (!any_dirty) break;
        std::swap(dirty, next_dirty);
        std::memset(next_dirty, 0, static_cast<size_t>(n_det));
    }

    out_ob = 0ULL;
    out_en = 1e30f;
    return false;
}

}  // namespace

extern "C" {

int32_t pinforge_abi_version(void) {
    return 110;
}

int32_t osd0_batch(
    int32_t n_shots,
    const uint8_t* dets,
    const float* soft_llrs,
    int32_t n_det,
    int32_t n_err,
    int32_t n_words,
    const uint64_t* H_cols_bp,
    const float* prior_llr,
    const uint64_t* obs_mask,
    int32_t max_rank,
    int32_t cs_order,
    int32_t n_threads,
    uint64_t* out_preds_mask,
    uint8_t* out_ok
) {
    if (n_shots <= 0 || n_det <= 0 || n_err <= 0 || dets == nullptr || H_cols_bp == nullptr) {
        return -1;
    }
    const int32_t nw = (n_words > 0) ? n_words : std::max(1, (n_det + 63) / 64);
    const int32_t rank_lim = (max_rank > 0 && max_rank <= n_det) ? max_rank : n_det;

    parallel_for_dynamic(n_shots, n_threads, [&](int32_t start, int32_t end) {
        OsdScratch sc;
        ensure_osd_scratch(sc, n_det, n_err, nw, rank_lim, cs_order);
        for (int32_t i = start; i < end; ++i) {
            const uint8_t* syn = dets + static_cast<size_t>(i) * static_cast<size_t>(n_det);
            if (is_trivial_syndrome(syn, n_det)) {
                out_preds_mask[i] = 0ULL;
                if (out_ok != nullptr) out_ok[i] = 1;
                continue;
            }
            const float* sl = (soft_llrs != nullptr)
                ? (soft_llrs + static_cast<size_t>(i) * static_cast<size_t>(n_err))
                : nullptr;
            uint64_t ob = 0ULL;
            float en = 1e30f;
            bool ok = solve_osd_cs_bitpacked(
                syn, n_det, n_err, nw, rank_lim, sl,
                prior_llr, obs_mask, H_cols_bp, cs_order, sc, ob, en
            );
            out_preds_mask[i] = ok ? ob : 0ULL;
            if (out_ok != nullptr) out_ok[i] = ok ? 1 : 0;
        }
    });
    return 0;
}

int32_t relay_bp_batch(
    int32_t n_shots,
    const uint8_t* dets,
    const uint64_t* fallback_mask,
    int32_t n_det,
    int32_t n_err,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const int32_t* c_ptr,
    const int32_t* c_idx,
    const int32_t* edge_v,
    const int32_t* v_cptr,
    const int32_t* v_checks,
    const uint64_t* H_cols_bp,
    int32_t n_words,
    int32_t max_rank,
    int32_t n_legs,
    int32_t leg0_iters,
    int32_t leg_iters,
    int32_t max_solutions,
    float scale,
    float damping,
    float gamma_low,
    float gamma_high,
    float energy_gate,
    float dirty_eps,
    float llr_clip,
    int32_t use_osd_fallback,
    int32_t osd_cs_order,
    const int32_t* base_order,
    uint64_t seed,
    int32_t n_threads,
    int32_t mode,
    uint64_t* out_preds_mask,
    uint8_t* out_conv
) {
    return run_relay_impl(
        n_shots, dets, fallback_mask, n_det, n_err, prior_llr, obs_mask,
        c_ptr, c_idx, edge_v, v_cptr, v_checks, H_cols_bp, n_words, max_rank,
        n_legs, leg0_iters, leg_iters, max_solutions, scale, damping,
        gamma_low, gamma_high, energy_gate, dirty_eps, llr_clip,
        use_osd_fallback, osd_cs_order, base_order, seed, n_threads, mode,
        out_preds_mask, out_conv
    );
}

int32_t hybrid_corr_fastpath(
    int32_t n_shots,
    const uint8_t* dets,
    const uint64_t* fallback_mask,
    int32_t n_det,
    int32_t n_err,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const int32_t* c_ptr,
    const int32_t* c_idx,
    const int32_t* edge_v,
    const int32_t* v_cptr,
    const int32_t* v_checks,
    const uint64_t* H_cols_bp,
    int32_t n_words,
    int32_t max_rank,
    int32_t fast_leg0_iters,
    int32_t n_legs,
    int32_t leg_iters,
    int32_t max_solutions,
    float scale,
    float damping,
    float gamma_low,
    float gamma_high,
    float energy_gate,
    float dirty_eps,
    float llr_clip,
    int32_t use_osd_fallback,
    int32_t osd_cs_order,
    const int32_t* base_order,
    uint64_t seed,
    int32_t n_threads,
    uint64_t* out_preds_mask,
    uint8_t* out_conv
) {
    // Mode 1: noiseless cavity-background wavefront Leg-0 with adaptive
    // syndrome-weight early exit; rare frustrated/high-energy shots fall
    // through to full multi-leg disordered-memory Relay-BP + OSD-CS / CorrMWPM.
    return run_relay_impl(
        n_shots, dets, fallback_mask, n_det, n_err, prior_llr, obs_mask,
        c_ptr, c_idx, edge_v, v_cptr, v_checks, H_cols_bp, n_words, max_rank,
        n_legs, fast_leg0_iters, leg_iters, max_solutions, scale, damping,
        gamma_low, gamma_high, energy_gate, dirty_eps, llr_clip,
        use_osd_fallback, osd_cs_order, base_order, seed, n_threads, 1,
        out_preds_mask, out_conv
    );
}

int32_t naive_bp_batch(
    int32_t n_shots,
    const uint8_t* dets,
    int32_t n_det,
    int32_t n_err,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const int32_t* c_ptr,
    const int32_t* c_idx,
    const int32_t* v_ptr,
    const int32_t* v_idx,
    const int32_t* edge_v,
    int32_t iters,
    float llr_clip,
    int32_t n_threads,
    uint64_t* out_preds_mask,
    uint8_t* out_conv
) {
    if (n_shots <= 0 || n_det <= 0 || n_err <= 0) return -1;
    const int32_t K = (n_det > 0) ? c_ptr[n_det] : 0;

    parallel_for_dynamic(n_shots, n_threads, [&](int32_t start, int32_t end) {
        std::vector<float> v2c(static_cast<size_t>(K));
        std::vector<float> c2v(static_cast<size_t>(K));
        std::vector<float> tot_llr(static_cast<size_t>(n_err));
        std::vector<uint8_t> hard(static_cast<size_t>(n_err));

        for (int32_t i = start; i < end; ++i) {
            const uint8_t* syn = dets + static_cast<size_t>(i) * static_cast<size_t>(n_det);
            if (is_trivial_syndrome(syn, n_det)) {
                out_preds_mask[i] = 0ULL;
                out_conv[i] = 1;
                continue;
            }
            for (int32_t k = 0; k < K; ++k) {
                v2c[static_cast<size_t>(k)] = prior_llr[edge_v[k]];
                c2v[static_cast<size_t>(k)] = 0.0f;
            }
            std::memcpy(tot_llr.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
            std::memset(hard.data(), 0, static_cast<size_t>(n_err));

            bool conv = false;
            for (int32_t it = 0; it < iters; ++it) {
                // Undamped flooding min-sum (scale=1.0, damping=0.0)
                for (int32_t c = 0; c < n_det; ++c) {
                    int32_t s = c_ptr[c];
                    int32_t e = c_ptr[c + 1];
                    if (e == s) continue;
                    float sgn = syn[c] ? -1.0f : 1.0f;
                    float min1 = 1e30f;
                    float min2 = 1e30f;
                    int32_t idx1 = -1;
                    for (int32_t p = s; p < e; ++p) {
                        float val = v2c[static_cast<size_t>(c_idx[p])];
                        float av;
                        if (val < 0.0f) {
                            sgn = -sgn;
                            av = -val;
                        } else {
                            av = val;
                        }
                        if (av < min1) {
                            min2 = min1;
                            min1 = av;
                            idx1 = p;
                        } else if (av < min2) {
                            min2 = av;
                        }
                    }
                    for (int32_t p = s; p < e; ++p) {
                        int32_t ek = c_idx[p];
                        float val = v2c[static_cast<size_t>(ek)];
                        float msgn = (val < 0.0f) ? -sgn : sgn;
                        float mag = (p == idx1) ? min2 : min1;
                        float nm = msgn * mag;
                        if (nm > llr_clip) nm = llr_clip;
                        else if (nm < -llr_clip) nm = -llr_clip;
                        c2v[static_cast<size_t>(ek)] = nm;
                    }
                }

                for (int32_t v = 0; v < n_err; ++v) {
                    float acc = prior_llr[v];
                    int32_t vs = v_ptr[v];
                    int32_t ve = v_ptr[v + 1];
                    for (int32_t q = vs; q < ve; ++q) {
                        acc += c2v[static_cast<size_t>(v_idx[q])];
                    }
                    tot_llr[static_cast<size_t>(v)] = acc;
                    hard[static_cast<size_t>(v)] = (acc < 0.0f) ? 1 : 0;
                    for (int32_t q = vs; q < ve; ++q) {
                        int32_t ek = v_idx[q];
                        float nv = acc - c2v[static_cast<size_t>(ek)];
                        if (nv > llr_clip) nv = llr_clip;
                        else if (nv < -llr_clip) nv = -llr_clip;
                        v2c[static_cast<size_t>(ek)] = nv;
                    }
                }

                bool ok = true;
                for (int32_t c = 0; c < n_det; ++c) {
                    uint8_t par = syn[c];
                    int32_t s = c_ptr[c];
                    int32_t e = c_ptr[c + 1];
                    for (int32_t p = s; p < e; ++p) {
                        par ^= hard[static_cast<size_t>(edge_v[c_idx[p]])];
                    }
                    if (par != 0) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    conv = true;
                    break;
                }
            }

            uint64_t ob = 0ULL;
            for (int32_t v = 0; v < n_err; ++v) {
                if (hard[static_cast<size_t>(v)]) {
                    ob ^= obs_mask[v];
                }
            }
            out_preds_mask[i] = ob;
            out_conv[i] = conv ? 1 : 0;
        }
    });
    return 0;
}

int32_t relay_bp_ensemble_osd_batch(
    int32_t n_shots,
    const uint8_t* dets,
    const uint64_t* fallback_mask,
    int32_t n_det,
    int32_t n_err,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const int32_t* c_ptr,
    const int32_t* c_idx,
    const int32_t* edge_v,
    const int32_t* v_cptr,
    const int32_t* v_checks,
    const uint64_t* H_cols_bp,
    int32_t n_words,
    int32_t max_rank,
    int32_t n_legs,
    int32_t leg0_iters,
    int32_t leg_iters,
    int32_t max_solutions,
    float scale,
    float damping,
    float gamma0,
    float gamma_low,
    float gamma_high,
    int32_t in_iter_mem,
    float energy_gate,
    float dirty_eps,
    float llr_clip,
    int32_t use_osd_fallback,
    int32_t osd_cs_order,
    int32_t osd_cs_max_weight,
    int32_t osd_rank_mode,
    int32_t use_sparse_leg0,
    const int32_t* base_order,
    uint64_t seed,
    int32_t n_threads,
    uint64_t* out_preds_mask,
    uint8_t* out_status,
    int64_t* out_stats
) {
    if (n_shots <= 0 || n_det <= 0 || n_err <= 0 || dets == nullptr) return -1;
    if (use_osd_fallback && H_cols_bp == nullptr) return -2;

    ReorderedGraph g = build_reordered_graph(
        n_det, n_err, c_ptr, c_idx, edge_v, v_cptr, v_checks,
        prior_llr, obs_mask, base_order, scale, llr_clip, false
    );
    const float g_span = gamma_high - gamma_low;
    const int32_t rank_lim = (max_rank > 0 && max_rank <= n_det) ? max_rank : n_det;
    const int32_t nw = (n_words > 0) ? n_words : std::max(1, (n_det + 63) / 64);

    std::atomic<int64_t> st_trivial{0};
    std::atomic<int64_t> st_leg0{0};
    std::atomic<int64_t> st_relay{0};
    std::atomic<int64_t> st_osd_called{0};
    std::atomic<int64_t> st_osd_solved{0};
    std::atomic<int64_t> st_legs_total{0};

    parallel_for_dynamic(n_shots, n_threads, [&](int32_t start, int32_t end) {
        RelayScratch sc;
        init_relay_scratch(sc, n_det, n_err, g.K);
        std::vector<float> gamma_vec(static_cast<size_t>(n_err), 0.0f);
        std::vector<float> init_ep(static_cast<size_t>(n_err), 0.0f);
        std::vector<float> ens_sum(static_cast<size_t>(n_err), 0.0f);
        std::vector<float> ens_avg(static_cast<size_t>(n_err), 0.0f);
        OsdV12Scratch osd_sc;

        int64_t loc_trivial = 0;
        int64_t loc_leg0 = 0;
        int64_t loc_relay = 0;
        int64_t loc_osd_called = 0;
        int64_t loc_osd_solved = 0;
        int64_t loc_legs_total = 0;

        for (int32_t i = start; i < end; ++i) {
            const uint8_t* syn = dets + static_cast<size_t>(i) * static_cast<size_t>(n_det);
            if (is_trivial_syndrome(syn, n_det)) {
                out_preds_mask[i] = 0ULL;
                out_status[i] = 1;
                ++loc_trivial;
                continue;
            }

            uint64_t best_ob = 0ULL;
            float best_en = 1e30f;
            int32_t n_sols = 0;
            bool conv0 = false;
            uint64_t ob0 = 0ULL;
            float en0 = 1e30f;
            uint32_t leg0_te = 0U;
            ++loc_legs_total;

            if (use_sparse_leg0 && gamma0 == 0.0f) {
                conv0 = dirty_relay_leg_sparse(
                    syn, g, leg0_iters, scale, damping, llr_clip, dirty_eps, sc, ob0, en0, leg0_te
                );
                if (conv0) {
                    if (max_solutions <= 1 || en0 <= energy_gate) {
                        out_preds_mask[i] = ob0;
                        out_status[i] = 1;
                        ++loc_leg0;
                        continue;
                    }
                    best_en = en0;
                    best_ob = ob0;
                    n_sols = 1;
                }
            } else {
                std::memcpy(sc.order.data(), g.base_order.data(), static_cast<size_t>(n_det) * sizeof(int32_t));
                if (gamma0 != 0.0f && in_iter_mem) {
                    std::fill(gamma_vec.begin(), gamma_vec.end(), gamma0);
                }
                conv0 = dirty_memory_relay_leg(
                    syn, g, prior_llr,
                    (gamma0 != 0.0f && in_iter_mem) ? gamma_vec.data() : nullptr,
                    (gamma0 != 0.0f && in_iter_mem),
                    leg0_iters, scale, damping, llr_clip, dirty_eps,
                    sc.order.data(), sc, ob0, en0
                );
                if (conv0) {
                    if (max_solutions <= 1 || en0 <= energy_gate) {
                        out_preds_mask[i] = ob0;
                        out_status[i] = 1;
                        ++loc_leg0;
                        continue;
                    }
                    best_en = en0;
                    best_ob = ob0;
                    n_sols = 1;
                }
            }

            // Initialize relay memory and ensemble LLR accumulator from Leg-0 posterior.
            std::memcpy(sc.order.data(), g.base_order.data(), static_cast<size_t>(n_det) * sizeof(int32_t));
            int32_t ens_count = 0;
            if (use_sparse_leg0 && gamma0 == 0.0f) {
                std::memcpy(sc.prev_margin.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
                std::memcpy(ens_sum.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
                for (int32_t v : sc.touched_v) {
                    float m = sc.tot_llr[static_cast<size_t>(v)];
                    if (m > llr_clip) m = llr_clip;
                    else if (m < -llr_clip) m = -llr_clip;
                    sc.prev_margin[static_cast<size_t>(v)] = m;
                    ens_sum[static_cast<size_t>(v)] = m;
                }
                (void)leg0_te;
                ens_count = 1;
            } else {
                for (int32_t v = 0; v < n_err; ++v) {
                    float m = sc.tot_llr[static_cast<size_t>(v)];
                    if (m > llr_clip) m = llr_clip;
                    else if (m < -llr_clip) m = -llr_clip;
                    sc.prev_margin[static_cast<size_t>(v)] = m;
                    ens_sum[static_cast<size_t>(v)] = m;
                }
                ens_count = 1;
            }

            // Multi-leg disordered-memory Relay-BP ensemble.
            uint64_t rng_state = seed ^ (static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ULL);
            for (int32_t leg = 1; leg < n_legs; ++leg) {
                for (int32_t v = 0; v < n_err; ++v) {
                    rng_state += 0x9E3779B97F4A7C15ULL;
                    float gm = gamma_low + g_span * hash_rand_f32(rng_state);
                    gamma_vec[static_cast<size_t>(v)] = gm;
                    float ep = (1.0f - gm) * prior_llr[v] + gm * sc.prev_margin[static_cast<size_t>(v)];
                    if (ep > llr_clip) ep = llr_clip;
                    else if (ep < -llr_clip) ep = -llr_clip;
                    init_ep[static_cast<size_t>(v)] = ep;
                }
                for (int32_t idx = n_det - 1; idx > 0; --idx) {
                    rng_state += 0x9E3779B97F4A7C15ULL;
                    int32_t j = static_cast<int32_t>(hash_rand_f32(rng_state) * static_cast<float>(idx + 1));
                    if (j > idx) j = idx;
                    std::swap(sc.order[static_cast<size_t>(idx)], sc.order[static_cast<size_t>(j)]);
                }

                uint64_t ob_l = 0ULL;
                float en_l = 1e30f;
                ++loc_legs_total;
                bool conv_l = dirty_memory_relay_leg(
                    syn, g, init_ep.data(),
                    in_iter_mem ? gamma_vec.data() : nullptr,
                    (in_iter_mem != 0),
                    leg_iters, scale, damping, llr_clip, dirty_eps,
                    sc.order.data(), sc, ob_l, en_l
                );
                if (conv_l) {
                    ++n_sols;
                    if (en_l < best_en) {
                        best_en = en_l;
                        best_ob = ob_l;
                    }
                    if (n_sols >= max_solutions) break;
                } else {
                    for (int32_t v = 0; v < n_err; ++v) {
                        float m = sc.tot_llr[static_cast<size_t>(v)];
                        if (m > llr_clip) m = llr_clip;
                        else if (m < -llr_clip) m = -llr_clip;
                        sc.prev_margin[static_cast<size_t>(v)] =
                            0.5f * sc.prev_margin[static_cast<size_t>(v)] + 0.5f * m;
                        ens_sum[static_cast<size_t>(v)] += m;
                    }
                    ++ens_count;
                }
                if (conv0 && leg >= 6) break;
            }

            if (n_sols > 0) {
                out_preds_mask[i] = best_ob;
                out_status[i] = 1;
                if (conv0) ++loc_leg0;
                else ++loc_relay;
            } else if (use_osd_fallback) {
                ++loc_osd_called;
                const float inv_c = 1.0f / static_cast<float>(std::max(1, ens_count));
                for (int32_t v = 0; v < n_err; ++v) {
                    ens_avg[static_cast<size_t>(v)] = ens_sum[static_cast<size_t>(v)] * inv_c;
                }
                uint64_t ob_osd = 0ULL;
                float en_osd = 1e30f;
                bool ok = solve_osd_cs_v12(
                    syn, n_det, n_err, nw, rank_lim, ens_avg.data(),
                    prior_llr, obs_mask, H_cols_bp,
                    osd_cs_order, osd_cs_max_weight, osd_rank_mode,
                    osd_sc, ob_osd, en_osd
                );
                if (ok) {
                    out_preds_mask[i] = ob_osd;
                    out_status[i] = 2;
                    ++loc_osd_solved;
                } else {
                    out_preds_mask[i] = (fallback_mask != nullptr) ? fallback_mask[i] : 0ULL;
                    out_status[i] = 0;
                }
            } else {
                out_preds_mask[i] = (fallback_mask != nullptr) ? fallback_mask[i] : 0ULL;
                out_status[i] = 0;
            }
        }

        st_trivial.fetch_add(loc_trivial, std::memory_order_relaxed);
        st_leg0.fetch_add(loc_leg0, std::memory_order_relaxed);
        st_relay.fetch_add(loc_relay, std::memory_order_relaxed);
        st_osd_called.fetch_add(loc_osd_called, std::memory_order_relaxed);
        st_osd_solved.fetch_add(loc_osd_solved, std::memory_order_relaxed);
        st_legs_total.fetch_add(loc_legs_total, std::memory_order_relaxed);
    });

    if (out_stats != nullptr) {
        out_stats[0] = st_trivial.load(std::memory_order_relaxed);
        out_stats[1] = st_leg0.load(std::memory_order_relaxed);
        out_stats[2] = st_relay.load(std::memory_order_relaxed);
        out_stats[3] = st_osd_called.load(std::memory_order_relaxed);
        out_stats[4] = st_osd_solved.load(std::memory_order_relaxed);
        out_stats[5] = st_legs_total.load(std::memory_order_relaxed);
    }
    return 0;
}

int32_t relay_bp_ensemble_osd_v13_batch(
    int32_t n_shots,
    const uint8_t* dets,
    const uint64_t* fallback_mask,
    int32_t n_det,
    int32_t n_err,
    const float* prior_llr,
    const uint64_t* obs_mask,
    const int32_t* c_ptr,
    const int32_t* c_idx,
    const int32_t* edge_v,
    const int32_t* v_cptr,
    const int32_t* v_checks,
    const uint64_t* H_cols_bp,
    int32_t n_words,
    int32_t max_rank,
    int32_t n_legs,
    int32_t leg0_iters,
    int32_t leg_iters,
    int32_t max_solutions,
    float scale,
    float damping,
    float gamma0,
    float gamma_low,
    float gamma_high,
    int32_t in_iter_mem,
    float energy_gate,
    float dirty_eps,
    float llr_clip,
    int32_t use_osd_fallback,
    int32_t osd_cs_order,
    int32_t osd_cs_max_weight,
    int32_t osd_rank_mode,
    int32_t use_sparse_leg0,
    int32_t low_wt_thresh,
    int32_t conv0_extra_legs,
    const int32_t* base_order,
    uint64_t seed,
    int32_t n_threads,
    uint64_t* out_preds_mask,
    uint8_t* out_status,
    int64_t* out_stats
) {
    if (n_shots <= 0 || n_det <= 0 || n_err <= 0 || dets == nullptr) return -1;
    if (use_osd_fallback && H_cols_bp == nullptr) return -2;

    ReorderedGraph g = build_reordered_graph(
        n_det, n_err, c_ptr, c_idx, edge_v, v_cptr, v_checks,
        prior_llr, obs_mask, base_order, scale, llr_clip, false
    );
    const float g_span = gamma_high - gamma_low;
    const int32_t rank_lim = (max_rank > 0 && max_rank <= n_det) ? max_rank : n_det;
    const int32_t nw = (n_words > 0) ? n_words : std::max(1, (n_det + 63) / 64);
    const int32_t n2_cap = (osd_cs_order >= 32) ? 32 : 20;
    const int32_t n3_cap = (osd_cs_order >= 32) ? 12 : 10;
    const int32_t n4_cap = (osd_cs_order >= 32) ? 9 : 8;
    const int32_t extra_lim = (conv0_extra_legs < 0) ? n_legs : conv0_extra_legs;

    std::atomic<int64_t> st_trivial{0};
    std::atomic<int64_t> st_leg0{0};
    std::atomic<int64_t> st_relay{0};
    std::atomic<int64_t> st_osd_called{0};
    std::atomic<int64_t> st_osd_solved{0};
    std::atomic<int64_t> st_legs_total{0};
    std::atomic<int64_t> st_fast_exits{0};

    parallel_for_dynamic(n_shots, n_threads, [&](int32_t start, int32_t end) {
        RelayScratch sc;
        init_relay_scratch(sc, n_det, n_err, g.K);
        MemQueueScratch mq;
        mq.init(n_err);
        std::vector<float> gamma_vec(static_cast<size_t>(n_err), 0.0f);
        std::vector<float> init_ep(static_cast<size_t>(n_err), 0.0f);
        std::vector<float> ens_sum(static_cast<size_t>(n_err), 0.0f);
        std::vector<float> ens_avg(static_cast<size_t>(n_err), 0.0f);
        OsdV12Scratch osd_sc;

        int64_t loc_trivial = 0;
        int64_t loc_leg0 = 0;
        int64_t loc_relay = 0;
        int64_t loc_osd_called = 0;
        int64_t loc_osd_solved = 0;
        int64_t loc_legs_total = 0;
        int64_t loc_fast_exits = 0;

        for (int32_t i = start; i < end; ++i) {
            const uint8_t* syn = dets + static_cast<size_t>(i) * static_cast<size_t>(n_det);
            if (is_trivial_syndrome(syn, n_det)) {
                out_preds_mask[i] = 0ULL;
                out_status[i] = 1;
                ++loc_trivial;
                continue;
            }

            const int32_t syn_wt = (low_wt_thresh > 0) ? count_syndrome_weight(syn, n_det) : (low_wt_thresh + 1);
            const bool is_low_wt = (low_wt_thresh > 0 && syn_wt <= low_wt_thresh);
            const int32_t eff_max_sols = is_low_wt ? 1 : max_solutions;

            uint64_t best_ob = 0ULL;
            float best_en = 1e30f;
            int32_t n_sols = 0;
            bool conv0 = false;
            uint64_t ob0 = 0ULL;
            float en0 = 1e30f;
            uint32_t leg0_te = 0U;
            ++loc_legs_total;

            const bool leg0_sparse = (use_sparse_leg0 != 0 && (gamma0 == 0.0f || is_low_wt));
            if (leg0_sparse) {
                conv0 = dirty_relay_leg_sparse(
                    syn, g, leg0_iters, scale, damping, llr_clip, dirty_eps, sc, ob0, en0, leg0_te
                );
                if (conv0) {
                    if (eff_max_sols <= 1 || en0 <= energy_gate) {
                        out_preds_mask[i] = ob0;
                        out_status[i] = 1;
                        ++loc_leg0;
                        if (is_low_wt) ++loc_fast_exits;
                        continue;
                    }
                    best_en = en0;
                    best_ob = ob0;
                    n_sols = 1;
                }
            } else {
                std::memcpy(sc.order.data(), g.base_order.data(), static_cast<size_t>(n_det) * sizeof(int32_t));
                const bool use_g0 = (gamma0 != 0.0f && in_iter_mem != 0);
                if (use_g0) {
                    std::fill(gamma_vec.begin(), gamma_vec.end(), gamma0);
                }
                conv0 = dirty_memory_relay_leg_v13(
                    syn, g, prior_llr,
                    use_g0 ? gamma_vec.data() : nullptr,
                    use_g0,
                    leg0_iters, scale, damping, llr_clip, dirty_eps,
                    sc.order.data(), sc, mq, ob0, en0
                );
                if (conv0) {
                    if (eff_max_sols <= 1 || en0 <= energy_gate) {
                        out_preds_mask[i] = ob0;
                        out_status[i] = 1;
                        ++loc_leg0;
                        if (is_low_wt) ++loc_fast_exits;
                        continue;
                    }
                    best_en = en0;
                    best_ob = ob0;
                    n_sols = 1;
                }
            }

            // Initialize relay memory and ensemble LLR accumulator from Leg-0 posterior.
            std::memcpy(sc.order.data(), g.base_order.data(), static_cast<size_t>(n_det) * sizeof(int32_t));
            int32_t ens_count = 1;
            if (leg0_sparse) {
                std::memcpy(sc.prev_margin.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
                std::memcpy(ens_sum.data(), prior_llr, static_cast<size_t>(n_err) * sizeof(float));
                for (int32_t v : sc.touched_v) {
                    float m = sc.tot_llr[static_cast<size_t>(v)];
                    if (m > llr_clip) m = llr_clip;
                    else if (m < -llr_clip) m = -llr_clip;
                    sc.prev_margin[static_cast<size_t>(v)] = m;
                    ens_sum[static_cast<size_t>(v)] = m;
                }
                (void)leg0_te;
            } else {
                for (int32_t v = 0; v < n_err; ++v) {
                    float m = sc.tot_llr[static_cast<size_t>(v)];
                    if (m > llr_clip) m = llr_clip;
                    else if (m < -llr_clip) m = -llr_clip;
                    sc.prev_margin[static_cast<size_t>(v)] = m;
                    ens_sum[static_cast<size_t>(v)] = m;
                }
            }

            // Multi-leg disordered-memory Relay-BP ensemble.
            uint64_t rng_state = seed ^ (static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ULL);
            for (int32_t leg = 1; leg < n_legs; ++leg) {
                for (int32_t v = 0; v < n_err; ++v) {
                    rng_state += 0x9E3779B97F4A7C15ULL;
                    float gm = gamma_low + g_span * hash_rand_f32(rng_state);
                    gamma_vec[static_cast<size_t>(v)] = gm;
                    float ep = (1.0f - gm) * prior_llr[v] + gm * sc.prev_margin[static_cast<size_t>(v)];
                    if (ep > llr_clip) ep = llr_clip;
                    else if (ep < -llr_clip) ep = -llr_clip;
                    init_ep[static_cast<size_t>(v)] = ep;
                }
                for (int32_t idx = n_det - 1; idx > 0; --idx) {
                    rng_state += 0x9E3779B97F4A7C15ULL;
                    int32_t j = static_cast<int32_t>(hash_rand_f32(rng_state) * static_cast<float>(idx + 1));
                    if (j > idx) j = idx;
                    std::swap(sc.order[static_cast<size_t>(idx)], sc.order[static_cast<size_t>(j)]);
                }

                uint64_t ob_l = 0ULL;
                float en_l = 1e30f;
                ++loc_legs_total;
                bool conv_l = dirty_memory_relay_leg_v13(
                    syn, g, init_ep.data(),
                    in_iter_mem ? gamma_vec.data() : nullptr,
                    (in_iter_mem != 0),
                    leg_iters, scale, damping, llr_clip, dirty_eps,
                    sc.order.data(), sc, mq, ob_l, en_l
                );
                if (conv_l) {
                    ++n_sols;
                    if (en_l < best_en) {
                        best_en = en_l;
                        best_ob = ob_l;
                    }
                    if (n_sols >= eff_max_sols) break;
                } else {
                    for (int32_t v = 0; v < n_err; ++v) {
                        float m = sc.tot_llr[static_cast<size_t>(v)];
                        if (m > llr_clip) m = llr_clip;
                        else if (m < -llr_clip) m = -llr_clip;
                        sc.prev_margin[static_cast<size_t>(v)] =
                            0.5f * sc.prev_margin[static_cast<size_t>(v)] + 0.5f * m;
                        ens_sum[static_cast<size_t>(v)] += m;
                    }
                    ++ens_count;
                }
                if (conv0 && leg >= extra_lim) break;
            }

            if (n_sols > 0) {
                out_preds_mask[i] = best_ob;
                out_status[i] = 1;
                if (conv0) ++loc_leg0;
                else ++loc_relay;
            } else if (use_osd_fallback) {
                ++loc_osd_called;
                const float inv_c = 1.0f / static_cast<float>(std::max(1, ens_count));
                for (int32_t v = 0; v < n_err; ++v) {
                    ens_avg[static_cast<size_t>(v)] = ens_sum[static_cast<size_t>(v)] * inv_c;
                }
                uint64_t ob_osd = 0ULL;
                float en_osd = 1e30f;
                bool ok = solve_osd_cs_v12(
                    syn, n_det, n_err, nw, rank_lim, ens_avg.data(),
                    prior_llr, obs_mask, H_cols_bp,
                    osd_cs_order, osd_cs_max_weight, osd_rank_mode,
                    osd_sc, ob_osd, en_osd, n2_cap, n3_cap, n4_cap
                );
                if (ok) {
                    out_preds_mask[i] = ob_osd;
                    out_status[i] = 2;
                    ++loc_osd_solved;
                } else {
                    out_preds_mask[i] = (fallback_mask != nullptr) ? fallback_mask[i] : 0ULL;
                    out_status[i] = 0;
                }
            } else {
                out_preds_mask[i] = (fallback_mask != nullptr) ? fallback_mask[i] : 0ULL;
                out_status[i] = 0;
            }
        }

        st_trivial.fetch_add(loc_trivial, std::memory_order_relaxed);
        st_leg0.fetch_add(loc_leg0, std::memory_order_relaxed);
        st_relay.fetch_add(loc_relay, std::memory_order_relaxed);
        st_osd_called.fetch_add(loc_osd_called, std::memory_order_relaxed);
        st_osd_solved.fetch_add(loc_osd_solved, std::memory_order_relaxed);
        st_legs_total.fetch_add(loc_legs_total, std::memory_order_relaxed);
        st_fast_exits.fetch_add(loc_fast_exits, std::memory_order_relaxed);
    });

    if (out_stats != nullptr) {
        out_stats[0] = st_trivial.load(std::memory_order_relaxed);
        out_stats[1] = st_leg0.load(std::memory_order_relaxed);
        out_stats[2] = st_relay.load(std::memory_order_relaxed);
        out_stats[3] = st_osd_called.load(std::memory_order_relaxed);
        out_stats[4] = st_osd_solved.load(std::memory_order_relaxed);
        out_stats[5] = st_legs_total.load(std::memory_order_relaxed);
        out_stats[6] = st_fast_exits.load(std::memory_order_relaxed);
    }
    return 0;
}

}  // extern "C"
