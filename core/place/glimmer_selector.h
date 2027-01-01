/* SPDX-License-Identifier: Apache-2.0
 * Private Glimmer DFlash2 selector placement experiment, December 2026.
 * The caller selects this before resolving budgets. No kernel or model format changes. */
#pragma once
#include "planner.h"

#include <cstring>

namespace rad::glimmer {

inline constexpr int64_t table_bytes = 202048LL * 256 * 2;

inline bool plain_codebook(const WeightInfo& w) {
    const RadWeightDecl& d = w.decl;
    return w.source == w.name && d.group.layer == -1 && d.group.expert == -1 &&
           d.access == RAD_ACCESS_VOCAB && d.shard == RAD_SHARD_NONE && !d.optional &&
           !d.n_row_parts && !w.n_part_spans && !w.shard_lo && !w.shard_hi &&
           w.row_order.empty() && !w.alias_of && w.identity && !w.widen && !w.narrow &&
           w.enc_known && w.enc.n_planes == 1 && w.n_sel == 1 && w.sel[0] == 0 &&
           w.enc.plane[0].dtype == RAD_BF16 && d.dtype == RAD_BF16 && w.stored_dtype == RAD_BF16 &&
           d.rank == 2 && d.shape[0] == 202048 && d.shape[1] == 256 &&
           w.stored_rank == 2 && w.stored_shape[0] == d.shape[0] && w.stored_shape[1] == d.shape[1] &&
           w.stored_bytes == table_bytes && w.logical_bytes == table_bytes;
}

/* Return a diagnostic on refusal. Publish the pair only when every check passes. */
inline const char* select(Program& p, const Config& c, const RadDeviceProps& card,
                          const char* draft_arch, bool single_container) {
    p.glimmer_selector[0] = p.glimmer_selector[1] = 0;
    if (!single_container || c.tp != 1 || p.ctx.world_size != 1 || p.ctx.rank != 0 ||
        card.is_host_backend || card.unified || std::strcmp(card.arch, "gfx1201") != 0)
        return "need one discrete gfx1201 with a standalone .rad";
    if (!p.meta.arch_id || std::strcmp(p.meta.arch_id, "museglimmer") != 0 ||
        p.meta.n_layers != 52 || p.meta.n_embd != 6656 || p.meta.n_vocab != 202048 ||
        !draft_arch || !std::strstr(draft_arch, "DFlash2") || c.n_spec <= 0)
        return "need the text-only Muse Glimmer 30B DFlash2 graph";
    if (!c.embedding_placement_given || c.embedding_placement != TablePlacement::Ram)
        return "set --embedding-placement ram explicitly";
    rad_weight pred = 0, succ = 0;
    bool embedding = false;
    for (rad_weight h = 1; h < p.weights.size(); ++h) {
        const WeightInfo& w = p.weights[h];
        if (w.name == "token_embd.weight" && is_embedding_table(p, h)) embedding = true;
        if (w.name != "dflash.sel_pred" && w.name != "dflash.sel_succ") continue;
        rad_weight& found = w.name == "dflash.sel_pred" ? pred : succ;
        if (found || !plain_codebook(w)) return "unexpected selector shape, encoding or layout";
        found = h;
    }
    if (!pred || !succ || !embedding) return "expected two codebooks and a separate token embedding";
    for (const WeightInfo& w : p.weights)
        if (w.alias_of == pred || w.alias_of == succ) return "selector has a weight alias";
    bool walk = false;
    for (const OpInfo& op : p.ops) {
        bool uses = false;
        for (rad_weight id : op.weights) if (id == pred || id == succ) uses = true;
        if (!uses) continue;
        if (op.weights.size() != 2 || op.weights[0] != pred || op.weights[1] != succ ||
            (op.op != "dflash_select" && op.op != "dflash_tree" && op.op != "dflash_couple_propose"))
            return "unexpected selector reader";
        if (op.bands.empty() || op.optional_declined || op.lora_declined)
            return "unresolved selector op";
        for (const auto& band : op.bands)
            if (!band.dom[RAD_DOMAIN_DEVICE]) return "no device kernel for selector";
        if (op.op != "dflash_couple_propose") walk = true;
    }
    if (!walk) return "no DFlash walk";
    p.glimmer_selector[0] = pred;
    p.glimmer_selector[1] = succ;
    return nullptr;
}

/* Host writes use the device address in the ordinary loader. Require a mapped host
 * subrange, a stable zero-copy placement and the same virtual address on this backend. */
inline bool valid_slot(const WeightInfo& w, const void* device_address, const void* host_address, int pool_kind,
                       const void* pool, int64_t pool_size) {
    const auto start = reinterpret_cast<uintptr_t>(pool);
    const auto ptr = reinterpret_cast<uintptr_t>(w.ptr);
    return w.tier == Tier::HostPinned && w.site == Site::DeviceZeroCopy &&
           w.ptr && device_address == w.ptr && host_address == w.ptr && pool &&
           pool_kind == RAD_MEM_HOST_MAPPED &&
           w.stored_bytes == table_bytes && pool_size >= table_bytes && ptr >= start &&
           ptr - start <= static_cast<uintptr_t>(pool_size - table_bytes);
}

inline bool byte_exact(const WeightInfo& w, const void* plane, uint64_t bytes) {
    return w.ptr && plane && w.ptr != plane && bytes == (uint64_t)table_bytes &&
           w.stored_bytes == table_bytes && !std::memcmp(w.ptr, plane, (size_t)table_bytes);
}

}  /* namespace rad::glimmer */
