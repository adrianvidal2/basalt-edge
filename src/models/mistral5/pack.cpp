// src/models/mistral5/pack.cpp - reads the Mistral 5 pack's meta section.
#include "models/mistral5/pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <sstream>

namespace basalt::models::mistral5 {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

constexpr int kTypeMxfp4 = 39;

}  // namespace

bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err) {
    blocks.clear();
    n_moe = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        Block b;
        b.layer = (int) i;
        if (c == 'M' || c == '*') {
            b.kind = c == 'M' ? Kind::Gdp : Kind::Sdsa;
            if (i + 1 < pattern.size() && pattern[i + 1] == 'E') {
                b.moe = n_moe++;
                ++i;
            }
        } else if (c == '-') {
            b.kind = Kind::Mlp;
        } else {
            err = std::string("layer pattern: sublayer ") + std::to_string(i) + " is '" + c + "' (M, *, - or E after a mixer)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "mistral5") {
        err = path + ": not a mistral5 pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("mistral5." + s);
        if (!j && missing.empty()) missing = "mistral5." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto opt = [&](const std::string& s, double d) { return num_or(kv->get("mistral5." + s), d); };
    Geometry& g = p.geo;
    if (const Json* j = k("layer_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.n_head = (int) num("attention.head_count");
    g.head_dim = (int) num("attention.key_length");
    g.idx_heads = (int) num("attention.indexer.head_count");
    g.idx_dim = (int) num("attention.indexer.key_length");
    g.top_k = (int) num("attention.indexer.top_k");
    g.idx_eps = (float) num("attention.indexer.layer_norm_epsilon");
    g.gdp.heads = (int) num("gdp.head_count");
    g.gdp.n = (int) num("gdp.householder_count");
    g.gdp.conv = (int) num("gdp.conv_kernel");
    const int gk = (int) num("gdp.key_length"), gv = (int) num("gdp.value_length");
    const int streams = (int) num("residual.stream_count");
    g.max_forget = (float) num("residual.max_forget");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_latent = (int) num("expert_latent_length");
    g.routed_scale = (float) num("expert_weights_scale");
    g.clamp = (float) num("activation_clamp");
    g.mtp_layers = (int) opt("nextn_predict_layers", 0);
    g.mtp_depth = (int) opt("nextn_depth", 0);
    if (kv->get("mistral5.vision.block_count")) {
        g.vision = true;
        g.v_layers = (int) num("vision.block_count");
        g.v_width = (int) num("vision.embedding_length");
        g.v_ff = (int) num("vision.feed_forward_length");
        g.v_heads = (int) num("vision.head_count");
        g.v_patch = (int) num("vision.patch_size");
        g.v_image = (int) num("vision.image_size");
        g.v_merge = (int) num("vision.spatial_merge_size");
        g.v_theta = (float) num("vision.rope.freq_base");
        g.img_token = (int) num("vision.image_token_id");
        g.img_break = (int) num("vision.image_break_token_id");
        g.img_end = (int) num("vision.image_end_token_id");
    }
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    int n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    g.n_moe = n_moe;
    if (g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff % 256 || streams != kStreams || gk != kGdpK || gv != kGdpV ||
        g.gdp.n < 1 || g.gdp.n > kGdpMaxN || g.head_dim != kSdsaHeadDim || g.n_head > kSdsaMaxHeads ||
        g.idx_dim != kIdxDim || g.idx_heads > kIdxMaxHeads || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = path + ": a Mistral 5 geometry this engine does not run";
        return false;
    }
    if (g.vision && (g.v_width % 256 || g.v_heads <= 0 || g.v_width / g.v_heads != 128 || g.v_merge != 2)) {
        err = path + ": a vision tower this engine does not run";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        const core::ModelFile::Section* sec = p.file.find("gguf");
        if (!sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }

    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    const int n_layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
    p.experts.assign((size_t) n_layers, ExpertLayer{});
    std::vector<bool> seen((size_t) n_layers, false);
    struct ELine {
        int layer, expert, gu, d;
        uint64_t blob;
    };
    std::vector<ELine> elines;
    int version = 0;
    while (std::getline(in, line)) {
        if (line.rfind("# experts v", 0) == 0) version = std::atoi(line.c_str() + 11);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        if (version >= 8 && line.size() > 1 && line[0] == 'e' && (line[1] == ' ' || line[1] == '\t')) {
            char tag = 0;
            long long l = -1, e = -1, gu = -1, dt = -1, up = -1;
            unsigned long long by = 0;
            if (!(ls >> tag >> l >> e >> gu >> dt >> up >> by) || tag != 'e' || l < 0 || l >= n_layers ||
                e < 0 || e >= g.n_expert || gu != kTypeMxfp4 || dt != kTypeMxfp4 || up != kTypeMxfp4 || by == 0) {
                err = "experts.layout: bad per-expert line '" + line + "'";
                return false;
            }
            elines.push_back({(int) l, (int) e, (int) gu, (int) dt, (uint64_t) by});
            continue;
        }
        long long l, gu, dt, up = kTypeMxfp4;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || l >= n_layers || seen[(size_t) l] || gu != kTypeMxfp4 ||
            dt != kTypeMxfp4 || by == 0 || (version >= 7 && !(ls >> up)) || up != kTypeMxfp4) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        p.experts[(size_t) l] = {(int) gu, (int) dt, off, by, {}, {}, {}, {}, {}};
        seen[(size_t) l] = true;
    }
    for (int l = 0; l < n_layers; ++l)
        if (!seen[(size_t) l]) {
            err = "experts.layout lists no experts for layer " + std::to_string(l);
            return false;
        }
    if (!elines.empty()) {
        const uint64_t bytes_per_neuron = 2ull * (uint64_t) (g.n_latent / 32) * 17ull;
        const uint64_t quantum = 32ull * bytes_per_neuron;
        std::vector<uint8_t> has_e((size_t) n_layers, 0);
        for (const ELine& x : elines) has_e[(size_t) x.layer] = 1;
        for (int l = 0; l < n_layers; ++l) {
            if (!has_e[(size_t) l]) continue;
            ExpertLayer& el = p.experts[(size_t) l];
            el.expert_gu_type.assign((size_t) g.n_expert, 0);
            el.expert_d_type.assign((size_t) g.n_expert, 0);
            el.expert_n_ff.assign((size_t) g.n_expert, 0);
            el.expert_offset.assign((size_t) g.n_expert, 0);
            el.expert_bytes.assign((size_t) g.n_expert, 0);
            std::vector<uint8_t> seen_e((size_t) g.n_expert, 0);
            uint64_t max_seen = 0;
            for (const ELine& x : elines) {
                if (x.layer != l) continue;
                if (seen_e[(size_t) x.expert]) {
                    err = "experts.layout: duplicate expert " + std::to_string(x.expert) + " in layer " + std::to_string(l);
                    return false;
                }
                if (x.blob % quantum != 0 || x.blob > el.blob_bytes) {
                    err = "experts.layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) +
                          " has invalid MXFP4 ragged byte size " + std::to_string(x.blob);
                    return false;
                }
                const uint64_t ff = x.blob / bytes_per_neuron;
                if (ff == 0 || ff > (uint64_t) g.n_ff_exp) {
                    err = "experts.layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) +
                          " hidden width " + std::to_string(ff) + " out of range";
                    return false;
                }
                seen_e[(size_t) x.expert] = 1;
                el.expert_gu_type[(size_t) x.expert] = x.gu;
                el.expert_d_type[(size_t) x.expert] = x.d;
                el.expert_n_ff[(size_t) x.expert] = (int) ff;
                el.expert_bytes[(size_t) x.expert] = x.blob;
                if (x.blob > max_seen) max_seen = x.blob;
            }
            for (int e = 0; e < g.n_expert; ++e) {
                if (!seen_e[(size_t) e]) {
                    err = "experts.layout: layer " + std::to_string(l) + " missing expert " + std::to_string(e);
                    return false;
                }
            }
            if (max_seen != el.blob_bytes) {
                err = "experts.layout: layer " + std::to_string(l) + " slot bytes do not match widest expert";
                return false;
            }
            uint64_t sum = 0;
            for (int e = 0; e < g.n_expert; ++e) {
                el.expert_offset[(size_t) e] = sum;
                if (el.expert_bytes[(size_t) e] > p.experts_range.bytes - el.offset - sum) {
                    err = "experts.layout: layer " + std::to_string(l) + " runs past the end of experts";
                    return false;
                }
                sum += el.expert_bytes[(size_t) e];
            }
        }
    }
    return true;
}

}  // namespace basalt::models::mistral5
