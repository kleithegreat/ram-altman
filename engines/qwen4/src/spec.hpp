#pragma once

#include "speculative.h"

#include <algorithm>
#include <stdexcept>

struct Draft {
    common_speculative_init_result_ptr loaded;
    common_params_speculative config;
    common_speculative_ptr spec;
    llama_context * target;
    llama_context * draft;
    int depth;
    int proposed = 0, accepted = 0, rounds = 0, rollbacks = 0;
    std::vector<int> matched_prefix;

    Draft(llama_context * ctx, llama_model * model, const char * path, const std::string & dflash,
          int depth, int threads) : target(ctx), depth(depth) {
        if (llama_n_rs_seq(ctx) < unsigned(depth)) throw std::runtime_error("insufficient recurrent snapshots");
        common_params p;
        p.model.path = path;
        p.n_ctx = llama_n_ctx(ctx);
        p.n_batch = p.n_ubatch = llama_n_ubatch(ctx);
        p.cpuparams.n_threads = p.cpuparams_batch.n_threads = threads;
        auto & params = p.speculative;
        params.types = {dflash.empty() ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2};
        params.draft.n_max = depth;
        params.draft.mparams.path = dflash;
        auto dp = common_base_params_to_speculative(p);
        loaded = common_speculative_init_from_params(dp, model, ctx);
        if (!loaded || !(draft = loaded->context())) throw std::runtime_error("draft initialization failed");
        if (!dflash.empty()) {
            const auto * d = llama_get_model(draft);
            const int32_t layers[] = {20,24,28,32,36};
            char tap[64] = {};
            if (llama_model_dflash_variant(d) != LLAMA_DFLASH_VARIANT_DFLASH2 ||
                llama_model_meta_val_str(d,"dflash.target_feature_tap",tap,sizeof(tap)) < 0 ||
                std::string_view(tap) != "attn_input" || llama_vocab_mask(llama_model_get_vocab(d)) != 248077 ||
                llama_model_target_layer_ids_n(d) != std::size(layers) ||
                !std::equal(std::begin(layers),std::end(layers),llama_model_target_layer_ids(d)))
                throw std::runtime_error("expected prepared Qwen4 DFlash2 attention taps");
        }
        params.draft.ctx_tgt = ctx;
        params.draft.ctx_dft = draft;
        config = params;
        reset();
    }

    void reset() {
        matched_prefix.assign(depth+1,0);
        if (spec) {
            llama_synchronize(draft);
            spec.reset();
            llama_memory_clear(llama_get_memory(draft),true);
            proposed = accepted = rounds = rollbacks = 0;
        }
        spec.reset(common_speculative_init(config,1));
        if (!spec || common_speculative_n_max(spec.get()) != depth)
            throw std::runtime_error("unsupported draft depth");
    }

    void process(const common_batch & batch) {
        if (!common_speculative_process(spec.get(),batch)) throw std::runtime_error("draft catch-up failed");
    }

    static void trim(llama_context * ctx, llama_pos pos) {
        auto mem = llama_get_memory(ctx);
        if (!llama_memory_seq_rm(mem,0,pos,-1) || llama_memory_seq_pos_max(mem,0) != pos-1)
            throw std::runtime_error("speculative rollback failed");
    }

    llama_tokens propose(const llama_tokens & history, llama_token last, int limit) {
        llama_tokens tokens;
        auto pos = llama_pos(history.size());
        common_speculative_get_draft_params(spec.get(),0) = {
            .drafting=true, .n_max=std::min(limit,depth), .pos0=pos,
            .id_last=last, .prompt=&history, .result=&tokens
        };
        common_speculative_draft(spec.get());
        trim(draft,pos);
        if (tokens.empty() || int(tokens.size()) > std::min(limit,depth))
            throw std::runtime_error("invalid draft length");
        ++rounds;
        proposed += tokens.size();
        return tokens;
    }

    void finish(int matches, int count, llama_pos pos) {
        common_speculative_accept(spec.get(),0,matches);
        ++matched_prefix.at(matches);
        accepted += matches;
        if (matches < count) {
            trim(target,pos);
            trim(draft,pos);
            ++rollbacks;
        }
    }
};
