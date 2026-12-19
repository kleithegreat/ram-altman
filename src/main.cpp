#include "chat.h"
#include "common.h"
#include "spec.hpp"
#include "staging.hpp"
#ifdef RAM_CUPTI
#include "profile.hpp"
#endif
#include <gguf.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <sys/resource.h>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static bool demand = false, skipped_prefetch = false;

size_t ram_prefetch(size_t bytes) {
    if (!demand || !bytes) return bytes;
    skipped_prefetch = true;
    return 0;
}

static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static long long disk_reads() {
    std::ifstream io("/proc/self/io");
    std::string key;
    long long value;
    while (io >> key >> value)
        if (key == "read_bytes:") return value;
    throw std::runtime_error("cannot read /proc/self/io");
}

// Read the GGUF directory only. In this release the PLE table can exceed RAM by itself.
static json inventory(const char * path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    auto * f = file.get();
    if (!f) throw std::runtime_error("cannot read GGUF");
    const auto bytes = std::filesystem::file_size(path);
    json result = {{"file", std::filesystem::path(path).filename().string()}, {"bytes", bytes}};
    for (int i = 0; i < gguf_get_n_kv(f); ++i) {
        std::string name = gguf_get_key(f, i);
        if (name.starts_with("tokenizer.")) continue;
        switch (gguf_get_kv_type(f, i)) {
            case GGUF_TYPE_UINT32: result["metadata"][name] = gguf_get_val_u32(f,i); break;
            case GGUF_TYPE_UINT16: result["metadata"][name] = gguf_get_val_u16(f,i); break;
            case GGUF_TYPE_FLOAT32: result["metadata"][name] = gguf_get_val_f32(f,i); break;
            case GGUF_TYPE_STRING: result["metadata"][name] = gguf_get_val_str(f,i); break;
            default: break;
        }
    }
    std::map<std::string, size_t> total, experts;
    for (int i = 0; i < gguf_get_n_tensors(f); ++i) {
        const auto name = std::string(gguf_get_tensor_name(f,i));
        const auto type = ggml_type_name(gguf_get_tensor_type(f,i));
        const auto size = gguf_get_tensor_size(f,i);
        const auto offset = gguf_get_data_offset(f) + gguf_get_tensor_offset(f,i);
        if (offset > bytes || size > bytes - offset) throw std::runtime_error("truncated " + name);
        total[type] += size;
        if (!name.ends_with("_exps.weight") && name != "per_layer_token_embd.weight") continue;
        const auto * ne = gguf_get_tensor_ne(f,i);
        result["tensors"][name] = {{"type",type}, {"bytes",size}, {"offset",offset},
                                   {"shape",{ne[0],ne[1],ne[2],ne[3]}}};
        if (ne[2] > 1) experts[type] += size;
    }
    result["bytes_by_type"] = total;
    result["expert_bytes_by_type"] = experts;
    return result;
}

struct Routes {
    std::ofstream file;
    std::map<int,size_t> positions;
    size_t end = 0;

    static bool capture(ggml_tensor * t, bool ask, void * data) {
        constexpr std::string_view prefix = "ffn_moe_topk-";
        if (!std::string_view(t->name).starts_with(prefix)) return false;
        if (ask) return true;
        auto & r = *static_cast<Routes *>(data);
        const int layer = std::stoi(t->name + prefix.size());
        // Top-k is often a *view* of a full argsort. Never assume packed columns.
        if (t->type != GGML_TYPE_I32 || t->nb[0] != 4 || t->ne[0] != 8 ||
            t->ne[2] != 1 || t->ne[3] != 1 || layer < 0 || layer >= 40)
            throw std::runtime_error("unexpected router tensor");
        // The last FFN only sees the requested output rows.
        if (layer == 39 && t->ne[1] == 1) r.positions[layer] = r.end-1;
        std::vector<int32_t> ids(t->ne[0]);
        for (int64_t j = 0; j < t->ne[1]; ++j) {
            ggml_backend_tensor_get(t, ids.data(), j*t->nb[1], ids.size()*4);
            r.file << json{{"position",r.positions[layer]++},{"layer",layer},{"ids",ids}} << '\n';
        }
        return true;
    }
};

struct Options {
    bool mtp = false;
    std::string dflash;
    int depth = 0;
    int probe = -1;
    int tokens = 32, threads = 6, ctx = 2048, seed = 42, cache = 0, gpu_expert_layers = 0;
    float share = 0;
    std::string effort = "high", trace, logits, stats, force, prime;
    bool greedy = false, gpu = false, raw = false, render = false, warmup = false, merged = false;
    bool rebuild = false, auto_read = false;

    Options(int argc, char ** argv) {
        for (int i = 3; i < argc; ++i) {
            std::string key = argv[i];
            auto value = [&]() -> std::string {
                if (++i == argc) throw std::runtime_error("missing value for " + key);
                return argv[i];
            };
            if (key == "--tokens") tokens = std::stoi(value());
            else if (key == "--threads") threads = std::stoi(value());
            else if (key == "--ctx") ctx = std::stoi(value());
            else if (key == "--seed") seed = std::stoi(value());
            else if (key == "--cache-mib") cache = std::stoi(value());
            else if (key == "--cpu-share") share = std::stof(value());
            else if (key == "--gpu-expert-layers") gpu_expert_layers = std::stoi(value());
            else if (key == "--effort") effort = value();
            else if (key == "--trace") trace = value();
            else if (key == "--logits") logits = value();
            else if (key == "--force") force = value();
            else if (key == "--stats") stats = value();
            else if (key == "--greedy") greedy = true;
            else if (key == "--gpu") gpu = true;
            else if (key == "--raw") raw = true;
            else if (key == "--render") render = true;
            else if (key == "--warmup") warmup = true;
            else if (key == "--prime") {
                prime = value();
                warmup = true;
            }
            else if (key == "--demand") demand = true;
            else if (key == "--expert-readahead") ram_read_ahead.enabled = true;
            else if (key == "--expert-readahead-auto") auto_read = true;
            else if (key == "--merge-effort") merged = true;
            else if (key == "--mtp") mtp = true;
            else if (key == "--dflash2") dflash = value();
            else if (key == "--depth") depth = std::stoi(value());
            else if (key == "--probe-suffix") {
                probe = std::stoi(value());
                if (probe < 0) throw std::runtime_error("invalid suffix ID");
            }
            else if (key == "--probe-rebuild") rebuild = true;
            else throw std::runtime_error("unknown option " + key);
        }
        if (tokens < 1 || threads < 1 || threads > 12 || ctx < tokens || seed < 0 ||
            cache < 0 || !(share >= 0 && share <= 1) || (share && !cache) ||
            gpu_expert_layers < 0 || gpu_expert_layers > 40 || (cache && gpu_expert_layers == 40) ||
            (!gpu && (cache || gpu_expert_layers)))
            throw std::runtime_error("invalid generation or placement options");
        if (effort != "high" && effort != "xhigh" && effort != "low" && effort != "off")
            throw std::runtime_error("invalid Qwen4 reasoning effort");
        if (warmup && !trace.empty()) throw std::runtime_error("trace and warmup are separate runs");
        if (auto_read && ram_read_ahead.enabled) throw std::runtime_error("select one readahead policy");
        if ((ram_read_ahead.enabled || auto_read) && (!cache || render))
            throw std::runtime_error("expert readahead requires an expert cache");
        if (raw && merged) throw std::runtime_error("--merge-effort requires chat mode");
        if (mtp && !dflash.empty()) throw std::runtime_error("select one draft method");
        if ((probe >= 0 || rebuild) && (force.empty() || mtp || !dflash.empty()))
            throw std::runtime_error("probes are target-only --force diagnostics");
        if (mtp || !dflash.empty() || probe >= 0 || rebuild) {
            if (depth < 1 || depth > 8 || !gpu || render || !trace.empty())
                throw std::runtime_error("drafting requires --gpu --depth 1..8, no render/trace");
        } else if (depth) throw std::runtime_error("--depth needs a draft method");
        if (!force.empty() && (logits.empty() || warmup || !stats.empty() || !trace.empty() || render))
            throw std::runtime_error("--force requires --logits and a dedicated comparison run");
    }
};

static std::vector<llama_token> tokenize(llama_model * model, const std::string & input, const Options & o) {
    auto * vocab = llama_model_get_vocab(model);
    if (o.raw) return common_tokenize(vocab, input, true, true);
    auto tmpl = common_chat_templates_init(model, "");
    common_chat_templates_inputs messages;
    auto & msg = messages.messages.emplace_back();
    msg.role = "user";
    msg.content = input;
    messages.enable_thinking = o.effort != "off";
    messages.chat_template_kwargs["reasoning_effort"] = json(o.effort).dump();
    auto rendered = common_chat_templates_apply(tmpl.get(), messages);
    if (o.merged) {
        auto text = rendered.prompt.str();
        const std::string prefix = "<|im_start|>system\nReasoning effort is set to " + o.effort +
                                   ".<|im_end|>\n<|im_start|>user\n";
        const std::string suffix = std::string("<|im_end|>\n<|im_start|>assistant\n<think>") +
                                   (o.effort == "off" ? "</think>" : "");
        if (text != prefix + input + suffix) throw std::runtime_error("unexpected Qwen4 template");
        auto ids = common_tokenize(vocab,prefix,true,true);
        auto user = common_tokenize(vocab,input,false,false);
        auto end = common_tokenize(vocab,suffix,false,true);
        ids.insert(ids.end(),user.begin(),user.end());
        ids.insert(ids.end(),end.begin(),end.end());
        return ids;
    }
    std::vector<llama_token> ids;
    for (const auto & part : rendered.prompt.parts) {
        auto v = common_tokenize(vocab, part.text, ids.empty(), !part.is_input);
        ids.insert(ids.end(),v.begin(),v.end());
    }
    return ids;
}

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: ram MODEL PLE [--inspect | options] < prompt");
    const char * files[] = {argv[1],argv[2]};
    if (argc == 4 && std::string_view(argv[3]) == "--inspect") {
        std::cout << json{{"model",inventory(files[0])},{"ple",inventory(files[1])}}.dump(2) << '\n';
        return 0;
    }
    Options o(argc,argv);
    std::string prompt(std::istreambuf_iterator<char>(std::cin), {});
    if (prompt.empty()) throw std::runtime_error("empty prompt on stdin");
    auto start = Clock::now();
    llama_log_set([](ggml_log_level level, const char * msg, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(msg,stderr);
    },nullptr);
#ifdef RAM_CUPTI
    profile::init();
#endif
    ggml_backend_load_all_from_path(LLAMA_PLUGINS);
    llama_backend_init();
    if (o.gpu && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))
        throw std::runtime_error("CUDA backend unavailable; set GGML_BACKEND_PATH");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = o.gpu ? -1 : 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.use_extra_bufts = false;
    mp.vocab_only = o.render;
    mp.load_mtp = o.mtp;
    std::vector<llama_model_tensor_buft_override> overrides;
    if (o.gpu) {
        if (o.gpu_expert_layers == 0) overrides.push_back(llm_ffn_exps_cpu_override());
        else llm_add_n_cpu_ffn_overrides(40-o.gpu_expert_layers, LLM_FFN_EXPS_REGEX, overrides);
        overrides.push_back({nullptr,nullptr});
        mp.tensor_buft_overrides = overrides.data();
    }
    const auto before_load = disk_reads();
    llama_model_ptr model(llama_model_load_from_splits(files,2,mp));
    if (!model) throw std::runtime_error("model load failed");
    if (demand && !skipped_prefetch && !o.render) throw std::runtime_error("mmap override not reached");
    const auto ids = tokenize(model.get(),prompt,o);
    if (o.render) {
        std::string text;
        for (auto id : ids) text += common_token_to_piece(llama_model_get_vocab(model.get()),id);
        std::cout << json{{"text",text},{"ids",ids}} << '\n';
        return 0;
    }
    if (ids.empty() || ids.size()+o.tokens > size_t(o.ctx)) throw std::runtime_error("check prompt and --ctx");
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = o.threads;
    cp.n_ctx = o.ctx;
    cp.n_rs_seq = o.depth;
    cp.n_batch = cp.n_ubatch = std::min(o.ctx,256);
    cp.moe_cache_size = size_t(o.cache)<<20;
    cp.moe_cache_cpu_share = o.share;
    Routes routes;
    if (!o.trace.empty()) {
        routes.file.exceptions(std::ios::failbit | std::ios::badbit);
        routes.file.open(o.trace);
        cp.cb_eval = Routes::capture;
        cp.cb_eval_user_data = &routes;
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(),cp));
    if (!ctx) throw std::runtime_error("context initialization failed");
    std::unique_ptr<Draft> draft;
    if (o.mtp || !o.dflash.empty())
        draft = std::make_unique<Draft>(ctx.get(),model.get(),files[0],o.dflash,o.depth,o.threads);
    llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (o.greedy) llama_sampler_chain_add(sampler.get(),llama_sampler_init_greedy());
    else {
        llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_k(20));
        llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_p(0.95f,1));
        llama_sampler_chain_add(sampler.get(),llama_sampler_init_dist(o.seed));
    }
    auto * vocab = llama_model_get_vocab(model.get());
    if ((o.probe >= 0 || o.rebuild) && (o.probe >= llama_vocab_n_tokens(vocab) ||
        ids.size()+o.tokens+o.depth > size_t(o.ctx) || llama_n_rs_seq(ctx.get()) < unsigned(o.depth)))
        throw std::runtime_error("invalid suffix probe or insufficient context");
    json stats = {{"init_s",seconds(start)},{"prompt_tokens",ids.size()},{"gpu",o.gpu},
                  {"demand",skipped_prefetch},{"merge_effort",o.merged},
                  {"draft",o.mtp?"mtp":o.dflash.empty()?"none":"dflash2"},{"depth",o.depth},
                  {"threads",o.threads},{"cache_mib",o.cache},{"cpu_share",o.share},
                  {"gpu_expert_layers",o.gpu_expert_layers},{"trace",!o.trace.empty()},
                  {"ctx",o.ctx},{"effort",o.raw?"raw":o.effort},{"greedy",o.greedy},{"seed",o.seed},
                  {"generated_ids",json::array()},{"logits_dump",!o.logits.empty()}};
    common_batch batch(ctx.get());
    llama_pos pos = 0;
    auto eval = [&](const llama_token * p,int n,bool verify = false) {
        batch.clear();
        for (int i = 0; i < n; ++i, ++pos) batch.add(p[i],pos,0,verify || i == n-1);
        routes.end = pos;
        if (llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get()))
            throw std::runtime_error("decode failed");
        if (draft) draft->process(batch);
        if (!o.trace.empty()) {
            llama_synchronize(ctx.get());
            if (routes.positions.size() != 40) throw std::runtime_error("expected 40 routed layers");
            for (auto [layer,count] : routes.positions)
                if (count != routes.end) throw std::runtime_error("incomplete trace");
        }
    };
    auto prefill = [&](const llama_tokens & history) {
        for (size_t i=0; i<history.size(); i+=cp.n_batch)
            eval(history.data()+i,std::min<size_t>(cp.n_batch,history.size()-i));
        llama_synchronize(ctx.get());
        if (draft) common_speculative_begin(draft->spec.get(),0,history);
    };
    llama_tokens forced;
    std::ofstream logits;
    if (!o.force.empty()) {
        forced = json::parse(std::ifstream(o.force)).at("generated_ids").get<llama_tokens>();
        if (forced.size() < size_t(o.tokens)) throw std::runtime_error("too few teacher tokens");
        for (auto token : forced)
            if (token < 0 || token >= llama_vocab_n_tokens(vocab))
                throw std::runtime_error("invalid teacher token");
    }
    double propose_s = 0, verify_s = 0;
    int logit_rows = 0, probe_trims = 0;
    auto generate = [&](llama_tokens history, auto consume) {
      propose_s = verify_s = 0;
      Clock::time_point verify_start;
      llama_tokens proposals;
      int row = 0;
      for (int i=0; i<o.tokens; ++i) {
        const int idx = o.probe >= 0 && i ? 0 : proposals.empty() ? -1 : row;
        if (logits.is_open() && (!i || !forced.empty())) {
            logits.write(reinterpret_cast<char *>(llama_get_logits_ith(ctx.get(),idx)),
                         sizeof(float)*llama_vocab_n_tokens(vocab));
            ++logit_rows;
        }
        auto token = forced.empty() ? llama_sampler_sample(sampler.get(),ctx.get(),idx) : forced[i];
        auto now = Clock::now();
        if (!proposals.empty() && row == 0)
            verify_s += std::chrono::duration<double>(now-verify_start).count();
        const bool stop = llama_vocab_is_eog(vocab,token);
        const bool match = !stop && row < int(proposals.size()) && token == proposals[row];
        if (!proposals.empty() && !match) {
            pos = history.size();
            draft->finish(row,proposals.size(),pos);
            proposals.clear();
            row = 0;
        }
        if (stop) return "eog";
        consume(token,now);
        if (match) {
            history.push_back(token);
            ++row;
            continue;
        }
        const int remaining = o.tokens-i-1;
        if (!remaining) break;
        if (o.rebuild) {
            // Match cache and replay settings with and without the dummy suffix (docs/tuning.md).
            llama_memory_clear(llama_get_memory(ctx.get()),true);
            pos = 0;
            prefill(ids);
            for (int j = 0; j < i; ++j) eval(&forced[j],1);
        }
        if (o.probe >= 0) {
            llama_tokens block(o.depth+1,o.probe);
            block[0] = token;
            eval(block.data(),block.size(),true);
            if (!o.rebuild) {
                pos -= o.depth;
                Draft::trim(ctx.get(),pos);
                ++probe_trims;
            }
        } else if (draft && remaining > 1 && pos + o.depth < o.ctx) {
            // Leave room for the correction/bonus and a full internal draft block.
            auto t = Clock::now();
            proposals = draft->propose(history,token,remaining-1);
            verify_start = Clock::now();
            propose_s += std::chrono::duration<double>(verify_start-t).count();
            llama_tokens block{token};
            block.insert(block.end(),proposals.begin(),proposals.end());
            eval(block.data(),block.size(),true);
        } else eval(&token,1);
        if (draft) history.push_back(token);
      }
      return "length";
    };
    const auto after_load = disk_reads();
    llama_tokens warm_ids;
    if (o.warmup) {
        auto t0 = Clock::now();
        auto warm_prompt = ids;
        if (!o.prime.empty()) {
            std::ifstream f(o.prime);
            std::string text(std::istreambuf_iterator<char>(f), {});
            if (text.empty()) throw std::runtime_error("missing or empty priming prompt");
            warm_prompt = tokenize(model.get(),text,o);
            if (warm_prompt.size()+o.tokens > size_t(o.ctx)) throw std::runtime_error("priming prompt too long");
        }
        prefill(warm_prompt);
        generate(warm_prompt,[&](llama_token token,auto){ warm_ids.push_back(token); });
        llama_synchronize(ctx.get());
        if (draft) draft->reset();
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        llama_sampler_reset(sampler.get());
        pos = 0;
        stats["warmup_s"] = seconds(t0);
        stats["warmup_tokens"] = warm_ids.size();
        stats["repeat_prompt"] = warm_prompt == ids;
    }
    if (!o.logits.empty()) {
        logits.exceptions(std::ios::failbit | std::ios::badbit);
        logits.open(o.logits,std::ios::binary);
    }
    const auto before_prompt = disk_reads();
    std::vector<double> gaps;
    double decode_s = 0;
    auto prev = Clock::now();
    start = Clock::now();
    prefill(ids);
    stats["prefill_s"] = seconds(start);
    const auto before_decode = disk_reads();
    auto last_reads = before_decode;
    int switches = 0;
    const auto read_prompt = ram_read_ahead;
    rusage before_usage{};
    if (getrusage(RUSAGE_SELF,&before_usage)) throw std::runtime_error("getrusage failed");
    const auto staging_prompt = ram_staging_snapshot();
#ifdef RAM_CUPTI
    const auto trace_start = profile::timestamp();
#endif
    stats["finish_reason"] = generate(ids,[&](llama_token token,auto now) {
        if (stats["generated_ids"].empty()) stats["ttft_s"] = std::chrono::duration<double>(now-start).count();
        else {
            gaps.push_back(std::chrono::duration<double>(now-prev).count());
            decode_s += gaps.back();
            if (o.auto_read && gaps.size() % 16 == 0) {
                // Decode-only storage pressure with hysteresis (docs/tuning.md#adaptive-readahead).
                const auto reads = disk_reads();
                const auto delta = reads-last_reads;
                last_reads = reads;
                const bool active = delta >= (4 << 20) || (ram_read_ahead.enabled && delta > (512 << 10));
                switches += active != ram_read_ahead.enabled;
                ram_read_ahead.enabled = active;
            }
        }
        prev = now;
        stats["generated_ids"].push_back(token);
        if (forced.empty()) std::cout << common_token_to_piece(vocab,token) << std::flush;
    });
    if (logits.is_open()) logits.close();
    if (draft) {
        stats["rounds"] = draft->rounds;
        stats["proposed"] = draft->proposed;
        stats["accepted"] = draft->accepted;
        stats["rollbacks"] = draft->rollbacks;
        stats["matched_prefix"] = draft->matched_prefix;
        stats["propose_s"] = propose_s;
        stats["verify_first_draw_s"] = verify_s;
    }
    if (!forced.empty()) {
        std::cerr << "forced rows=" << logit_rows
                  << " rollbacks=" << (draft ? draft->rollbacks : probe_trims) << '\n';
        return 0;
    }
    stats["elapsed_s"] = seconds(start);
    const auto staging = ram_staging_snapshot();
    auto staged = [](const ram_staging_stats & s) {
        return json{{"staged_bytes",s.staged_bytes},{"direct_bytes",s.direct_bytes},{"copies",s.copies},
                    {"wraps",s.wraps},{"layers",s.layers},{"memcpy_s",s.memcpy_ns*1e-9}};
    };
    ram_staging_stats decode_staging{staging.capacity,staging.staged_bytes-staging_prompt.staged_bytes,
        staging.direct_bytes-staging_prompt.direct_bytes,staging.copies-staging_prompt.copies,
        staging.wraps-staging_prompt.wraps,staging.layers-staging_prompt.layers,
        staging.memcpy_ns-staging_prompt.memcpy_ns};
    stats["staging"] = {{"mib",staging.capacity>>20},{"total",staged(staging)},{"decode",staged(decode_staging)}};
    stats["expert_readahead"] = {{"enabled",o.auto_read || ram_read_ahead.enabled},
        {"auto",o.auto_read},{"switches",switches},
        {"decode_calls",ram_read_ahead.calls-read_prompt.calls},
        {"decode_bytes",ram_read_ahead.bytes-read_prompt.bytes},
        {"decode_s",(ram_read_ahead.ns-read_prompt.ns)*1e-9}};
#ifdef RAM_CUPTI
    stats["cupti"] = profile::summary(trace_start);
#endif
    if (o.warmup && stats["repeat_prompt"] == true) stats["matches_warmup"] = stats["generated_ids"] == json(warm_ids);
    stats["read_bytes"] = {{"init",after_load-before_load},{"warmup",before_prompt-after_load},
                           {"prompt",before_decode-before_prompt},
                           {"decode",disk_reads()-before_decode}};
    rusage usage{};
    if (!getrusage(RUSAGE_SELF,&usage)) {
        stats["max_rss_kib"] = usage.ru_maxrss;
        stats["major_faults"] = usage.ru_majflt;
        stats["decode_major_faults"] = usage.ru_majflt-before_usage.ru_majflt;
    }
    stats["decode_gaps_s"] = gaps;
    if (decode_s > 0) stats["decode_tps"] = gaps.size()/decode_s;
    if (!o.trace.empty()) routes.file.close();
    if (!o.stats.empty()) {
        std::ofstream out(o.stats);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << stats.dump(2) << '\n';
    }
    stats.erase("generated_ids");
    stats.erase("decode_gaps_s");
    std::cerr << '\n' << stats.dump() << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << "ram: " << e.what() << '\n';
    return 1;
}
