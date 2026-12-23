#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Header = std::unique_ptr<gguf_context,decltype(&gguf_free)>;

static Header header(const char * path, ggml_context ** data = nullptr) {
    Header h(gguf_init_from_file(path,{!data,data}),gguf_free);
    if (!h) throw std::runtime_error("invalid GGUF");
    return h;
}

static int key(gguf_context * h, const char * name, gguf_type type) {
    int i = gguf_find_key(h,name);
    if (i < 0 || gguf_get_kv_type(h,i) != type) throw std::runtime_error(name);
    return i;
}

int main(int argc, char ** argv) try {
    if (argc != 4) throw std::runtime_error("usage: prepare-dflash MODEL MAGNITUDE_DFLASH2 NEW_GGUF");
    ggml_context * data = nullptr;
    auto model = header(argv[1]), draft = header(argv[2],&data);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> tensors(data,ggml_free);
    auto * d = draft.get();
    auto * m = model.get();
    auto layers = key(d,"dflash.target_layers",GGUF_TYPE_ARRAY);
    int32_t taps[] = {19,23,27,31,35};
    if (gguf_get_arr_type(d,layers) != GGUF_TYPE_INT32 || gguf_get_arr_n(d,layers) != std::size(taps) ||
        !std::equal(std::begin(taps),std::end(taps),static_cast<const int32_t *>(gguf_get_arr_data(d,layers))) ||
        gguf_get_val_u32(d,key(d,"tokenizer.ggml.mask_token_id",GGUF_TYPE_UINT32)) != 248077 ||
        gguf_find_key(d,"tokenizer.ggml.model") >= 0 || gguf_find_key(d,"dflash.target_feature_tap") >= 0 ||
        gguf_get_arr_n(m,key(m,"tokenizer.ggml.tokens",GGUF_TYPE_ARRAY)) != 248320 ||
        std::string(gguf_get_val_str(m,key(m,"tokenizer.ggml.pre",GGUF_TYPE_STRING))) != "qwen4")
        throw std::runtime_error("expected the Qwen4 target and unmodified Magnitude DFlash2");

    Header output(gguf_init_empty(),gguf_free);
    gguf_remove_key(d,"general.alignment");
    gguf_set_kv(output.get(),d);
    d = output.get();
    std::vector<std::vector<uint32_t>> expanded;
    for (int i=0; i<gguf_get_n_tensors(draft.get()); ++i) {
        const char * name = gguf_get_tensor_name(draft.get(),i);
        const auto * t = ggml_get_tensor(data,name);
        if (!t || t->type != GGML_TYPE_BF16) throw std::runtime_error("expected BF16 drafter");
        gguf_add_tensor(d,t);
        if (!std::string_view(name).ends_with("_conv_base") && !ggml_is_vector(t)) continue;
        // GGML requires F32 for these broadcast operands; BF16 widening is exact.
        auto & words = expanded.emplace_back(ggml_nelements(t));
        const auto * src = static_cast<const ggml_bf16_t *>(t->data);
        for (size_t j=0; j<words.size(); ++j) words[j] = uint32_t(src[j].bits) << 16;
        gguf_set_tensor_type(d,name,GGML_TYPE_F32);
        gguf_set_tensor_data(d,name,words.data());
    }
    for (int i=gguf_get_n_kv(m)-1; i>=0; --i) {
        std::string name = gguf_get_key(m,i);
        if (!name.starts_with("tokenizer.ggml.") || name == "tokenizer.ggml.mask_token_id")
            gguf_remove_key(m,name.c_str());
    }
    gguf_set_kv(d,m);
    for (auto & id : taps) ++id;
    gguf_set_arr_data(d,"dflash.target_layers",GGUF_TYPE_INT32,taps,std::size(taps));
    gguf_set_val_str(d,"dflash.target_feature_tap","attn_input");

    auto close = [](FILE * f){ std::fclose(f); };
    using File = std::unique_ptr<FILE,decltype(close)>;
    File out(fopen(argv[3],"wbx"));
    if (!out) throw std::runtime_error("output must be a new file");
    try {
        if (!gguf_write_to_file_ptr(d,out.get(),false)) throw std::runtime_error("draft write failed");
        if (fclose(out.release())) throw std::runtime_error("draft close failed");
    } catch (...) {
        std::remove(argv[3]);
        throw;
    }
    std::fprintf(stderr,"widened %zu BF16 tensors to F32\n",expanded.size());
} catch (const std::exception & e) {
    std::fprintf(stderr,"prepare-dflash: %s\n",e.what());
    return 1;
}
