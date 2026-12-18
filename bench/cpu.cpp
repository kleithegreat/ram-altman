#include "iq3.hpp"
#include <gguf.h>
#include <ggml-cpu.h>
#include <dlfcn.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static auto traits(const char * variant) {
    auto path = std::string(LLAMA_PLUGINS) + "/libggml-cpu-" + variant + ".so";
    void * lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto init = reinterpret_cast<decltype(&ggml_cpu_init)>(dlsym(lib,"ggml_cpu_init"));
    auto get = reinterpret_cast<decltype(&ggml_get_type_traits_cpu)>(dlsym(lib,"ggml_get_type_traits_cpu"));
    if (!init || !get) throw std::runtime_error("incompatible GGML CPU plugin");
    init();
    return get;
}

template<class F>
static void measure(const char * kernel, int rows, int width, size_t bytes, F fn) {
    std::vector<float> out(rows);
    for (int threads : {1, 3, 6, 12}) {
        std::vector<double> times;
        for (int i=0; i<6; ++i) {
            auto start = std::chrono::steady_clock::now();
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int r=0; r<rows; ++r) out[r] = fn(r);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if (i) times.push_back(dt);
        }
        std::sort(times.begin(),times.end());
        std::cout << "{\"kernel\":\"" << kernel << "\",\"threads\":" << threads
                  << ",\"width\":" << width << ",\"GB_s\":" << bytes/times[2]/1e9
                  << ",\"seconds\":" << times[2] << "}\n";
    }
}

static void projection(const char * path, gguf_context * f, const char * name) {
    auto id = gguf_find_tensor(f,name);
    if (id < 0 || gguf_get_tensor_type(f,id) != GGML_TYPE_IQ3_S)
        throw std::runtime_error("expected IQ3_S in layer 7");
    int n = gguf_get_tensor_ne(f,id)[0];
    size_t bytes = gguf_get_tensor_size(f,id);
    if ((n != 2048 && n != 512) || bytes != (110u<<20)) throw std::runtime_error("unexpected shape");
    std::vector<block_iq3_s> w(bytes/sizeof(block_iq3_s));
    std::ifstream in(path,std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    in.seekg(gguf_get_data_offset(f)+gguf_get_tensor_offset(f,id));
    in.read(reinterpret_cast<char *>(w.data()),bytes);
    const int blocks = n/256, rows = w.size()/blocks;
    std::vector<float> input(n);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist;
    for (auto & v : input) v = dist(rng);
    std::vector<block_q8_K> x(blocks);
    auto avx = traits("haswell");
    auto ice = traits("icelake");
    ice(GGML_TYPE_Q8_K)->from_float(input.data(),x.data(),n);
    for (const auto & b : x) for (auto v : b.qs)
        if (v == -128) throw std::runtime_error("unexpected Q8_K range");
    auto row = [&](int r) { return w.data()+r*blocks; };
    auto dot = [&](ggml_vec_dot_t f, int r) {
        float y;
        f(n,&y,0,row(r),0,x.data(),0,1);
        return y;
    };
    auto haswell = avx(GGML_TYPE_IQ3_S)->vec_dot;
    auto icelake = ice(GGML_TYPE_IQ3_S)->vec_dot;
    auto vnni = [&](int r) { return iq3_vnni(n,row(r),x.data()); };
    std::vector<float> decoded(n);
    double worst = 0;
    for (int r=0; r<rows; ++r) {
        ggml_get_type_traits(GGML_TYPE_IQ3_S)->to_float(row(r),decoded.data(),n);
        double ref = 0, magnitude = 0;
        for (int j=0; j<n; ++j) {
            double term = double(decoded[j])*x[j/256].d*x[j/256].qs[j%256];
            ref += term;
            magnitude += std::abs(term);
        }
        const float stock = dot(icelake,r), candidate = vnni(r);
        if (stock != candidate) throw std::runtime_error("reduction order changed");
        for (float y : {dot(haswell,r),stock,candidate}) {
            double error = std::abs(ref-y)/(magnitude+1e-12);
            if (!(error < 1e-6)) throw std::runtime_error("dot differs from dequantized reference");
            worst = std::max(worst,error);
        }
    }
    std::cout << "{\"rows_checked\":" << rows << ",\"width\":" << n
              << ",\"max_l1_relative_error\":" << worst << "}\n";
    measure("ggml-haswell",rows,n,bytes,[&](int r){ return dot(haswell,r); });
    measure("ggml-icelake",rows,n,bytes,[&](int r){ return dot(icelake,r); });
    measure("rocketlake-vnni",rows,n,bytes,vnni);
}

int main(int argc,char ** argv) try {
    if (argc != 2) throw std::runtime_error("usage: ram-cpu FIRST_SHARD");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> f(
        gguf_init_from_file(argv[1], {true,nullptr}), gguf_free);
    if (!f) throw std::runtime_error("invalid GGUF");
    omp_set_dynamic(0);
    projection(argv[1],f.get(),"blk.7.ffn_gate_exps.weight");
    projection(argv[1],f.get(),"blk.7.ffn_down_exps.weight");
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
