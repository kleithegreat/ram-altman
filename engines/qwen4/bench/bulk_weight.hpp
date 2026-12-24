#pragma once
#include "ggml-backend.h"
#include <cstring>

static inline bool expert_weight(const ggml_tensor * t) {
    return t && std::strstr(t->name, ".ffn_") && std::strstr(t->name, "_exps.weight") &&
           !std::strstr(t->name, "moe_cache.");
}
