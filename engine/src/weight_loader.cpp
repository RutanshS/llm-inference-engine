#include "weight_loader.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <filesystem>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

using json = nlohmann::json;
namespace fs = std::filesystem;

// BF16 → FP16 via FP32 intermediate
static inline uint16_t bf16_to_fp16_bits(uint16_t bf16) {
    uint32_t fp32_bits = static_cast<uint32_t>(bf16) << 16;
    float f;
    std::memcpy(&f, &fp32_bits, 4);

    uint32_t sign = (fp32_bits >> 31) & 0x1;
    int32_t exponent = ((fp32_bits >> 23) & 0xFF) - 127;
    uint32_t mantissa = fp32_bits & 0x7FFFFF;

    uint16_t fp16_val;
    if (exponent > 15)
        fp16_val = (sign << 15) | (0x1F << 10);          // overflow → inf
    else if (exponent < -14)
        fp16_val = (sign << 15);                           // underflow → zero
    else
        fp16_val = (sign << 15) | ((exponent + 15) << 10) | (mantissa >> 13);

    return fp16_val;
}

// --- Config ---

ModelConfig ModelConfig::from_json(const std::string& config_path) {
    std::ifstream f(config_path);
    if (!f.is_open())
        throw std::runtime_error("Cannot open config: " + config_path);

    json j = json::parse(f);
    ModelConfig c;
    c.num_hidden_layers = j.value("num_hidden_layers", 28);
    c.hidden_size = j.value("hidden_size", 1536);
    c.num_attention_heads = j.value("num_attention_heads", 12);
    c.num_key_value_heads = j.value("num_key_value_heads", 2);
    c.head_dim = j.value("head_dim", c.hidden_size / c.num_attention_heads);
    c.intermediate_size = j.value("intermediate_size", 8960);
    c.vocab_size = j.value("vocab_size", 151936);
    c.max_position_embeddings = j.value("max_position_embeddings", 131072);
    c.rms_norm_eps = j.value("rms_norm_eps", 1e-6f);
    c.rope_theta = j.value("rope_theta", 10000.0f);
    c.attention_bias = j.value("attention_bias", true);

    // Detect GPTQ quantization
    fs::path model_dir = fs::path(config_path).parent_path();
    fs::path quant_cfg = model_dir / "quantize_config.json";
    if (fs::exists(quant_cfg)) {
        std::ifstream qf(quant_cfg);
        json qj = json::parse(qf);
        c.is_quantized = true;
        c.quant_bits = qj.value("bits", 4);
        c.quant_group_size = qj.value("group_size", 128);
    }

    return c;
}

void ModelConfig::print() const {
    printf("  Layers: %d\n", num_hidden_layers);
    printf("  Hidden: %d, Heads: %dQ/%dKV (groups=%d)\n",
           hidden_size, num_attention_heads, num_key_value_heads, num_kv_groups());
    printf("  Head dim: %d, Intermediate: %d, Vocab: %d\n",
           head_dim, intermediate_size, vocab_size);
    if (is_quantized)
        printf("  Quantized: GPTQ INT%d (group_size=%d)\n", quant_bits, quant_group_size);
    printf("  Attention bias: %s\n", attention_bias ? "yes" : "no");
}

ModelConfig load_config(const std::string& model_dir) {
    return ModelConfig::from_json(model_dir + "/config.json");
}

// --- Safetensors parsing ---

struct SafetensorsMeta {
    std::string name;
    std::string dtype_str;
    std::vector<int64_t> shape;
    size_t data_offset_begin;
    size_t data_offset_end;
};

struct SafetensorsFile {
    int fd;
    void* mmap_ptr;
    size_t file_size;
    size_t header_size;
    const char* data_start;
    std::vector<SafetensorsMeta> tensors;
};

static SafetensorsFile open_safetensors(const std::string& path) {
    SafetensorsFile sf = {};

    sf.fd = open(path.c_str(), O_RDONLY);
    if (sf.fd < 0) throw std::runtime_error("Cannot open: " + path);

    struct stat st;
    fstat(sf.fd, &st);
    sf.file_size = st.st_size;

    sf.mmap_ptr = mmap(nullptr, sf.file_size, PROT_READ, MAP_PRIVATE, sf.fd, 0);
    if (sf.mmap_ptr == MAP_FAILED) {
        close(sf.fd);
        throw std::runtime_error("mmap failed: " + path);
    }

    uint64_t header_len;
    std::memcpy(&header_len, sf.mmap_ptr, 8);
    sf.header_size = header_len;

    std::string header_json(static_cast<const char*>(sf.mmap_ptr) + 8, header_len);
    json header = json::parse(header_json);
    sf.data_start = static_cast<const char*>(sf.mmap_ptr) + 8 + header_len;

    for (auto& [name, info] : header.items()) {
        if (name == "__metadata__") continue;
        SafetensorsMeta meta;
        meta.name = name;
        meta.dtype_str = info["dtype"].get<std::string>();
        meta.shape = info["shape"].get<std::vector<int64_t>>();
        auto offsets = info["data_offsets"].get<std::vector<size_t>>();
        meta.data_offset_begin = offsets[0];
        meta.data_offset_end = offsets[1];
        sf.tensors.push_back(std::move(meta));
    }
    return sf;
}

static void close_safetensors(SafetensorsFile& sf) {
    if (sf.mmap_ptr && sf.mmap_ptr != MAP_FAILED)
        munmap(sf.mmap_ptr, sf.file_size);
    if (sf.fd >= 0) close(sf.fd);
    sf.mmap_ptr = nullptr;
    sf.fd = -1;
}

// --- Weight name → slot mapping ---

struct WeightMapping {
    int layer_idx;
    std::string field;  // e.g. "q_proj", "q_proj.qweight", "q_norm"
};

static WeightMapping parse_weight_name(const std::string& name) {
    WeightMapping m = {-1, ""};

    if (name == "model.embed_tokens.weight") { m.field = "embed_tokens"; }
    else if (name == "model.norm.weight") { m.field = "final_norm"; }
    else if (name == "lm_head.weight") { m.field = "lm_head"; }
    else if (name.find("model.layers.") == 0) {
        size_t dot1 = 13;
        size_t dot2 = name.find('.', dot1);
        m.layer_idx = std::stoi(name.substr(dot1, dot2 - dot1));

        std::string rest = name.substr(dot2 + 1);

        // GPTQ tensor suffixes: .qweight, .qzeros, .scales, .g_idx
        if (rest.find("self_attn.q_proj.qweight") != std::string::npos) m.field = "q_proj.qweight";
        else if (rest.find("self_attn.q_proj.qzeros") != std::string::npos) m.field = "q_proj.qzeros";
        else if (rest.find("self_attn.q_proj.scales") != std::string::npos) m.field = "q_proj.scales";
        else if (rest.find("self_attn.q_proj.g_idx") != std::string::npos) m.field = "q_proj.g_idx";
        else if (rest.find("self_attn.k_proj.qweight") != std::string::npos) m.field = "k_proj.qweight";
        else if (rest.find("self_attn.k_proj.qzeros") != std::string::npos) m.field = "k_proj.qzeros";
        else if (rest.find("self_attn.k_proj.scales") != std::string::npos) m.field = "k_proj.scales";
        else if (rest.find("self_attn.k_proj.g_idx") != std::string::npos) m.field = "k_proj.g_idx";
        else if (rest.find("self_attn.v_proj.qweight") != std::string::npos) m.field = "v_proj.qweight";
        else if (rest.find("self_attn.v_proj.qzeros") != std::string::npos) m.field = "v_proj.qzeros";
        else if (rest.find("self_attn.v_proj.scales") != std::string::npos) m.field = "v_proj.scales";
        else if (rest.find("self_attn.v_proj.g_idx") != std::string::npos) m.field = "v_proj.g_idx";
        else if (rest.find("self_attn.o_proj.qweight") != std::string::npos) m.field = "o_proj.qweight";
        else if (rest.find("self_attn.o_proj.qzeros") != std::string::npos) m.field = "o_proj.qzeros";
        else if (rest.find("self_attn.o_proj.scales") != std::string::npos) m.field = "o_proj.scales";
        else if (rest.find("self_attn.o_proj.g_idx") != std::string::npos) m.field = "o_proj.g_idx";
        else if (rest.find("mlp.gate_proj.qweight") != std::string::npos) m.field = "gate_proj.qweight";
        else if (rest.find("mlp.gate_proj.qzeros") != std::string::npos) m.field = "gate_proj.qzeros";
        else if (rest.find("mlp.gate_proj.scales") != std::string::npos) m.field = "gate_proj.scales";
        else if (rest.find("mlp.gate_proj.g_idx") != std::string::npos) m.field = "gate_proj.g_idx";
        else if (rest.find("mlp.up_proj.qweight") != std::string::npos) m.field = "up_proj.qweight";
        else if (rest.find("mlp.up_proj.qzeros") != std::string::npos) m.field = "up_proj.qzeros";
        else if (rest.find("mlp.up_proj.scales") != std::string::npos) m.field = "up_proj.scales";
        else if (rest.find("mlp.up_proj.g_idx") != std::string::npos) m.field = "up_proj.g_idx";
        else if (rest.find("mlp.down_proj.qweight") != std::string::npos) m.field = "down_proj.qweight";
        else if (rest.find("mlp.down_proj.qzeros") != std::string::npos) m.field = "down_proj.qzeros";
        else if (rest.find("mlp.down_proj.scales") != std::string::npos) m.field = "down_proj.scales";
        else if (rest.find("mlp.down_proj.g_idx") != std::string::npos) m.field = "down_proj.g_idx";
        // QK-Norm
        else if (rest == "self_attn.q_norm.weight") m.field = "q_norm";
        else if (rest == "self_attn.k_norm.weight") m.field = "k_norm";
        // FP16 weights (Qwen2 path)
        else {
            if (rest.size() > 7 && rest.substr(rest.size() - 7) == ".weight")
                rest = rest.substr(0, rest.size() - 7);

            if      (rest == "self_attn.q_proj") m.field = "q_proj";
            else if (rest == "self_attn.k_proj") m.field = "k_proj";
            else if (rest == "self_attn.v_proj") m.field = "v_proj";
            else if (rest == "self_attn.o_proj") m.field = "o_proj";
            else if (rest == "self_attn.q_proj.bias") m.field = "q_bias";
            else if (rest == "self_attn.k_proj.bias") m.field = "k_bias";
            else if (rest == "self_attn.v_proj.bias") m.field = "v_bias";
            else if (rest == "mlp.gate_proj") m.field = "gate_proj";
            else if (rest == "mlp.up_proj") m.field = "up_proj";
            else if (rest == "mlp.down_proj") m.field = "down_proj";
            else if (rest == "input_layernorm") m.field = "input_layernorm";
            else if (rest == "post_attention_layernorm") m.field = "post_attention_layernorm";
        }
    }
    return m;
}

// --- Tensor loaders ---

static Tensor load_tensor_fp16(const SafetensorsMeta& meta, const char* data_start, MemoryManager& mem) {
    const char* src = data_start + meta.data_offset_begin;
    int64_t numel = 1;
    for (auto d : meta.shape) numel *= d;

    Tensor t = mem.allocate(meta.shape, DType::FP16);

    if (meta.dtype_str == "BF16") {
        std::vector<uint16_t> fp16_buf(numel);
        const uint16_t* bf16_data = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < numel; i++)
            fp16_buf[i] = bf16_to_fp16_bits(bf16_data[i]);
        copy_to_device(t, fp16_buf.data(), numel * 2);
    } else if (meta.dtype_str == "F16") {
        copy_to_device(t, src, meta.data_offset_end - meta.data_offset_begin);
    } else if (meta.dtype_str == "F32") {
        std::vector<uint16_t> fp16_buf(numel);
        const float* f32_data = reinterpret_cast<const float*>(src);
        for (int64_t i = 0; i < numel; i++) {
            uint32_t bits;
            std::memcpy(&bits, &f32_data[i], 4);
            uint32_t sign = (bits >> 31) & 0x1;
            int32_t exp = ((bits >> 23) & 0xFF) - 127;
            uint32_t man = bits & 0x7FFFFF;
            uint16_t fp16;
            if (exp > 15) fp16 = (sign << 15) | (0x1F << 10);
            else if (exp < -14) fp16 = (sign << 15);
            else fp16 = (sign << 15) | ((exp + 15) << 10) | (man >> 13);
            fp16_buf[i] = fp16;
        }
        copy_to_device(t, fp16_buf.data(), numel * 2);
    } else {
        throw std::runtime_error("Unsupported dtype for FP16 load: " + meta.dtype_str);
    }
    return t;
}

static Tensor load_tensor_int32(const SafetensorsMeta& meta, const char* data_start, MemoryManager& mem) {
    const char* src = data_start + meta.data_offset_begin;
    size_t nbytes = meta.data_offset_end - meta.data_offset_begin;

    Tensor t = mem.allocate(meta.shape, DType::INT32);
    copy_to_device(t, src, nbytes);
    return t;
}

// Assign GPTQ sub-tensor to the right QuantizedLinearWeights slot
static void assign_quant_field(QuantizedLinearWeights& qw, const std::string& suffix,
                                Tensor& t, const SafetensorsMeta& meta) {
    if (suffix == "qweight") {
        qw.qweight = t;
        // qweight shape is (in/pack, out) — derive dimensions
        int pack_factor = 8; // 4-bit packing
        qw.in_features = static_cast<int>(meta.shape[0]) * pack_factor;
        qw.out_features = static_cast<int>(meta.shape[1]);
    } else if (suffix == "qzeros") {
        qw.qzeros = t;
    } else if (suffix == "scales") {
        qw.scales = t;
    } else if (suffix == "g_idx") {
        qw.g_idx = t;
    }
}

// --- Public API ---

size_t ModelWeights::total_bytes() const {
    size_t total = embed_tokens.nbytes() + final_norm.nbytes() + lm_head.nbytes();
    for (auto& l : layers) {
        // FP16 weights
        total += l.q_proj.nbytes() + l.k_proj.nbytes() + l.v_proj.nbytes() + l.o_proj.nbytes();
        total += l.q_bias.nbytes() + l.k_bias.nbytes() + l.v_bias.nbytes();
        total += l.input_layernorm.nbytes() + l.post_attention_layernorm.nbytes();
        total += l.gate_proj.nbytes() + l.up_proj.nbytes() + l.down_proj.nbytes();
        // QK-Norm
        total += l.q_norm.nbytes() + l.k_norm.nbytes();
        // GPTQ weights
        auto add_quant = [&](const QuantizedLinearWeights& q) {
            total += q.qweight.nbytes() + q.qzeros.nbytes() + q.scales.nbytes() + q.g_idx.nbytes();
        };
        add_quant(l.q_proj_q); add_quant(l.k_proj_q); add_quant(l.v_proj_q); add_quant(l.o_proj_q);
        add_quant(l.gate_proj_q); add_quant(l.up_proj_q); add_quant(l.down_proj_q);
    }
    return total;
}

ModelWeights load_weights(const std::string& model_dir, const ModelConfig& config, MemoryManager& mem) {
    ModelWeights weights;
    weights.layers.resize(config.num_hidden_layers);

    std::vector<std::string> st_files;
    for (auto& entry : fs::directory_iterator(model_dir)) {
        if (entry.path().extension() == ".safetensors")
            st_files.push_back(entry.path().string());
    }
    std::sort(st_files.begin(), st_files.end());

    if (st_files.empty())
        throw std::runtime_error("No .safetensors files found in " + model_dir);

    int loaded = 0, skipped = 0;

    for (auto& st_path : st_files) {
        printf("  Loading %s...\n", fs::path(st_path).filename().c_str());
        SafetensorsFile sf = open_safetensors(st_path);

        for (auto& meta : sf.tensors) {
            WeightMapping wm = parse_weight_name(meta.name);
            if (wm.field.empty()) { skipped++; continue; }

            // Determine whether this is a GPTQ tensor (int32) or FP16/BF16 tensor
            bool is_gptq_int = (meta.dtype_str == "I32") &&
                               (wm.field.find(".qweight") != std::string::npos ||
                                wm.field.find(".qzeros") != std::string::npos ||
                                wm.field.find(".g_idx") != std::string::npos);

            // scales are FP16 but belong to GPTQ
            bool is_gptq_scales = (wm.field.find(".scales") != std::string::npos);

            // Global tensors
            if (wm.field == "embed_tokens") {
                weights.embed_tokens = load_tensor_fp16(meta, sf.data_start, mem);
            } else if (wm.field == "final_norm") {
                weights.final_norm = load_tensor_fp16(meta, sf.data_start, mem);
            } else if (wm.field == "lm_head") {
                weights.lm_head = load_tensor_fp16(meta, sf.data_start, mem);
            } else if (wm.layer_idx >= 0 && wm.layer_idx < config.num_hidden_layers) {
                auto& lw = weights.layers[wm.layer_idx];

                // GPTQ quantized sub-tensors
                if (is_gptq_int || is_gptq_scales) {
                    Tensor t = is_gptq_int ? load_tensor_int32(meta, sf.data_start, mem)
                                           : load_tensor_fp16(meta, sf.data_start, mem);

                    // Parse "q_proj.qweight" → proj="q_proj", suffix="qweight"
                    size_t dot = wm.field.find('.');
                    std::string proj = wm.field.substr(0, dot);
                    std::string suffix = wm.field.substr(dot + 1);

                    if      (proj == "q_proj")    assign_quant_field(lw.q_proj_q, suffix, t, meta);
                    else if (proj == "k_proj")    assign_quant_field(lw.k_proj_q, suffix, t, meta);
                    else if (proj == "v_proj")    assign_quant_field(lw.v_proj_q, suffix, t, meta);
                    else if (proj == "o_proj")    assign_quant_field(lw.o_proj_q, suffix, t, meta);
                    else if (proj == "gate_proj") assign_quant_field(lw.gate_proj_q, suffix, t, meta);
                    else if (proj == "up_proj")   assign_quant_field(lw.up_proj_q, suffix, t, meta);
                    else if (proj == "down_proj") assign_quant_field(lw.down_proj_q, suffix, t, meta);
                }
                // QK-Norm
                else if (wm.field == "q_norm") {
                    lw.q_norm = load_tensor_fp16(meta, sf.data_start, mem);
                } else if (wm.field == "k_norm") {
                    lw.k_norm = load_tensor_fp16(meta, sf.data_start, mem);
                }
                // Standard FP16 weights
                else {
                    Tensor t = load_tensor_fp16(meta, sf.data_start, mem);
                    if      (wm.field == "q_proj") lw.q_proj = t;
                    else if (wm.field == "k_proj") lw.k_proj = t;
                    else if (wm.field == "v_proj") lw.v_proj = t;
                    else if (wm.field == "o_proj") lw.o_proj = t;
                    else if (wm.field == "q_bias") lw.q_bias = t;
                    else if (wm.field == "k_bias") lw.k_bias = t;
                    else if (wm.field == "v_bias") lw.v_bias = t;
                    else if (wm.field == "gate_proj") lw.gate_proj = t;
                    else if (wm.field == "up_proj") lw.up_proj = t;
                    else if (wm.field == "down_proj") lw.down_proj = t;
                    else if (wm.field == "input_layernorm") lw.input_layernorm = t;
                    else if (wm.field == "post_attention_layernorm") lw.post_attention_layernorm = t;
                }
            }
            loaded++;
        }
        close_safetensors(sf);
    }

    printf("  Loaded %d tensors, skipped %d\n", loaded, skipped);
    printf("  GPU memory: %.2f GB\n", weights.total_bytes() / (1024.0 * 1024.0 * 1024.0));
    return weights;
}
