#pragma once

#include <string>
#include <vector>
#include <unordered_map>

// BPE tokenizer — reads HuggingFace tokenizer.json directly.
// Supports Qwen2/Qwen3 (tiktoken-based BPE). No external deps.

class Tokenizer {
public:
    Tokenizer(const std::string& model_dir);

    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& token_ids) const;

    int eos_token_id() const { return eos_id_; }
    int bos_token_id() const { return bos_id_; }
    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }

private:
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<int, std::string> id_to_token_;

    struct MergePair { std::string first, second; };
    std::vector<MergePair> merges_;
    std::unordered_map<std::string, int> merge_ranks_;

    int eos_id_ = 151645;
    int bos_id_ = 151643;

    std::vector<std::string> bpe_encode(const std::string& word) const;
};
