#include "tokenizer.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <stdexcept>
#include <cstdio>
#include <limits>

using json = nlohmann::json;

Tokenizer::Tokenizer(const std::string& model_dir) {
    std::string tok_path = model_dir + "/tokenizer.json";
    std::ifstream f(tok_path);
    if (!f.is_open())
        throw std::runtime_error("Cannot open tokenizer: " + tok_path);

    printf("  Parsing %s...\n", tok_path.c_str());
    json tok_json = json::parse(f);

    if (tok_json.contains("model") && tok_json["model"].contains("vocab")) {
        auto& vocab = tok_json["model"]["vocab"];
        for (auto& [token, id] : vocab.items()) {
            int token_id = id.get<int>();
            token_to_id_[token] = token_id;
            id_to_token_[token_id] = token;
        }
    }

    if (tok_json.contains("added_tokens")) {
        for (auto& at : tok_json["added_tokens"]) {
            std::string content = at["content"].get<std::string>();
            int id = at["id"].get<int>();
            token_to_id_[content] = id;
            id_to_token_[id] = content;

            if (content.find("endoftext") != std::string::npos) {
                eos_id_ = id;
                bos_id_ = id;
            }
            if (content.find("im_end") != std::string::npos)
                eos_id_ = id;
        }
    }

    if (tok_json.contains("model") && tok_json["model"].contains("merges")) {
        auto& merges = tok_json["model"]["merges"];
        int priority = 0;
        for (auto& merge_entry : merges) {
            std::string first, second;
            if (merge_entry.is_string()) {
                std::string m = merge_entry.get<std::string>();
                size_t space_pos = m.find(' ');
                if (space_pos == std::string::npos) continue;
                first = m.substr(0, space_pos);
                second = m.substr(space_pos + 1);
            } else if (merge_entry.is_array() && merge_entry.size() == 2) {
                first = merge_entry[0].get<std::string>();
                second = merge_entry[1].get<std::string>();
            } else {
                continue;
            }
            MergePair mp;
            mp.first = first;
            mp.second = second;
            merges_.push_back(mp);
            merge_ranks_[first + " " + second] = priority++;
        }
    }

    printf("  Tokenizer: %zu vocab, %zu merges, EOS=%d\n",
           token_to_id_.size(), merges_.size(), eos_id_);
}

std::vector<std::string> Tokenizer::bpe_encode(const std::string& word) const {
    if (word.empty()) return {};

    std::vector<std::string> tokens;
    for (char c : word)
        tokens.push_back(std::string(1, c));

    while (tokens.size() > 1) {
        int best_idx = -1;
        int best_rank = std::numeric_limits<int>::max();

        for (size_t i = 0; i < tokens.size() - 1; i++) {
            std::string pair_key = tokens[i] + " " + tokens[i + 1];
            auto it = merge_ranks_.find(pair_key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx < 0) break;

        tokens[best_idx] = tokens[best_idx] + tokens[best_idx + 1];
        tokens.erase(tokens.begin() + best_idx + 1);
    }
    return tokens;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    std::string remaining = text;

    // Greedy longest-match, fallback to BPE on single chars
    while (!remaining.empty()) {
        bool found = false;
        int max_len = std::min(static_cast<int>(remaining.size()), 32);

        for (int len = max_len; len >= 1; len--) {
            auto it = token_to_id_.find(remaining.substr(0, len));
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
                remaining = remaining.substr(len);
                found = true;
                break;
            }
        }
        if (!found) {
            auto bpe_tokens = bpe_encode(remaining.substr(0, 1));
            for (auto& bt : bpe_tokens) {
                auto it = token_to_id_.find(bt);
                if (it != token_to_id_.end())
                    ids.push_back(it->second);
            }
            remaining = remaining.substr(1);
        }
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& token_ids) const {
    std::string result;
    for (int id : token_ids) {
        auto it = id_to_token_.find(id);
        if (it != id_to_token_.end()) {
            std::string s = it->second;
            // Revert BPE byte mappings
            size_t pos = 0;
            while ((pos = s.find("\xC4\xA0", pos)) != std::string::npos) {
                s.replace(pos, 2, " "); pos++;
            }
            pos = 0;
            while ((pos = s.find("\xC4\x8A", pos)) != std::string::npos) {
                s.replace(pos, 2, "\n"); pos++;
            }
            result += s;
        }
    }
    return result;
}
