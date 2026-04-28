/**
 * llm-engine — C++/HIP inference, no PyTorch dependency.
 *
 * Usage: ./llm-engine --model-path /path/to/model --prompt "Hello" --max-tokens 50
 */

#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"
#include "generate.h"
#include "memory.h"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <chrono>

struct CliArgs {
    std::string model_path;
    std::string prompt = "What is gravity?";
    int max_tokens = 50;
    bool greedy = true;
    float temperature = 0.6f;
    int top_k = 50;
    float top_p = 0.9f;
};

static CliArgs parse_args(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model-path") == 0 && i + 1 < argc) {
            args.model_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            args.prompt = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            args.max_tokens = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--greedy") == 0) {
            args.greedy = true;
        } else if (strcmp(argv[i], "--sample") == 0) {
            args.greedy = false;
        } else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            args.temperature = std::stof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            args.top_k = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            args.top_p = std::stof(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s --model-path PATH [options]\n", argv[0]);
            printf("  --model-path PATH    HuggingFace model directory\n");
            printf("  --prompt TEXT        Input prompt\n");
            printf("  --max-tokens N       Max tokens to generate (default: 50)\n");
            printf("  --greedy             Greedy decoding (default)\n");
            printf("  --sample             Temperature + top-k/top-p sampling\n");
            printf("  --temperature F      Sampling temperature (default: 0.6)\n");
            printf("  --top-k N            Top-k (default: 50)\n");
            printf("  --top-p F            Nucleus sampling threshold (default: 0.9)\n");
            exit(0);
        }
    }
    if (args.model_path.empty()) {
        fprintf(stderr, "Error: --model-path is required\n");
        exit(1);
    }
    return args;
}

int main(int argc, char** argv) {
    CliArgs args = parse_args(argc, argv);

    printf("========================================\n");
    printf(" LLM Inference Engine (C++/HIP)\n");
    printf("========================================\n");

    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    printf("GPU: %s (%.1f GB VRAM)\n", prop.name, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Architecture: %s\n", prop.gcnArchName);
    printf("Model: %s\n", args.model_path.c_str());
    printf("========================================\n\n");

    MemoryManager mem;

    printf("[1/4] Loading config...\n");
    ModelConfig config = load_config(args.model_path);
    config.print();

    printf("\n[2/4] Loading weights (BF16 -> FP16)...\n");
    auto t0 = std::chrono::high_resolution_clock::now();
    ModelWeights weights = load_weights(args.model_path, config, mem);
    auto t1 = std::chrono::high_resolution_clock::now();
    printf("  Loaded in %.1f seconds\n",
           std::chrono::duration<double>(t1 - t0).count());

    printf("\n[3/4] Loading tokenizer...\n");
    Tokenizer tokenizer(args.model_path);

    printf("\n[4/4] Initializing model...\n");
    Model model(config, std::move(weights), mem);

    printf("\nGPU memory used: %.2f GB\n", mem.bytes_allocated() / (1024.0 * 1024.0 * 1024.0));
    printf("\n========================================\n");
    printf("Prompt: %s\n", args.prompt.c_str());
    printf("========================================\n\n");

    std::vector<int> prompt_ids = tokenizer.encode(args.prompt);
    printf("Tokens: %zu\n", prompt_ids.size());

    SamplingConfig sconfig;
    sconfig.max_new_tokens = args.max_tokens;
    sconfig.greedy = args.greedy;
    sconfig.temperature = args.temperature;
    sconfig.top_k = args.top_k;
    sconfig.top_p = args.top_p;

    GenerationStats stats;

    printf("\nGenerating...\n---\n");

    std::vector<int> output_ids = generate(
        model, prompt_ids, tokenizer.eos_token_id(), sconfig, stats,
        [&](int token_id) {
            std::string piece = tokenizer.decode({token_id});
            printf("%s", piece.c_str());
            fflush(stdout);
        }
    );

    printf("\n---\n\n");
    printf("========================================\n");
    printf("  Tokens: %d\n", stats.tokens_generated);
    printf("  TTFT:   %.1f ms\n", stats.ttft_ms);
    printf("  TPOT:   %.2f ms\n", stats.tpot_ms);
    printf("  Speed:  %.1f tok/s\n", stats.tokens_per_second);
    printf("  Total:  %.1f ms\n", stats.total_time_ms);
    printf("  VRAM:   %.2f GB\n", mem.bytes_allocated() / (1024.0 * 1024.0 * 1024.0));
    printf("========================================\n");

    std::string full_text = tokenizer.decode(output_ids);
    printf("\nFull output:\n%s\n", full_text.c_str());

    return 0;
}
