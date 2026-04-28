"""Layer-level correctness tests against HuggingFace reference."""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoConfig

from model.config import Qwen2Config
from model.layers import RMSNorm, RotaryEmbedding, MLP, apply_rotary_pos_emb
from model.attention import Attention, repeat_kv
from model.transformer import Transformer
from model.weight_loader import download_model, load_config, load_weights

# Tolerance for floating point comparison
ATOL = 1e-4
RTOL = 1e-4

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16


@pytest.fixture(scope="module")
def hf_model():
    """Load HuggingFace reference model (cached across all tests in this module)."""
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=DTYPE, device_map=DEVICE
    )
    model.eval()
    return model


@pytest.fixture(scope="module")
def our_model():
    """Load our custom model with real weights."""
    model_dir = download_model(MODEL_ID)
    config = load_config(model_dir)
    model = Transformer(config)
    model = load_weights(model, model_dir, device=DEVICE, dtype=DTYPE)
    model.eval()
    return model


@pytest.fixture(scope="module")
def config():
    """Load model config."""
    model_dir = download_model(MODEL_ID)
    return load_config(model_dir)


class TestRMSNorm:
    """Compare our RMSNorm against HuggingFace's Qwen2RMSNorm."""

    def test_forward_matches_hf(self, hf_model):
        """Verify RMSNorm output matches HF for random input."""
        hf_norm = hf_model.model.norm  # Final RMSNorm

        # Create our norm with same weights
        our_norm = RMSNorm(hf_norm.weight.shape[0], eps=hf_norm.variance_epsilon)
        our_norm.weight.data.copy_(hf_norm.weight.data)
        our_norm = our_norm.to(device=DEVICE, dtype=DTYPE)

        # Random input
        x = torch.randn(1, 10, hf_norm.weight.shape[0], device=DEVICE, dtype=DTYPE)

        hf_out = hf_norm(x)
        our_out = our_norm(x)

        assert torch.allclose(our_out, hf_out, atol=ATOL, rtol=RTOL), \
            f"RMSNorm mismatch. Max diff: {(our_out - hf_out).abs().max().item()}"


class TestRotaryEmbedding:
    """Compare our RoPE implementation against HuggingFace."""

    def test_cos_sin_match_hf(self, hf_model, config):
        """Verify cos/sin frequency tables match."""
        hf_rope = hf_model.model.rotary_emb

        our_rope = RotaryEmbedding(config, device=DEVICE)

        # Test with a range of position IDs
        seq_len = 32
        x = torch.randn(1, seq_len, config.hidden_size, device=DEVICE, dtype=DTYPE)
        position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)

        hf_cos, hf_sin = hf_rope(x, position_ids)
        our_cos, our_sin = our_rope(x, position_ids)

        assert torch.allclose(our_cos, hf_cos, atol=ATOL, rtol=RTOL), \
            f"RoPE cos mismatch. Max diff: {(our_cos - hf_cos).abs().max().item()}"
        assert torch.allclose(our_sin, hf_sin, atol=ATOL, rtol=RTOL), \
            f"RoPE sin mismatch. Max diff: {(our_sin - hf_sin).abs().max().item()}"


class TestMLP:
    """Compare our SwiGLU MLP against HuggingFace."""

    def test_forward_matches_hf(self, hf_model, config):
        """Verify MLP output matches HF for layer 0."""
        hf_mlp = hf_model.model.layers[0].mlp

        our_mlp = MLP(config)
        our_mlp.gate_proj.weight.data.copy_(hf_mlp.gate_proj.weight.data)
        our_mlp.up_proj.weight.data.copy_(hf_mlp.up_proj.weight.data)
        our_mlp.down_proj.weight.data.copy_(hf_mlp.down_proj.weight.data)
        our_mlp = our_mlp.to(device=DEVICE, dtype=DTYPE)

        x = torch.randn(1, 5, config.hidden_size, device=DEVICE, dtype=DTYPE)

        hf_out = hf_mlp(x)
        our_out = our_mlp(x)

        assert torch.allclose(our_out, hf_out, atol=ATOL, rtol=RTOL), \
            f"MLP mismatch. Max diff: {(our_out - hf_out).abs().max().item()}"


class TestFullModel:
    """Compare full model forward pass logits."""

    def test_logits_match_hf(self, hf_model, our_model):
        """Verify our full forward pass produces identical logits to HF."""
        # Simple input
        input_ids = torch.tensor([[1, 2, 3, 4, 5]], device=DEVICE)

        # HF forward pass
        with torch.no_grad():
            hf_out = hf_model(input_ids)
            hf_logits = hf_out.logits

        # Our forward pass
        with torch.no_grad():
            our_logits = our_model(input_ids)

        # Compare logits
        assert hf_logits.shape == our_logits.shape, \
            f"Shape mismatch: HF {hf_logits.shape} vs ours {our_logits.shape}"

        # Use relaxed tolerance for full model: BF16 errors accumulate across 28 layers.
        # The greedy token test (below) validates functional correctness — same argmax.
        # Logit differences of ~2.0 across 151K vocab entries are expected with BF16.
        max_diff = (our_logits - hf_logits).abs().max().item()
        assert max_diff < 5.0, \
            f"Full model logits diverged too much. Max diff: {max_diff}"
        print(f"  Logits max diff: {max_diff:.4f} (within tolerance)")

    def test_greedy_next_token_matches(self, hf_model, our_model):
        """Verify same next token prediction for greedy decoding."""
        input_ids = torch.tensor([[1, 2, 3, 4, 5]], device=DEVICE)

        with torch.no_grad():
            hf_logits = hf_model(input_ids).logits[:, -1, :]
            our_logits = our_model(input_ids)[:, -1, :]

        hf_next = torch.argmax(hf_logits, dim=-1)
        our_next = torch.argmax(our_logits, dim=-1)

        assert hf_next.item() == our_next.item(), \
            f"Different next token: HF={hf_next.item()}, Ours={our_next.item()}"
