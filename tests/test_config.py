from chimera.config import MODEL_CONFIGS


def test_full_pattern_matches_spec() -> None:
    full = MODEL_CONFIGS["full"]
    assert full.n_layers == 64
    assert len(full.layer_pattern) == full.n_layers
    assert full.layer_pattern[:4] == ("mamba", "mamba", "mamba", "conv_attn")
    assert full.layer_pattern.count("mamba") == 48
    assert full.layer_pattern.count("conv_attn") == 16


def test_proxy_pattern_matches_spec() -> None:
    proxy = MODEL_CONFIGS["proxy"]
    assert proxy.n_layers == 32
    assert len(proxy.layer_pattern) == proxy.n_layers
    assert proxy.layer_pattern.count("mamba") == 24
    assert proxy.layer_pattern.count("conv_attn") == 8


def test_conv_gated_proxy_ablation_config_preserves_shape_budget() -> None:
    proxy = MODEL_CONFIGS["proxy"]
    ablation = MODEL_CONFIGS["proxy-conv-gated"]

    assert proxy.conv_attn.variant == "gqa"
    assert ablation.conv_attn.variant == "conv_gated_gqa"
    assert ablation.vocab_size == proxy.vocab_size
    assert ablation.d_model == proxy.d_model
    assert ablation.layer_pattern == proxy.layer_pattern
    assert ablation.ffn.hidden_dim == proxy.ffn.hidden_dim
    assert ablation.name.endswith("conv-gated")
