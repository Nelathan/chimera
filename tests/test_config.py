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

