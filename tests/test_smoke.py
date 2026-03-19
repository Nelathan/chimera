from chimera.cli import run_smoke


def test_smoke_path_runs_for_proxy() -> None:
    result = run_smoke("proxy")
    assert result["config"] == "chimera-proxy"
    assert result["device"]
    assert result["tensor_sum"] >= 0.0
