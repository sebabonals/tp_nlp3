import pytest
from pydantic import ValidationError

from app.config import Settings, load_config
from app.schemas import AnalyzeRequest, Proposal, compute_risk_reward


def test_config_loads_yaml(config):
    assert config.rag.top_final == 4
    assert config.rag.rrf_k == 60
    assert "get_market_data" in config.tools.allowlist
    assert config.policy.disclaimer


def test_env_overrides_min_rr():
    s = Settings(_env_file=None, min_risk_reward=3.0)
    assert load_config(settings=s).policy.min_risk_reward == 3.0


def test_api_key_set():
    assert Settings(_env_file=None, api_keys=" a, b ,,").api_key_set == {"a", "b"}


def test_risk_reward_computed_in_code():
    p = Proposal(decision="long", entry=100, stop_loss=90, take_profit=125, risk_reward=99,
                 confidence="media", rationale="x", sources=["tool:get_market_data"])
    assert p.risk_reward == 2.5 == compute_risk_reward(100, 90, 125)


def test_long_requires_prices():
    with pytest.raises(ValidationError):
        Proposal(decision="long", entry=100, confidence="baja", rationale="x")


def test_no_operar_clears_prices():
    p = Proposal(decision="no_operar", entry=1, stop_loss=1, take_profit=1, confidence="baja", rationale="x")
    assert p.entry is None and p.risk_reward is None


def test_request_forbids_extra_fields():
    with pytest.raises(ValidationError):
        AnalyzeRequest(query="btc", admin=True)
