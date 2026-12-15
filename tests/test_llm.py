import pytest

from dsal.llm import LiteLLMModel


@pytest.mark.parametrize(
    "options",
    [
        {"model": "  "},
        {"temperature": -0.1},
        {"temperature": float("nan")},
        {"temperature": True},
        {"timeout_s": 0},
        {"timeout_s": float("inf")},
        {"retries": -1},
        {"retries": True},
        {"retries": 1.5},
        {"max_tokens": -1},
        {"max_tokens": True},
        {"max_tokens": 10.5},
    ],
)
def test_model_rejects_invalid_configuration(options):
    with pytest.raises(ValueError):
        LiteLLMModel(**options)


def test_model_accepts_zero_retries_and_unset_token_cap():
    model = LiteLLMModel(model="test-provider/model", retries=0, max_tokens=None)

    assert model.name == "test-provider/model"
    assert model.retries == 0
    assert model.max_tokens is None


def test_model_keeps_zero_token_cap_as_disabled():
    model = LiteLLMModel(model="test-provider/model", max_tokens=0)

    assert model.max_tokens == 0
