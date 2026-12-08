"""FuzzyThink: System 1 Mamdani FIS for adaptive reasoning mode & budget control on Qwen3."""

from fuzzythink.client import AnswerResult, FuzzyThinkEngine, answer, build_qwen3_prompt
from fuzzythink.features import (
    CalibrationParams,
    FeatureExtractor,
    classify_domain_risk,
    compute_sequence_entropy,
    compute_token_entropy,
    extract_raw_lexical_features,
)
from fuzzythink.fis import DEFAULT_MF_PARAMS, DEFAULT_RULES, FiredRule, FISResult, MamdaniFIS

__all__ = [
    "AnswerResult",
    "CalibrationParams",
    "DEFAULT_MF_PARAMS",
    "DEFAULT_RULES",
    "FISResult",
    "FeatureExtractor",
    "FiredRule",
    "FuzzyThinkEngine",
    "MamdaniFIS",
    "answer",
    "build_qwen3_prompt",
    "classify_domain_risk",
    "compute_sequence_entropy",
    "compute_token_entropy",
    "extract_raw_lexical_features",
]
