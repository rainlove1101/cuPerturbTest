"""Public API with lazily loaded optional CUDA entry points."""

from __future__ import annotations

from importlib import import_module

from .anytime import (
    AnytimeBCState,
    anytime_bc_p_value,
    by_rejections,
    select_h_for_by_resolution,
)
from .conditional_bernoulli import (
    ConditionalBernoulliDiagnostics,
    exponential_tilt,
    sample_conditional_bernoulli,
    sample_conditional_bernoulli_indices,
    sample_donor_block_conditional,
    sample_donor_block_conditional_indices,
)
from .diagnostics import DenominatorDiagnostics, InvalidDenominatorError
from .philox import (
    derive_philox_key,
    low_moi_reservoirs_cpu,
    philox4x32_10_words,
    philox_uniforms,
)
from .scheduler import ChunkPlan, MemoryBudgetError, plan_high_moi_chunks, plan_low_moi_chunks

__version__ = "0.2.6"

_LAZY_GPU = {
    "DonorConditionalInference": (".donor_inference", "DonorConditionalInference"),
    "full_score_chunked": (".cupy_full_score", "full_score_chunked"),
    "full_score_fused_indices": (".raw_fused_score", "full_score_fused_indices"),
    "full_score_philox_crt_streaming": (
        ".raw_philox_crt", "full_score_philox_crt_streaming"
    ),
    "full_score_philox_permutation": (
        ".raw_philox_permutation", "full_score_philox_permutation"
    ),
    "full_score_grouped_philox_crt": (".grouped_crt", "full_score_grouped_philox_crt"),
    "full_score_donor_conditional_streaming": (
        ".raw_donor_conditional", "full_score_donor_conditional_streaming"
    ),
    "generate_donor_block_conditional_indices_gpu": (
        ".raw_donor_conditional", "generate_donor_block_conditional_indices_gpu"
    ),
}


def __getattr__(name: str):
    if name not in _LAZY_GPU:
        raise AttributeError(name)
    module_name, attribute = _LAZY_GPU[name]
    try:
        value = getattr(import_module(module_name, __name__), attribute)
    except ModuleNotFoundError as error:
        if error.name == "cupy":
            raise RuntimeError(
                "This entry point requires the 'gpu' extra and a compatible NVIDIA CUDA runtime"
            ) from error
        raise
    globals()[name] = value
    return value

__all__ = [
    "__version__",
    "full_score_chunked",
    "full_score_fused_indices",
    "full_score_philox_crt_streaming",
    "full_score_philox_permutation",
    "full_score_grouped_philox_crt",
    "full_score_donor_conditional_streaming",
    "generate_donor_block_conditional_indices_gpu",
    "DonorConditionalInference",
    "DenominatorDiagnostics",
    "InvalidDenominatorError",
    "ConditionalBernoulliDiagnostics",
    "exponential_tilt",
    "sample_conditional_bernoulli",
    "sample_conditional_bernoulli_indices",
    "sample_donor_block_conditional",
    "sample_donor_block_conditional_indices",
    "ChunkPlan",
    "MemoryBudgetError",
    "plan_high_moi_chunks",
    "plan_low_moi_chunks",
    "AnytimeBCState",
    "anytime_bc_p_value",
    "by_rejections",
    "select_h_for_by_resolution",
    "derive_philox_key",
    "philox4x32_10_words",
    "philox_uniforms",
    "low_moi_reservoirs_cpu",
]
