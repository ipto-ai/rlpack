import pyarrow as pa
import pytest

from bench.token_writer import SMALL_GROUP, check_training, choose_group
from rlpack.core import GROUP


def batch(prompts, logprob=-0.5):
    return pa.record_batch(
        {
            "tokens": pa.array([[p, i] for i, p in enumerate(prompts)], pa.list_(pa.uint32())),
            "prompt_length": pa.array([1] * len(prompts), pa.uint32()),
            "logprobs": pa.array([[logprob]] * len(prompts), pa.list_(pa.float32())),
        }
    )


def test_only_distinct_prompts_trigger_small_groups():
    # The completion is unique in every row, even for the shared prompt.
    assert choose_group(batch([3] * (2 * SMALL_GROUP))) == GROUP
    assert choose_group(batch(range(2 * SMALL_GROUP))) == SMALL_GROUP
    assert choose_group(batch(range(16))) == GROUP


def test_compare_training_across_group_boundaries():
    source = batch(range(5))
    parts = [source.slice(0, 3), source.slice(3)]
    check_training(source, parts)
    with pytest.raises(AssertionError):
        check_training(source, parts[:1])
    with pytest.raises(AssertionError):
        check_training(source, reversed(parts))


def test_log_probability_comparison_is_bitwise():
    positive, negative = batch([3], 0.0), batch([3], -0.0)
    assert positive.equals(negative)
    with pytest.raises(AssertionError):
        check_training(positive, [negative])
