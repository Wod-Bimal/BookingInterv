import math

import pytest

from app.services.embedding import cosine_similarity, normalize


def test_normalize_gives_unit_length() -> None:
    vector = normalize([3.0, 4.0])
    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0)


def test_normalize_zero_vector_is_unchanged() -> None:
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


def test_cosine_identical_vectors_is_one() -> None:
    assert math.isclose(cosine_similarity([1.0, 2.0], [1.0, 2.0]), 1.0)


def test_cosine_perpendicular_vectors_is_zero() -> None:
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-9)


def test_cosine_requires_same_length() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0])