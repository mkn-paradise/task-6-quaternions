import math

import pytest

from quaternion_task import Quaternion


def test_addition():
    q1 = Quaternion(1, 2, 3, 4)
    q2 = Quaternion(5, 6, 7, 8)
    result = q1 + q2
    assert (result.w, result.x, result.y, result.z) == (6, 8, 10, 12)


def test_multiplication_basic_units():
    # i * i = -1
    i = Quaternion(0, 1, 0, 0)
    result = i * i
    assert result.w == pytest.approx(-1)
    assert result.x == pytest.approx(0)
    assert result.y == pytest.approx(0)
    assert result.z == pytest.approx(0)


def test_multiplication_ij_equals_k():
    i = Quaternion(0, 1, 0, 0)
    j = Quaternion(0, 0, 1, 0)
    result = i * j
    assert result.w == pytest.approx(0)
    assert result.x == pytest.approx(0)
    assert result.y == pytest.approx(0)
    assert result.z == pytest.approx(1)


def test_multiplication_is_noncommutative():
    i = Quaternion(0, 1, 0, 0)
    j = Quaternion(0, 0, 1, 0)
    ij = i * j
    ji = j * i
    assert ij.z == pytest.approx(1)
    assert ji.z == pytest.approx(-1)


def test_multiplication_by_scalar():
    q = Quaternion(1, 2, 3, 4)
    result = q * 2
    assert (result.w, result.x, result.y, result.z) == (2, 4, 6, 8)


def test_conjugate():
    q = Quaternion(1, 2, 3, 4)
    conj = q.conjugate()
    assert (conj.w, conj.x, conj.y, conj.z) == (1, -2, -3, -4)
    # двойное сопряжение возвращает исходный кватернион
    double_conj = conj.conjugate()
    assert (double_conj.w, double_conj.x, double_conj.y, double_conj.z) == (1, 2, 3, 4)


def test_norm():
    q = Quaternion(1, 2, 2, 0)
    assert q.norm() == pytest.approx(3.0)  # sqrt(1+4+4+0) = 3


def test_inverse_gives_identity():
    q = Quaternion(1, 2, 3, 4)
    identity = q * q.inverse()
    assert identity.w == pytest.approx(1)
    assert identity.x == pytest.approx(0)
    assert identity.y == pytest.approx(0)
    assert identity.z == pytest.approx(0)


def test_inverse_of_zero_norm_raises():
    q = Quaternion(0, 0, 0, 0)
    with pytest.raises(ZeroDivisionError):
        q.inverse()


def test_from_axis_angle_with_zero_axis_raises():
    with pytest.raises(ValueError):
        Quaternion.from_axis_angle((0, 0, 0), math.pi / 2)


def test_rotate_vector_around_z_axis_90_degrees():
    q = Quaternion.from_axis_angle((0, 0, 1), math.pi / 2)
    result = q.rotate_vector((1, 0, 0))
    assert result[0] == pytest.approx(0, abs=1e-9)
    assert result[1] == pytest.approx(1, abs=1e-9)
    assert result[2] == pytest.approx(0, abs=1e-9)


def test_rotate_vector_around_x_axis_180_degrees():
    q = Quaternion.from_axis_angle((1, 0, 0), math.pi)
    result = q.rotate_vector((0, 1, 0))
    assert result[0] == pytest.approx(0, abs=1e-9)
    assert result[1] == pytest.approx(-1, abs=1e-9)
    assert result[2] == pytest.approx(0, abs=1e-9)


def test_rotation_preserves_vector_length():
    q = Quaternion.from_axis_angle((1, 1, 1), math.pi / 3)
    v = (2, -1, 3)
    result = q.rotate_vector(v)
    original_length = math.sqrt(sum(c**2 for c in v))
    rotated_length = math.sqrt(sum(c**2 for c in result))
    assert rotated_length == pytest.approx(original_length)


def test_composition_of_rotations():
    # Поворот вокруг Z на 90°, затем вокруг Z ещё на 90° должен быть эквивалентен
    # одному повороту на 180° вокруг Z
    q1 = Quaternion.from_axis_angle((0, 0, 1), math.pi / 2)
    q2 = Quaternion.from_axis_angle((0, 0, 1), math.pi / 2)
    q_combined = q2 * q1

    v = (1, 0, 0)
    step_by_step = q2.rotate_vector(q1.rotate_vector(v))
    combined = q_combined.rotate_vector(v)

    assert step_by_step[0] == pytest.approx(combined[0], abs=1e-9)
    assert step_by_step[1] == pytest.approx(combined[1], abs=1e-9)
    assert step_by_step[2] == pytest.approx(combined[2], abs=1e-9)

    q180 = Quaternion.from_axis_angle((0, 0, 1), math.pi)
    direct = q180.rotate_vector(v)
    assert combined[0] == pytest.approx(direct[0], abs=1e-9)
    assert combined[1] == pytest.approx(direct[1], abs=1e-9)
    assert combined[2] == pytest.approx(direct[2], abs=1e-9)


def test_invalid_component_type_raises():
    with pytest.raises(TypeError):
        Quaternion("a", 1, 2, 3)


def test_bool_component_raises():
    with pytest.raises(TypeError):
        Quaternion(True, 1, 2, 3)
