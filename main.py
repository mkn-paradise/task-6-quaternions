"""
Примеры использования класса Quaternion для поворотов в 3D-пространстве.
"""

import math

from quaternion_task import Quaternion


def main():
    q1 = Quaternion(1, 2, 3, 4)
    q2 = Quaternion(5, 6, 7, 8)
    print(f"q1 = {q1}")
    print(f"q2 = {q2}")
    print(f"q1 + q2 = {q1 + q2}")
    print(f"q1 * q2 = {q1 * q2}")
    print(f"conjugate(q1) = {q1.conjugate()}")
    print(f"norm(q1) = {q1.norm():.4f}")
    print(f"inverse(q1) = {q1.inverse()}")

    print("\n=== Поворот вектора на 90° вокруг оси Z ===")
    q_z90 = Quaternion.from_axis_angle((0, 0, 1), math.pi / 2)
    v = (1, 0, 0)
    rotated = q_z90.rotate_vector(v)
    print(f"Исходный вектор: {v}")
    print(f"После поворота: ({rotated[0]:.4f}, {rotated[1]:.4f}, {rotated[2]:.4f})")

    print("\n=== Композиция поворотов ===")
    q_step1 = Quaternion.from_axis_angle((0, 0, 1), math.pi / 2)
    q_step2 = Quaternion.from_axis_angle((0, 0, 1), math.pi / 2)
    q_combined = q_step2 * q_step1

    v = (1, 0, 0)
    step_by_step = q_step2.rotate_vector(q_step1.rotate_vector(v))
    direct = q_combined.rotate_vector(v)
    print(f"Два последовательных поворота на 90°: {tuple(round(c, 4) for c in step_by_step)}")
    print(f"Один комбинированный кватернион:      {tuple(round(c, 4) for c in direct)}")

    print("\n=== Поворот вокруг произвольной оси ===")
    q_arbitrary = Quaternion.from_axis_angle((1, 1, 1), math.pi / 3)
    v = (2, -1, 3)
    rotated = q_arbitrary.rotate_vector(v)
    print(f"Исходный вектор: {v}")
    print(f"После поворота на 60° вокруг (1,1,1): {tuple(round(c, 4) for c in rotated)}")


if __name__ == "__main__":
    main()


