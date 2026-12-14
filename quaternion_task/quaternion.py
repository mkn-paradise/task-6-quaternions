import math

class Quaternion:
    def __init__(self, w, x, y, z):
        def is_valid(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool)

        components = {"w": w, "x": x, "y": y, "z": z}
        
        if any(not is_valid(value) for name, value in components.items()):
            bad = {name: value for name, value in components.items() if not is_valid(value)}
            raise TypeError(
                f"Компоненты должны быть int или float, некорректны: "
                f"{', '.join(f'{n}={v!r} ({type(v).__name__})' for n, v in bad.items())}"
            )
       
        self.w, self.x, self.y, self.z = w, x, y, z
        self._inverse = None

    def __add__(self, other):
        return Quaternion(self.w + other.w, self.x + other.x, self.y + other.y, self.z + other.z)

    def __mul__(self, other):
        if isinstance(other, (int, float)) and not isinstance(other, bool):
            return Quaternion(
                self.w * other,
                self.x * other,
                self.y * other,
                self.z * other,
            )

        if isinstance(other, Quaternion):
            w1, x1, y1, z1 = self.w, self.x, self.y, self.z
            w2, x2, y2, z2 = other.w, other.x, other.y, other.z
            return Quaternion(
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )

        return NotImplemented

    def conjugate(self):
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def norm(self):
        return math.sqrt(self.w**2 + self.x**2 + self.y**2 + self.z**2)


    def inverse(self):
        '''
        Получение вектора, обратного self (self^-1 = ~self / |self|^2), ~self -- сопряженный к self
        '''
        if self._inverse is None:
            n2 = self.w**2 + self.x**2 + self.y**2 + self.z**2
            if abs(n2 - 0) < 1e-12:
                raise ZeroDivisionError("Нельзя обратить кватернион нулевой нормы")
            conj = self.conjugate()
            self._inverse = Quaternion(conj.w / n2, conj.x / n2, conj.y / n2, conj.z / n2)
        return self._inverse

    @classmethod
    def from_axis_angle(cls, axis, angle):
        """
        Создаёт кватернион поворота вокруг оси axis (кортеж из 3 чисел)
        на угол angle.
        """
        ax, ay, az = axis
        norm = math.sqrt(ax**2 + ay**2 + az**2)
        if math.isclose(norm, 0.0, abs_tol=1e-12):
            raise ValueError("Ось поворота не может быть нулевым вектором")
        ax, ay, az = ax / norm, ay / norm, az / norm

        half = angle / 2
        sin_half = math.sin(half)
        return cls(math.cos(half), ax * sin_half, ay * sin_half, az * sin_half)


    def rotate_vector(self, v):
        """
        Поворачивает вектор v = (vx, vy, vz) по формуле v' = q * v * q^-1.
        self предполагается единичным кватернионом поворота
        (но метод корректно работает и с неединичным — за счёт использования inverse()).
        """
        vx, vy, vz = v
        v_quat = Quaternion(0.0, vx, vy, vz)
        result = self * v_quat * self.inverse()
        return (result.x, result.y, result.z)
