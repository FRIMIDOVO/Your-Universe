from bin.universe_py import Universe
import math
import random
from itertools import product


# Вспомогательные функции
def random_points_in_sphere(n, radius, offset=0.0):
    """n точек равномерно по объёму шара радиуса radius."""
    pts = []
    for _ in range(n):
        u = random.random()
        v = random.random()
        theta = 2 * math.pi * u
        phi = math.acos(2 * v - 1)
        r = radius * (random.random() ** (1.0 / 3.0))
        x = r * math.sin(phi) * math.cos(theta) + offset
        y = r * math.sin(phi) * math.sin(theta) + offset
        z = r * math.cos(phi) + offset
        pts.append((x, y, z))
    return pts


def jitter(val, sigma):
    """Добавляет нормальный разброс к числу."""
    return val + random.gauss(0, sigma) if sigma else val


def scenario_test(universe,
    n_baryons=20, n_dm=21,
    w_baryons=2,  w_dm=2,
    mass_baryons_total=1.0,
    mass_dm_total=5.0,
    radius_baryons=5.0,
    radius_dm=5.0,
    temp_baryons=0.1,
    temp_dm=0.1,
    seed=None,
):
    """Равномерное распределение и твердотельное вращение"""

    if seed is not None:
        random.seed(seed)

    # ---------- БАРИОНЫ ----------
    if n_baryons:
        m_b = mass_baryons_total / n_baryons
        for x, y, z in random_points_in_sphere(n_baryons, radius_baryons):
            vx = jitter(-w_baryons * y, temp_baryons)
            vy =  jitter(w_baryons * x, temp_baryons)
            vz = jitter(0.0, temp_baryons)
            universe.add_particle(x, y, z, vx, vy, vz, m_b, False)

    # ---------- ТЁМНАЯ МАТЕРИЯ ----------
    if n_dm:
        m_dm = mass_dm_total / n_dm
        for x, y, z in random_points_in_sphere(n_dm, radius_dm):
            vx = jitter(-w_dm * y, temp_dm)
            vy =  jitter(w_dm * x, temp_dm)
            vz = jitter(0.0, temp_dm)
            universe.add_particle(x, y, z, vx, vy, vz, m_dm, True)