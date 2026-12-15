from bin.universe_py import Universe
import math
import random
from itertools import product


# Вспомогательная функция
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


def scenario_test(universe,
    n_baryons=20, n_dm=21,
    w_baryons=2,  w_dm=2,
    mass_baryons_total=1.0,
    mass_dm_total=5.0,
    radius_baryons=5.0,
    radius_dm=5.0,
    seed=None,
):
    """Тестовый сценарий: ровно n частиц каждого типа в шаре,
    с контролем суммарной массы каждого типа."""

    if seed is not None:
        random.seed(seed)

    # ---------- БАРИОНЫ ----------
    m_b = mass_baryons_total / n_baryons
    for x, y, z in random_points_in_sphere(n_baryons, radius_baryons):
        vx = -w_baryons * y
        vy =  w_baryons * x
        vz = 0.0
        universe.add_particle(x, y, z, vx, vy, vz, m_b, False)

    # ---------- ТЁМНАЯ МАТЕРИЯ ----------
    m_dm = mass_dm_total / n_dm
    for x, y, z in random_points_in_sphere(n_dm, radius_dm):
        vx = -w_dm * y
        vy =  w_dm * x
        vz = 0.0
        universe.add_particle(x, y, z, vx, vy, vz, m_dm, True)