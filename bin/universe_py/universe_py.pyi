from pathlib import Path
from typing import Tuple

import numpy as np
import numpy.typing as npt


class Universe:
    def __init__(self) -> None: ...

    # === Simulation ===
    def engine_step(self) -> None: ...
    def clear_all(self) -> None: ...
    def delete_dm(self) -> None: ...
    def render(self) -> None: ...

    # === Configuration ===
    def set_dt(self, dt: float) -> None: ...
    def switch_render(self, flag: bool) -> None: ...
    def switch_calculate(self, flag: bool) -> None: ...

    # === SPH configs ===
    def set_h(self, h: float) -> None: ...

    # === Particles ===
    def spawn_cluster(
        self,
        b_count: int,
        b_mass: float,
        temperature: float,
        b_spawn_r: float,
        b_omega: float,
        dm_count: int,
        dm_mass: float,
        dm_spawn_r: float,
        dm_omega: float,
    ) -> None: ...

    def add_particle(
        self,
        m: float,
        t: float,
        px: float, py: float, pz: float,
        vx: float, vy: float, vz: float,
        dm: bool
    ) -> None: ...

    def get_particle_count(self) -> Tuple[int, int]:
        """Returns (baryon_count, dark_matter_count)"""
        ...

    # === State ===
    def get_time(self) -> float: ...
    def window_should_close(self) -> bool: ...

    # === Save / Load ===
    def save_cluster(self, save: str | Path = ...) -> None: ...

    def load_cluster(
        self,
        save: str | Path = ...,
        normal: bool = ...,
        dpx: float = ...,
        dpy: float = ...,
        dpz: float = ...,
        dvx: float = ...,
        dvy: float = ...,
        dvz: float = ...,
        rot: npt.ArrayLike | None = ...,
    ) -> None: ...

    # === Analysis ===
    def density_profile(
        self,
        bin_r: npt.NDArray[np.float32],
        b_density: npt.NDArray[np.float32],
        dm_density: npt.NDArray[np.float32],
    ) -> None: ...

    def rotation_curve(
        self,
        r_b: npt.NDArray[np.float32],
        b_tang_vel: npt.NDArray[np.float32],
        r_dm: npt.NDArray[np.float32],
        dm_tang_vel: npt.NDArray[np.float32],
    ) -> None: ...