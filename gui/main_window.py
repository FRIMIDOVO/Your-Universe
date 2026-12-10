from PyQt5.QtWidgets import QApplication, QMainWindow
from PyQt5.QtGui import QIcon
from gui.designs.design import Ui_MainWindow
from gui.graphic_page import GraphicPage
from bin.universe_py import Universe
import queue
import math
from scipy.spatial.transform import Rotation as R


import random
import numpy as np
def spawn_rotating_cluster(
    u: Universe,
    count: int,
    mass: float,
    radius: float,
    omega: float,
    dm: bool = False
):
    for _ in range(count):
        r = radius * math.sqrt(random.random())
        phi = random.uniform(0.0, 2.0 * math.pi)

        x = r * math.cos(phi)
        y = r * math.sin(phi)
        z = random.gauss(0.0, radius * 0.02)

        vx = -omega * y
        vy = omega * x
        vz = 0.0

        u.add_particle(x, y, z, vx, vy, vz, mass, dm)


class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)

        # Страницы графиков
        self.graphic_page = GraphicPage(self, self.graphicsView_density, self.graphicsView_rot_curve)

        self.setWindowIcon(QIcon("gui/designs/galaxy.ico"))

        # Безопасная очередь команд
        self.command_queue = queue.Queue()  # (<name>, args)

        # Configs
        self.checkBox_calculate.toggled.connect(lambda flag: self.command_queue.put(("switch_calculate", flag)))
        self.checkBox_render.toggled.connect(lambda flag: self.command_queue.put(("switch_render", flag)))

        # Основные физические параметры
        self.horizontalSlider_G.valueChanged.connect(lambda val: self.command_queue.put(("set_G", val)))
        self.horizontalSlider_dt.valueChanged.connect(lambda val: self.command_queue.put(("set_dt", val)))
        self.horizontalSlider_epsilon.valueChanged.connect(lambda val: self.command_queue.put(("set_epsilon", val)))

        # SPH Configs
        self.horizontalSlider_h.valueChanged.connect(lambda val: self.command_queue.put(("set_h", val)))
        self.horizontalSlider_stiffness.valueChanged.connect(lambda val: self.command_queue.put(("set_stiffness", val)))
        self.horizontalSlider_rest_density.valueChanged.connect(lambda val: self.command_queue.put(("set_rest_density", val)))
        self.horizontalSlider_max_density.valueChanged.connect(lambda val: self.command_queue.put(("set_max_density", val)))
        self.horizontalSlider_alpha.valueChanged.connect(lambda val: self.command_queue.put(("set_alpha", val)))
        self.horizontalSlider_beta.valueChanged.connect(lambda val: self.command_queue.put(("set_beta", val)))
        self.horizontalSlider_gamma.valueChanged.connect(lambda val: self.command_queue.put(("set_gamma", val)))

        # Simulation
        self.pushButton_spawn.clicked.connect(lambda: self.command_queue.put(("spawn_cluster", None)))
        self.pushButton_reset.clicked.connect(lambda: self.command_queue.put(("clear_all", None)))

        # Save / Load
        self.pushButton_load.clicked.connect(self.pushButton_load_clicked)
        self.pushButton_save.clicked.connect(self.pushButton_save_clicked)

        self.show()

    def process_commands(self, u: Universe):
        """Обрабатываем всю очередь команд"""
        while not self.command_queue.empty():
            cmd, *args = self.command_queue.get()

            if hasattr(self, cmd) and callable(getattr(self, cmd)):
                getattr(self, cmd)(u, *args)

    def update_configs(self, u: Universe):
        """Принудительно обновляет все настройки в движке"""
        # Кладем их в очередь
        self.command_queue.put(("switch_calculate", self.checkBox_calculate.isChecked()))
        self.command_queue.put(("switch_render", self.checkBox_render.isChecked()))
        self.command_queue.put(("set_dt", self.horizontalSlider_dt.value()))

        self.command_queue.put(("set_h", self.horizontalSlider_h.value()))
        self.command_queue.put(("set_G", self.horizontalSlider_G.value()))
        self.command_queue.put(("set_epsilon", self.horizontalSlider_epsilon.value()))

        self.command_queue.put(("set_stiffness", self.horizontalSlider_stiffness.value()))
        self.command_queue.put(("set_rest_density", self.horizontalSlider_rest_density.value()))
        self.command_queue.put(("set_alpha", self.horizontalSlider_alpha.value()))
        self.command_queue.put(("set_beta", self.horizontalSlider_beta.value()))
        self.command_queue.put(("set_gamma", self.horizontalSlider_gamma.value()))

        # Сразу же обрабатываем очередь
        self.process_commands(u)

    def window_should_close(self, u: Universe):
        if u.window_should_close():
            self.checkBox_render.setChecked(False)    

    def switch_calculate(self, u: Universe, flag):
        u.switch_calculate(flag)

    def switch_render(self, u: Universe, flag):
        u.switch_render(flag)

    def set_dt(self, u: Universe, val):
        dt_min, dt_max = 0.001, 5.0
        t = (val - 1) / 4999.0
        exponent = math.log10(dt_min) + t * (math.log10(dt_max) - math.log10(dt_min))
        u.set_dt(10 ** exponent / 10)

    def set_h(self, u: Universe, val):
        # Например, от 0.1 до 10.0 (val от 1 до 100)
        h = 0.1 + (val - 1) / 99.0 * 9.9
        u.set_h(h)

    # Основные физические параметры
    def set_G(self, u: Universe, val):
        u.set_G(val / 100.0)

    def set_epsilon(self, u: Universe, val):
        u.set_epsilon(val / 1000.0)

    # SPH Configs
    def set_stiffness(self, u: Universe, val):
        u.set_stiffness(val / 10.0)

    def set_rest_density(self, u: Universe, val):
        u.set_rest_density(val / 10.0)

    def set_max_density(self, u: Universe, val):
        u.set_max_density(val / 10.0)

    def set_alpha(self, u: Universe, val):
        u.set_alpha(val / 100.0)

    def set_beta(self, u: Universe, val):
        u.set_beta(val / 100.0)

    def set_gamma(self, u: Universe, val):
        u.set_gamma(val / 100.0)

    def clear_all(self, u: Universe, _):
        u.clear_all()

    def spawn_cluster(self, u: Universe, _):
    # Барионное вещество
        spawn_rotating_cluster(
            u,
            self.spinBox_b_count.value(),
            self.doubleSpinBox_b_mass.value(),
            self.spinBox_b_spawn_r.value(),
            self.spinBox_b_omega.value(),
            False
        )

        # Тёмная материя
        spawn_rotating_cluster(
            u,
            self.spinBox_dm_count.value(),
            self.doubleSpinBox_dm_mass.value(),
            self.spinBox_dm_spawn_r.value(),
            self.spinBox_dm_omega.value(),
            True
        )

    # Save / Load
    def pushButton_load_clicked(self):
        rx = self.doubleSpinBox_rot_x.value()
        ry = self.doubleSpinBox_rot_y.value()
        rz = self.doubleSpinBox_rot_z.value()
        rot = R.from_euler('XYZ', [rx, ry, rz], degrees=True)
        rotation_matrix = rot.as_matrix()
        args = (
            self.lineEdit_save_dir.text(),
            self.checkBox_normal.isChecked(),
            self.doubleSpinBox_dpx.value(),
            self.doubleSpinBox_dpy.value(),
            self.doubleSpinBox_dpz.value(),
            self.doubleSpinBox_dvx.value(),
            self.doubleSpinBox_dvy.value(),
            self.doubleSpinBox_dvz.value(),
            rotation_matrix
        )
        self.command_queue.put(("load_cluster", *args))

    def load_cluster(self, u: Universe, *args):
        u.load_cluster(*args)

    def pushButton_save_clicked(self):
        path = self.lineEdit_save_dir.text()
        self.command_queue.put(("save_cluster", path))

    def save_cluster(self, u: Universe, path):
        u.save_cluster(path)
