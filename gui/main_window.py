from PyQt5.QtWidgets import QApplication, QMainWindow
from PyQt5.QtGui import QIcon
from gui.graphic_page import GraphicPage
from gui.designs.design import Ui_MainWindow
from bin.universe_py import Universe
import queue
import gui.scenarios as scenarios
import math
from scipy.spatial.transform import Rotation as R


def log_scale(val: float, max_slider: float, min_val: float, max_val: float) -> float:
    """Универсальная функция перевода в логарифмический масштаб"""
    if min_val <= 0:
        raise ValueError("min_val must be > 0 for log scale")

    log_ratio = math.log(max_val / min_val)

    t = val / max_slider
    return min_val * math.exp(log_ratio * t)


class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowIcon(QIcon("gui/designs/galaxy.ico"))

        self.graphic_page = GraphicPage(self, self.graphicsView_density, self.graphicsView_rot_curve)

        # Безопасная очередь команд
        self.command_queue = queue.Queue()  # (<name>, args)

        # Коннекты
        self.bindings = [
            (self.doubleSpinBox_gravity,       self.set_G),
            (self.doubleSpinBox_epsilon,       self.set_epsilon),
            (self.doubleSpinBox_h,             self.set_h),
            (self.doubleSpinBox_stiffness,     self.set_stiffness),
            (self.doubleSpinBox_rest_density,  self.set_rest_density),
            (self.doubleSpinBox_alpha,         self.set_alpha),
            (self.doubleSpinBox_beta,          self.set_beta),
            (self.doubleSpinBox_gamma,         self.set_gamma),
            (self.horizontalSlider_delta_time, self.set_dt),
            (self.checkBox_calculating,        self.switch_calculate),
            (self.checkBox_rendering,          self.switch_render)
        ]

        # Автоматически подключаем все сигналы
        for widget, func in self.bindings:
            signal = widget.toggled if hasattr(widget, "toggled") else widget.valueChanged
            signal.connect(lambda val, f=func: self.command_queue.put((f.__name__, val)))

        bind_button = lambda butt, func: butt.clicked.connect(lambda: self.command_queue.put((func.__name__, None)))
        bind_button(self.pushButton_spawn, self.spawn_pressed)
        bind_button(self.pushButton_clear_all, self.clear_pressed)

        self.configs_idx = 0

        self.show()

    def spawn_pressed(self, u, _):
        args = (
            self.spinBox_n_baryons.value(), self.spinBox_n_dm.value(),
            self.doubleSpinBox_w_baryons.value(), self.doubleSpinBox_w_dm.value(),
            self.doubleSpinBox_m_baryons.value(), self.doubleSpinBox_m_dm.value(),
            self.doubleSpinBox_r_baryons.value(), self.doubleSpinBox_r_dm.value(),
            self.doubleSpinBox_t_baryons.value(), self.doubleSpinBox_t_dm.value(),
            self.spinBox_spawn_seed.value() if self.spinBox_spawn_seed.value() != 0 else None
        )
        self.command_queue.put(("spawn", args))

    def spawn(self, u: Universe, args):
        scenarios.scenario_test(u, *args)

    def clear_pressed(self, u, _):
        self.command_queue.put(("clear_all", None))

    def process_commands(self, u: Universe):
        """Обрабатываем всю очередь команд"""
        while not self.command_queue.empty():
            cmd, *args = self.command_queue.get()

            if hasattr(self, cmd) and callable(getattr(self, cmd)):
                getattr(self, cmd)(u, *args)

    def update_configs(self, u: Universe):
        """Принудительно обновляет все настройки в движке"""
        for widget, func in self.bindings:
            val = widget.isChecked() if hasattr(widget, "isChecked") else widget.value()
            self.command_queue.put((func.__name__, val))

        self.process_commands(u)

    def window_should_close(self, u: Universe):
        """Нажат ли крестик для закрытия окна"""
        if u.window_should_close():
            self.checkBox_rendering.setChecked(False)

    def update_world_time(self, u: Universe):
        if self.tabWidget.currentIndex() == self.configs_idx:
            world_time: float = u.get_time()
            self.label_world_time.setText(str(world_time))

    def switch_calculate(self, u: Universe, flag):
        """Вкл/выкл расчёт на шаге физики"""
        u.switch_calculate(flag)

    def switch_render(self, u: Universe, flag):
        """Вкл/выкл отрисовка на шаге рендера"""
        u.switch_render(flag)

    def set_dt(self, u: Universe, val):
        """Дельта время"""
        dt = log_scale(val, 1000, 0.01, 1.0)
        u.set_dt(dt)

    def set_h(self, u: Universe, val):
        """Радиус сглаживания гидродинамики"""
        u.set_h(val)

    def set_G(self, u: Universe, val):
        """Гравитационная постоянная"""
        u.set_G(val)

    def set_epsilon(self, u: Universe, val):
        """Сглаживание гравитации"""
        u.set_epsilon(val)

    def set_stiffness(self, u: Universe, val):
        """Жёсткость газа"""
        u.set_stiffness(val)

    def set_rest_density(self, u: Universe, val):
        """Плостность покоя"""
        u.set_rest_density(val)

    def set_alpha(self, u: Universe, val):
        """Искусственная вязкость"""
        u.set_alpha(val)

    def set_beta(self, u: Universe, val):
        """Искусственная вязкость"""
        u.set_beta(val)

    def set_gamma(self, u: Universe, val):
        """Адиабата"""
        u.set_gamma(val)

    def clear_all(self, u: Universe, _):
        """Удалить все частицы"""
        u.clear_all()
