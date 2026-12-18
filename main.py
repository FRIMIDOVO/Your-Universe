from PyQt5.QtWidgets import QApplication

from bin.universe_py import Universe
from gui.main_window import MainWindow
from gui.scenarios import *

import threading
import sys
import time


def main():
    universe = Universe()
    gui = MainWindow(); gui.update_configs(universe)

    # scenario_test(
    #     universe,
    #     n_baryons=10000,
    #     n_dm=20000,
    #     w_baryons=0.004,
    #     w_dm=0.00,
    #     mass_baryons_total=0.06,
    #     mass_dm_total=1,
    #     radius_baryons=20,
    #     radius_dm=40,
    #     temp_baryons=0.1,
    #     temp_dm=0.001,
    #     seed=None
    # )


    def main_cycle():
        while True:
            gui.process_commands(universe)
            universe.engine_step()
            universe.render()
            gui.graphic_page.update_curve(universe)
            gui.graphic_page.update_density(universe)
            gui.update_world_time(universe)
            gui.window_should_close(universe)

            time.sleep(0.001)


    main_thr = threading.Thread(target=main_cycle, daemon=True)
    main_thr.start()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    main()
    sys.exit(app.exec_())
