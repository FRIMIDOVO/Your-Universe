#pragma once

#include "units.h"


struct VisualizerConfig {
    // Вкл/выкл рендер
    bool render = true;

    // Параметры окна и рендеринга
    int window_width = 800;
    int window_height = 800;
    int target_fps = 200;

    // Диапазон значений для конвертации в цвета
    float range_min = SIM_MIN_U;
    float range_max = (SIM_R * 100000.0f) / (SIM_MU * (SIM_GAMMA - 1));
};

struct PhysicsConfig {
    // Вкл/выкл расчёт физики
    bool calculate = true;

    // Дельта время
    float dt = 0.005f;

    // SPH
    float h = 0.1f;

    int max_particles = 500'000;
};