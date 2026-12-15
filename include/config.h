#pragma once

#include <cstddef>

struct VisualizerConfig {
    // Вкл/выкл рендер
    bool render = true;

    // Параметры окна и рендеринга
    int window_width = 800;
    int window_height = 800;
    int target_fps = 1000;

    std::size_t max_particles = 500'000;
};

struct PhysicsConfig {
    // Вкл/выкл расчёт физики
    bool calculate = true;

    // Дельта время
    float dt = 0.005f;

    // Gravity
    float G = 1.0f;
    float epsilon = 0.01f;

    // SPH
    float h = 0.1f;
    float stiffness = 3.0f;
    float rest_density = 1000.0f;
    float alpha = 1.0f;
    float beta = 2.0f;
    float gamma = 1.6666667f;

    std::size_t max_particles = 500'000;
};