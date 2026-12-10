#pragma once

#include <filesystem>
#include <memory>

#include "physics.h" 
#include "visualizer.h"
#include "config.h"
#include "galaxy_saver.h"


class Universe {
public:
    Universe() :
        physics(),
        viz(),
        engine(physics) {}
    ~Universe() = default;

    // Visualizer
    void switch_render(bool flag);
    bool window_should_close() const { return IsWindowReady() && WindowShouldClose(); }
    void render();

    // Physics
    void switch_calculate(bool flag) { physics.calculate = flag; }
    void set_dt(float dt) { physics.dt = dt; }
    void set_G(float g) { physics.G = g; }
    void set_epsilon(float eps) { physics.epsilon = eps; }
    float get_time() const { return engine.get_time(); }
    void clear_all() { engine.clear_all(); }
    void engine_step() { if (physics.calculate) engine.step(); }

    // SPH
    void set_h(float h) { physics.h = h; engine.update_cell_size(); }
    void set_stiffness(float stiff) { physics.stiffness = stiff; }
    void set_rest_density(float rd) { physics.rest_density = rd; }
    void set_max_density(float md) { viz.range_max = md; } 
    void set_alpha(float alpha) { physics.alpha = alpha; }
    void set_beta(float beta) { physics.beta = beta; }
    void set_gamma(float gamma) { physics.gamma = gamma; }
    
    void add_particle(
        float px, float py, float pz,
        float vx, float vy, float vz,
        float m, bool dm
    );

    std::pair<size_t, size_t> get_particle_count();

    // Сохранение и удаление вселенных
    void save_cluster(const std::filesystem::path& save = {});
    void load_cluster(
        const std::filesystem::path& save = {},
        const bool normal = false,
        const float dpx = 0.0f, const float dpy = 0.0f, const float dpz = 0.0f,
        const float dvx = 0.0f, const float dvy = 0.0f, const float dvz = 0.0f,
        const float rot[3][3] = nullptr
    );

    // Анализ данных для графиков
    void density_profile(float* bin_r, float* b_density, float* dm_density);
    void rotation_curve(float* r_b, float* b_tang_vel, float* r_dm, float* dm_tang_vel);

private:
    // Конфиги
    PhysicsConfig physics;
    VisualizerConfig viz;

    // Движок
    PhysicsEngine engine;

    // Визуализатор
    std::unique_ptr<Visualizer> visualizer = nullptr;
};