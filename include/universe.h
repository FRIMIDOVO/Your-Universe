#pragma once

#include <filesystem>
#include <memory>       // для std::unique_ptr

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

    // Переключение состояний рендера, расчёта
    void switch_render(bool flag);
    void switch_calculate(bool flag) { physics.calculate = flag; }

    // Delta time
    void set_dt(float dt) { physics.dt = dt; }

    // SPH
    void set_h(float h) { physics.h = h; engine.update_cell_size(); }

    bool window_should_close() const { return IsWindowReady() && WindowShouldClose(); }

    float get_time() const { return engine.get_time(); }

    void clear_all() { engine.clear_all(); }
    void engine_step() { if (physics.calculate) engine.step(); }
    void render();

    void add_particle(
        float m,
        float t,
        float px, float py, float pz,
        float vx, float vy, float vz,
        bool dm
    );

    void spawn_cluster(
        int   b_count,  float b_mass,  float t,
        float b_spawn_r, float b_rotation,
        int   dm_count, float dm_mass,
        float dm_spawn_r, float dm_rotation
    );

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