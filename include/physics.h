#pragma once

#include "config.h"
#include "data_storage.h"
#include "opencl_manager.h"
#include "spatial_grid.h"
#include "nbody_solver.h"
#include "sph_solver.h"

class PhysicsEngine {
public:
    explicit PhysicsEngine(PhysicsConfig& physics);

    // Добавление частицы
    void add_particle(
        float px, float py, float pz,
        float vx, float vy, float vz,
        float m,
        bool dm
    );

    // Очистка
    void clear_all() { data_storage.clear(); }

    // Шаг симуляции
    void step();

    // Время вселенной
    float get_time() const noexcept { return time; }
    void set_time(float t) noexcept { time = t; }

    size_t get_particles_count() const { return data_storage.get_current_particles(); }
    size_t get_count_baryons() { return data_storage.get_current_baryons(); }
    size_t get_count_dark() { return data_storage.get_current_dark(); }

    // Константная ссылка на данные расчёта
    const CpuBuffers& get_cpu_buffers() {
        return data_storage.get_cpu_buffers();
    }

    // Обновление размера хэш-сетки
    void update_cell_size() {
        spatial_grid.set_cell_size(physics.h * 2.0f);
    }

private:
    PhysicsConfig& physics;

    // OpenCL
    OpenCLManager opencl_manager;

    // Расчётные системы
    SpatialGrid spatial_grid;
    NBodySolver nbody_solver;
    SPHSolver sph_solver;

    // Хранилище данных
    DataStorage data_storage;

    float time = 0.0f;
};