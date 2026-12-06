#include "physics.h"
#include "data_storage.h"
#include "units.h"

#include <algorithm>
#include <stdexcept>

#include <iostream>

// ============================================================
// Конструктор
// ============================================================
PhysicsEngine::PhysicsEngine(PhysicsConfig& physics)
    : physics(physics),
      opencl_manager(),
      spatial_grid(opencl_manager),
      nbody_solver(opencl_manager),
      sph_solver(opencl_manager),
      data_storage(opencl_manager)
{
    spatial_grid.set_cell_size(physics.h * 2);
    data_storage.initialize(physics.max_particles);
}

// ============================================================
// Добавление частицы
// ============================================================
void PhysicsEngine::add_particle(
    float m, float u,
    float px, float py, float pz,
    float vx, float vy, float vz,
    bool dm
) {
    uint8_t is_dm = dm ? 1 : 0;
    data_storage.add(
        px, py, pz,
        vx, vy, vz, 
        m, u, is_dm
    );
}

// ============================================================
// Основной шаг симуляции
// ============================================================
void PhysicsEngine::step() {
    // Получаем доступ к кадру вычислений
    CpuBuffers& data = data_storage.get_cpu_buffers();
    GpuBuffers& gpu = data_storage.get_gpu_buffers();
    
    const size_t N = data_storage.get_current_particles();
    if (N == 0) return;

    const float dt = physics.dt;
    const float half_dt = dt * 0.5f;

    // ========================================================
    // Первый kick + drift (Leapfrog)
    // ========================================================
    for (size_t i = 0; i < N; ++i) {
        data.velX[i] += data.accX[i] * half_dt;
        data.velY[i] += data.accY[i] * half_dt;
        data.velZ[i] += data.accZ[i] * half_dt;

        data.posX[i] += data.velX[i] * dt;
        data.posY[i] += data.velY[i] * dt;
        data.posZ[i] += data.velZ[i] * dt;

        data.energy[i] += data.energy_delta[i] * half_dt;
        if (data.energy[i] < SIM_MIN_U) {
            data.energy[i] = SIM_MIN_U; // минимальное значение
        }
    }

    // Сбрасываем ускорения и дельты энергий для нового расчёта сил
    std::fill(data.accX.begin(), data.accX.end(), 0.0f);
    std::fill(data.accY.begin(), data.accY.end(), 0.0f);
    std::fill(data.accZ.begin(), data.accZ.end(), 0.0f);
    std::fill(data.energy_delta.begin(), data.energy_delta.end(), 0.0f);

    // ========================================================
    // Загрузка CPU -> GPU
    // ========================================================
    data_storage.upload_to_gpu();

    // ========================================================
    // Гравитация (OpenCL)
    // ========================================================
    nbody_solver.solve(
        gpu.d_accX, gpu.d_accY, gpu.d_accZ,
        gpu.d_posX, gpu.d_posY, gpu.d_posZ,
        gpu.d_mass,
        static_cast<int>(N)
    );

    
    // ========================================================
    // Построение пространственной сетки (CPU)
    // ========================================================
    spatial_grid.build(data.posX, data.posY, data.posZ, data.is_dark, N);

    // ========================================================
    // SPH (OpenCL)
    // ========================================================
    sph_solver.solve(
        gpu.d_accX, gpu.d_accY, gpu.d_accZ,
        gpu.d_posX, gpu.d_posY, gpu.d_posZ,
        gpu.d_velX, gpu.d_velY, gpu.d_velZ,
        gpu.d_mass, gpu.d_is_dark,
        gpu.d_energy, gpu.d_energy_delta,
        gpu.d_density, gpu.d_pressure, gpu.d_sound_speed,
        spatial_grid.getUniqueKeys(),
        spatial_grid.getSortedIndices(),
        spatial_grid.getCellStart(),
        spatial_grid.getCellCount(),
        spatial_grid.getNumUniqueCells(),
        spatial_grid.getOffset(),
        spatial_grid.getInvCellSize(),
        static_cast<int>(N),
        physics.h
    );
    

    // ========================================================
    // Ожидание очереди GPU и выгрузка результатов (acc, energy_delta)
    // ========================================================
    opencl_manager.finish_queue();
    data_storage.download_from_gpu();

    // ========================================================
    // Второй kick (Leapfrog)
    // ========================================================
    for (size_t i = 0; i < N; ++i) {
        data.velX[i] += data.accX[i] * half_dt;
        data.velY[i] += data.accY[i] * half_dt;
        data.velZ[i] += data.accZ[i] * half_dt;

        data.energy[i] += data.energy_delta[i] * half_dt;
        if (data.energy[i] < SIM_MIN_U) {
            data.energy[i] = SIM_MIN_U; // минимальное значение
        }
    }

    time += dt;
}