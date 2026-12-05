#pragma once
#include "opencl_manager.h"


// ============================================================================
//  
// ============================================================================
class SPHSolver {
public:
    explicit SPHSolver(OpenCLManager& manager);
    ~SPHSolver() = default;

    SPHSolver(const SPHSolver&) = delete;
    SPHSolver& operator=(const SPHSolver&) = delete;

    void solve(
        cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,            // Ускорения для записи
        cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,            // Координаты
        cl_mem d_velX, cl_mem d_velY, cl_mem d_velZ,            // Скорости
        cl_mem d_mass,  cl_mem d_is_dark,                       // Массы и тип матери
        cl_mem d_energy, cl_mem d_energy_delta,                 // Энергия
        cl_mem d_density, cl_mem d_pressure,                    // Плотности, давления
        cl_mem d_sound_speed,                                   // Локальные скорости звука

        cl_mem unique_keys, cl_mem sorted_indices,              // Данные о хэш-сетке
        cl_mem cell_start, cl_mem cell_count,
        int n_uniq, int offset, float inv_cell_size,

        int N,                                                  // Кол-во частиц
        float h                                                 // Радиус сглаживания ядра
    );

private:
    OpenCLManager& opencl_manager;
};