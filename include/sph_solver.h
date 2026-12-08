#pragma once
#include "opencl_manager.h"


// ============================================================================
//  
// ============================================================================
class SPHSolver {
public:
    explicit SPHSolver(OpenCLManager& clm);
    ~SPHSolver() = default;

    // Защита от копирования
    SPHSolver(const SPHSolver&) = delete;
    SPHSolver& operator=(const SPHSolver&) = delete;

    void solve(
        cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,            // Ускорения для записи
        cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,            // Координаты
        cl_mem d_velX, cl_mem d_velY, cl_mem d_velZ,            // Скорости
        cl_mem d_mass,  cl_mem d_is_dark,                       // Массы и тип матери
        cl_mem d_density, cl_mem d_pressure,                    // Плотности, давления

        cl_mem unique_keys, cl_mem sorted_indices,              // Данные о хэш-сетке
        cl_mem cell_start, cl_mem cell_count,
        int n_uniq, int offset, float inv_cell_size,

        float h,                                                // Радиус сглаживания ядра
        float stiffness,                                        // тын тын тын всё это там...
        float rest_density,
        float alpha,
        float beta,
        float gamma,
        int N                                                   // Кол-во частиц
    );

private:
    OpenCLManager& clm_;
};