#pragma once

#include <CL/cl.h>

class OpenCLManager;

// ============================================================================
//  Решатель SPH (баротропная модель)
//  Расчёт идёт последовательно, запуском двух ядер
//  (calculate_density_pressure_sph, calculate_forces_sph):
//  расчёт плотностей и давлений, расчёт гидродинамических сил.
//  
//  В ядра передаются ускорения, координаты, скорости, массы, частиц, также
//  буферы для записи плотностей и давлений, данные о хэш-сетке, кол-во частиц
//  и физические константы:
//  радиус сглаживания SPH-ядра, жёсткость газа, плотность покоя,
//  параметры искусственной вязкости (линейный и квадратичный члены),
//  показатель адиабаты.
// ============================================================================
class SPHSolver {
public:
    explicit SPHSolver(OpenCLManager& clm);
    ~SPHSolver() = default;

    // Защита от копирования
    SPHSolver(const SPHSolver&) = delete;
    SPHSolver& operator=(const SPHSolver&) = delete;

    void solve(
        cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,    // Ускорения
        cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,    // Координаты частиц
        cl_mem d_velX, cl_mem d_velY, cl_mem d_velZ,    // Скорости частиц
        cl_mem d_mass,  cl_mem d_is_dark,               // Массы и тип материи
        cl_mem d_density, cl_mem d_pressure,            // Плотности и давления

        cl_mem unique_keys, cl_mem sorted_indices,      // Данные о хэш-сетке
        cl_mem cell_start, cl_mem cell_count,
        int n_uniq, int offset, float inv_cell_size,

        float h,                                        // Радиус сглаживания SPH-ядра
        float stiffness,                                // Жёсткость газа
        float rest_density,                             // Плотность покоя
        float alpha,                                    // Параметр искусственной вязкости (линейный член)
        float beta,                                     // Параметр искусственной вязкости (квадратичный член)
        float gamma,                                    // Показатель адиабаты
        int N                                           // Кол-во частиц
    );

private:
    OpenCLManager& clm_;
    cl_kernel kernel_density_pressure_ = nullptr;   // ядро расчёта плотностей и давлений
    cl_kernel kernel_forces_           = nullptr;   // ядро расчёта гидродинамических сил
};