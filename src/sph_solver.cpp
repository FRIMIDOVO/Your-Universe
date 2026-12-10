#include "sph_solver.h"

#include "opencl_manager.h"

#include <cstddef>

namespace {
    constexpr const char* name_kernel_density_pressure = "calculate_density_pressure_sph";
    constexpr const char* name_kernel_forces = "calculate_forces_sph";
    constexpr size_t LOCAL_SIZE = 128;
}

SPHSolver::SPHSolver(OpenCLManager& clm)
    : clm_(clm)
{
    kernel_density_pressure_ = clm_.getKernel("sph", name_kernel_density_pressure);
    kernel_forces_ = clm_.getKernel("sph", name_kernel_forces);
}

void SPHSolver::solve(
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
) {
    // Пропускаем расчёт, если не имеет смысла
    if (N <= 1) return;

    // ---------- DENSITY <> PRESSURE ----------
    {
        cl_uint idx = 0;
        auto set_arg = [&](const auto& val) {
            clm_.setKernelArg(
                kernel_density_pressure_,
                name_kernel_density_pressure,
                idx++,
                sizeof(val),
                &val
            );
        };

        set_arg(d_density);
        set_arg(d_pressure);
        set_arg(d_posX); set_arg(d_posY); set_arg(d_posZ);
        set_arg(d_mass); set_arg(d_is_dark);
        set_arg(h); set_arg(stiffness); set_arg(gamma); set_arg(rest_density);
        set_arg(N);
        set_arg(unique_keys); set_arg(sorted_indices);
        set_arg(cell_start);  set_arg(cell_count);
        set_arg(n_uniq); set_arg(offset); set_arg(inv_cell_size);
    }

    // ---------- FORCES ----------
    {
        cl_uint idx = 0;
        auto set_arg = [&](const auto& val) {
            clm_.setKernelArg(
                kernel_forces_,
                name_kernel_forces,
                idx++,
                sizeof(val),
                &val
            );
        };

        set_arg(d_accX); set_arg(d_accY); set_arg(d_accZ);
        set_arg(d_posX); set_arg(d_posY); set_arg(d_posZ);
        set_arg(d_velX); set_arg(d_velY); set_arg(d_velZ);
        set_arg(d_mass); set_arg(d_is_dark);
        set_arg(d_density); set_arg(d_pressure);
        set_arg(h); set_arg(stiffness); set_arg(gamma);
        set_arg(alpha); set_arg(beta); set_arg(rest_density);
        set_arg(N);
        set_arg(unique_keys); set_arg(sorted_indices);
        set_arg(cell_start);  set_arg(cell_count);
        set_arg(n_uniq); set_arg(offset); set_arg(inv_cell_size);
    }

    // Запускаем ядра
    clm_.enqueue(kernel_density_pressure_, name_kernel_density_pressure, static_cast<size_t>(N), LOCAL_SIZE);
    clm_.enqueue(kernel_forces_, name_kernel_forces, static_cast<size_t>(N), LOCAL_SIZE);

    // Не ждём завершения ядра (PhysicsEngine подождёт перед выгрузкой буферов)
}