#include "sph_solver.h"
#include <stdexcept>
#include <string>

SPHSolver::SPHSolver(OpenCLManager& clm) : clm_(clm) {}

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
    if (N <= 1) return;

    cl_command_queue queue = clm_.getQueue();
    kernel_density_pressure_  = clm_.getKernel("sph", "calculate_density_pressure_sph");
    kernel_forces_   = clm_.getKernel("sph", "calculate_forces_sph");

    // ---------- DENSITY <> PRESSURE ----------
    {
        const std::string name_kernel = "calculate_density_pressure_sph";
        cl_uint idx = 0;

        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &d_density);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &d_pressure);

        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &d_posX);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &d_posY);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &d_posZ);

        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &d_mass);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &d_is_dark);

        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(float), &h);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(float), &stiffness);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(float), &gamma);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(float), &rest_density);

        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(int), &N);

        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &unique_keys);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &sorted_indices);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &cell_start);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(cl_mem), &cell_count);

        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(int), &n_uniq);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(int), &offset);
        clm_.setKernelArg(kernel_density_pressure_, name_kernel, idx++, sizeof(float), &inv_cell_size);
    }

    // ---------- FORCES ----------
    {
        const std::string name_kernel = "calculate_forces_sph";
        cl_uint idx = 0;

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_accX);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_accY);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_accZ);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_posX);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_posY);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_posZ);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_velX);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_velY);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_velZ);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_mass);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_is_dark);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_density);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &d_pressure);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(float), &h);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(float), &stiffness);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(float), &gamma);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(float), &alpha);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(float), &beta);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(float), &rest_density);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(int), &N);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &unique_keys);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &sorted_indices);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &cell_start);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(cl_mem), &cell_count);

        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(int), &n_uniq);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(int), &offset);
        clm_.setKernelArg(kernel_forces_, name_kernel, idx++, sizeof(float), &inv_cell_size);
    }

    // Запуск ядер
    constexpr size_t LOCAL_SIZE = 128;
    const size_t global_size = ((static_cast<size_t>(N) + LOCAL_SIZE - 1) / LOCAL_SIZE) * LOCAL_SIZE;
    const size_t local_size  = LOCAL_SIZE;

    cl_int err;

    err = clEnqueueNDRangeKernel(
        queue, kernel_density_pressure_, 1, nullptr, &global_size, &local_size, 0, nullptr, nullptr
    );
    if (err != CL_SUCCESS) {
        throw std::runtime_error("SPH: density/pressure kernel launch failed: " + std::to_string(err));
    }

    err = clEnqueueNDRangeKernel(
        queue, kernel_forces_, 1, nullptr, &global_size, &local_size, 0, nullptr, nullptr
    );
    if (err != CL_SUCCESS) {
        throw std::runtime_error("SPH: forces kernel launch failed: " + std::to_string(err));
    }

    // Не ждём завершения ядра (PhysicsEngine подождёт перед выгрузкой буферов)
}