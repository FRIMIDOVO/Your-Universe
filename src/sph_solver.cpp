#include "sph_solver.h"

#include <stdexcept>
#include <string>


SPHSolver::SPHSolver(OpenCLManager& manager) : opencl_manager(manager) {}


void SPHSolver::solve(
    cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,            // Ускорения для записи
    cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,            // Координаты
    cl_mem d_velX, cl_mem d_velY, cl_mem d_velZ,            // Скорости
    cl_mem d_mass,  cl_mem d_is_dark,                       // Массы и тип матери
    cl_mem d_energy, cl_mem d_energy_rate,                 // Энергия
    cl_mem d_density, cl_mem d_pressure,                    // Плотности, давления
    cl_mem d_sound_speed,                                   // Локальные скорости звука

    cl_mem unique_keys, cl_mem sorted_indices,              // Данные о хэш-сетке
    cl_mem cell_start, cl_mem cell_count,
    int n_uniq, int offset, float inv_cell_size,

    int N,                                                  // Кол-во частиц
    float h                                                 // Радиус сглаживания ядра
) {
    if (N <= 0) return;

    cl_command_queue queue    = opencl_manager.getQueue();
    cl_kernel kernel_density_pressure  = opencl_manager.getKernel("sph", "calculate_density_pressure_sph");
    cl_kernel kernel_forces   = opencl_manager.getKernel("sph", "calculate_forces_sph");

    if (!queue || !kernel_density_pressure || !kernel_forces) {
        throw std::runtime_error("SPH: OpenCL pipeline is not initialized.");
    }

    // Лямбда-функция для безопасной установки аргументов ядра
    auto setArg = [](cl_kernel kernel, cl_uint index, size_t size, const void* value) {
        cl_int err = clSetKernelArg(kernel, index, size, value);
        if (err != CL_SUCCESS) {
            throw std::runtime_error(
                "SPH: clSetKernelArg failed at index " + std::to_string(index) +
                ", error: " + std::to_string(err)
            );
        }
    };

    // ---------- DENSITY <> PRESSURE ----------
    {
        cl_uint idx = 0;
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_density);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_pressure);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_sound_speed);

        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_posX);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_posY);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_posZ);

        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_mass);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_is_dark);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &d_energy);

        setArg(kernel_density_pressure, idx++, sizeof(int),    &N);
        setArg(kernel_density_pressure, idx++, sizeof(float),  &h);

        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &unique_keys);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &sorted_indices);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &cell_start);
        setArg(kernel_density_pressure, idx++, sizeof(cl_mem), &cell_count);
        setArg(kernel_density_pressure, idx++, sizeof(int),    &n_uniq);
        setArg(kernel_density_pressure, idx++, sizeof(int),    &offset);
        setArg(kernel_density_pressure, idx++, sizeof(float),  &inv_cell_size);
    }

    // ---------- FORCES ----------
    {
        cl_uint idx = 0;
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_accX);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_accY);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_accZ);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_energy_rate);

        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_posX);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_posY);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_posZ);

        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_velX);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_velY);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_velZ);

        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_mass);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_is_dark);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_density);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_pressure);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_sound_speed);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &d_energy);

        setArg(kernel_forces, idx++, sizeof(int),    &N);
        setArg(kernel_forces, idx++, sizeof(float),  &h);

        setArg(kernel_forces, idx++, sizeof(cl_mem), &unique_keys);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &sorted_indices);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &cell_start);
        setArg(kernel_forces, idx++, sizeof(cl_mem), &cell_count);
        setArg(kernel_forces, idx++, sizeof(int),    &n_uniq);
        setArg(kernel_forces, idx++, sizeof(int),    &offset);
        setArg(kernel_forces, idx++, sizeof(float),  &inv_cell_size);
    }


    // Запуск ядер
    constexpr size_t LOCAL_SIZE = 128;
    const size_t global_size = ((static_cast<size_t>(N) + LOCAL_SIZE - 1) / LOCAL_SIZE) * LOCAL_SIZE;
    const size_t local_size  = LOCAL_SIZE;

    cl_int err;

    // Запускаем ядра
    err = clEnqueueNDRangeKernel(queue, kernel_density_pressure, 1, nullptr, &global_size, &local_size, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) throw std::runtime_error("SPH: density kernel launch failed: " + std::to_string(err));

    err = clEnqueueNDRangeKernel(queue, kernel_forces, 1, nullptr, &global_size, &local_size, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) throw std::runtime_error("SPH: forces kernel launch failed: " + std::to_string(err));

    // clFinish не нужен — PhysicsEngine сделает это перед download_acc()
}