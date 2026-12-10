#include "nbody_solver.h"
#include <stdexcept>
#include <string>

NBodySolver::NBodySolver(OpenCLManager& clm) : clm_(clm) {}

void NBodySolver::solve(
    cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,    // Ускорения
    cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,    // Координаты
    cl_mem d_mass,                                  // Массы

    float G,                                        // Гравитационная постоянная
    float epsilon,                                  // Сглаживание гравитации

    int N                                           // Кол-во частиц
) {
    if (N <= 1) return; // пропускаем расчёт, если не имеет смысла

    // Получаем ядро расчёта и очередь
    kernel_gravity_ = clm_.getKernel("gravity", "calculate_forces_nbody");
    cl_command_queue queue = clm_.getQueue();

    // Заполняем аргументы ядра
    {
        const std::string name_kernel = "calculate_forces_nbody";
        cl_uint idx = 0;
        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(cl_mem), &d_accX);
        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(cl_mem), &d_accY);
        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(cl_mem), &d_accZ);

        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(cl_mem), &d_posX);
        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(cl_mem), &d_posY);
        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(cl_mem), &d_posZ);

        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(cl_mem), &d_mass);

        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(float), &G);
        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(float), &epsilon);

        clm_.setKernelArg(kernel_gravity_, name_kernel, idx++, sizeof(int), &N);
    }

    // Подготавливаем и запускаем ядро
    const size_t LOCAL_SIZE = 128;  // тоже что и в ядре!
    size_t global_size = ((static_cast<size_t>(N) + LOCAL_SIZE - 1) / LOCAL_SIZE) * LOCAL_SIZE;

    cl_int err = clEnqueueNDRangeKernel(
        queue, kernel_gravity_, 1, nullptr, &global_size, &LOCAL_SIZE, 0, nullptr, nullptr
    );

    if (err != CL_SUCCESS) {
        throw std::runtime_error(
            "NBodySolver: clEnqueueNDRangeKernel failed: " + std::to_string(err)
        );
    }

    // Не ждём завершения ядра (PhysicsEngine подождёт перед выгрузкой буферов)
}