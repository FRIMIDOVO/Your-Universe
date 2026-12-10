#include "nbody_solver.h"

#include "opencl_manager.h"

#include <cstddef>

namespace {
    constexpr const char* name_kernel_gravity = "calculate_forces_nbody";
    constexpr size_t LOCAL_SIZE = 128; // должно совпадать с TILE_SIZE в ядре!
}

NBodySolver::NBodySolver(OpenCLManager& clm)
    : clm_(clm)
{
    kernel_gravity_ = clm_.getKernel("gravity", name_kernel_gravity);
}

void NBodySolver::solve(
    cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,    // Ускорения
    cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,    // Координаты
    cl_mem d_mass,                                  // Массы

    float G,                                        // Гравитационная постоянная
    float epsilon,                                  // Сглаживание гравитации

    int N                                           // Кол-во частиц
) {
    // Пропускаем расчёт, если не имеет смысла
    if (N <= 1) return;

    // Заполняем аргументы ядра
    {
        cl_uint idx = 0;
        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(cl_mem), &d_accX);
        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(cl_mem), &d_accY);
        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(cl_mem), &d_accZ);

        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(cl_mem), &d_posX);
        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(cl_mem), &d_posY);
        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(cl_mem), &d_posZ);

        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(cl_mem), &d_mass);

        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(float), &G);
        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(float), &epsilon);

        clm_.setKernelArg(kernel_gravity_, name_kernel_gravity, idx++, sizeof(int), &N);
    }

    // Запускаем ядро
    clm_.enqueue(kernel_gravity_, name_kernel_gravity, static_cast<size_t>(N), LOCAL_SIZE);

    // Не ждём завершения ядра (PhysicsEngine подождёт перед выгрузкой буферов)
}