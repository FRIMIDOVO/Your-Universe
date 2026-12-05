#include "nbody_solver.h"
#include <iostream>

NBodySolver::NBodySolver(OpenCLManager& manager) : clManager(manager) {}

void NBodySolver::solve(
    cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,    // буфер ускорений для накопления
    cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,    // буфер координат
    cl_mem d_mass,                                  // массы
    
    int N                                           // кол-во частиц
) {
    if (N <= 0) return;

    // Получаем ядро расчёта
    cl_kernel kernel = clManager.getKernel("gravity", "calculate_forces_nbody");
    cl_command_queue queue = clManager.getQueue();


    // Заполняем аргументы ядра
    {
        cl_uint idx = 0;
        clSetKernelArg(kernel, idx++, sizeof(cl_mem), &d_accX);
        clSetKernelArg(kernel, idx++, sizeof(cl_mem), &d_accY);
        clSetKernelArg(kernel, idx++, sizeof(cl_mem), &d_accZ);

        clSetKernelArg(kernel, idx++, sizeof(cl_mem), &d_posX);
        clSetKernelArg(kernel, idx++, sizeof(cl_mem), &d_posY);
        clSetKernelArg(kernel, idx++, sizeof(cl_mem), &d_posZ);

        clSetKernelArg(kernel, idx++, sizeof(cl_mem), &d_mass);

        clSetKernelArg(kernel, idx++, sizeof(int), &N);
    }

    // Подготавливаем и запускаем ядро
    const size_t LOCAL_SIZE = 128;  // тоже что и в ядре!
    size_t global_size = ((static_cast<size_t>(N) + LOCAL_SIZE - 1) / LOCAL_SIZE) * LOCAL_SIZE;

    cl_int err = clEnqueueNDRangeKernel(
        queue, kernel, 1, nullptr, &global_size, &LOCAL_SIZE, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL Error [NBodySolver clEnqueueNDRangeKernel]: " + std::to_string(err));
    }

    // clFinish не нужен — PhysicsEngine вызовет clFinish перед выгрузкой буфферов
}