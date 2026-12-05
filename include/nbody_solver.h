#pragma once
#include "opencl_manager.h"

// ===========================================================================
//  Решатель N-Body problem на GPU ядре gravity.cl
//  передаются gpu-буфферы с ускорениями, координатами, массами,
//  а также доп данные о кол-во частиц.
//
//  Ядро рассчитывает ускорения для каждой из частиц
//  и записывает в буфферы ускорений
// ===========================================================================
class NBodySolver {
public:
    explicit NBodySolver(OpenCLManager& manager);
    ~NBodySolver() = default;

    void solve(
        cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,    // буфер ускорений для накопления
        cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,    // буфер координат
        cl_mem d_mass,                                  // массы

        int N                                           // кол-во частиц
    );

private:
    OpenCLManager& clManager;
};