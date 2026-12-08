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
    explicit NBodySolver(OpenCLManager& clm);
    ~NBodySolver() = default;

    // Запрет на копирование
    NBodySolver(const NBodySolver&) = delete;
    NBodySolver& operator=(const NBodySolver&) = delete;

    void solve(
        cl_mem d_accX, cl_mem d_accY, cl_mem d_accZ,    // Ускорения
        cl_mem d_posX, cl_mem d_posY, cl_mem d_posZ,    // Координаты
        cl_mem d_mass,                                  // Массы

        float G,
        float epsilon,

        int N                                           // Кол-во частиц
    );

private:
    OpenCLManager& clm_;
};