#pragma once

#include <Cl/cl.h>

class OpenCLManager;

// ===========================================================================
//  Решатель N-Body problem на GPU ядре gravity.cl (calculate_forces_nbody).
//  В ядро передаются gpu-буфферы с ускорениями, координатами, массами,
//  доп данные о кол-во частиц, а также физические константы:
//  гравитационная постоянная, сглаживание гравитации.
//
//  Ядро рассчитывает гравитационные ускорения для каждой частицы
//  и записывает их в буфферы.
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

        float G,                                        // Гравитационная постоянная
        float epsilon,                                  // Сглаживание гравитации

        int N                                           // Кол-во частиц
    );

private:
    OpenCLManager& clm_;
    cl_kernel kernel_gravity_ = nullptr;    // ядро расчёта гравитации
};