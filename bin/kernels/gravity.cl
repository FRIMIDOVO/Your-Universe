#define TILE_SIZE 128   // такой же как при вызове ядра!

#include "units.h"

// ===========================================================================
//  Ядро рассчёта гравитации.
//  Оптимизированно за счёт использования быстрых инструкций видеокарты,
//  в т.ч. векторные.
// ===========================================================================
__kernel void calculate_forces_nbody(
    // Ускорения
    __global float* accX,           
    __global float* accY,
    __global float* accZ,

    // Координаты
    __global const float* posX,     
    __global const float* posY,
    __global const float* posZ,

    // Массы
    __global const float* mass,

    // Доп инфа и параметры
    const int   N
) {
    // Локальный буфер для кэширования позиций и масс соседей
    // .xyz — координаты, .w — масса
    __local float4 tile[TILE_SIZE];

    const int i   = get_global_id(0);
    const int tid = get_local_id(0);
    const bool active = (i < N);

    // Позиция текущей частицы в регистрах (выгружаем из глобальной памяти 1 раз)
    const float3 pos_i = active ? (float3)(posX[i], posY[i], posZ[i]) : (float3)(0.0f);

    float3 acc = (float3)(0.0f);

    // Проход по всем частицам блоками (тайлами)
    for (int t = 0; t < N; t += TILE_SIZE) {
        const int idx = t + tid;

        // Загружаем тайл в локальную память.
        // Если idx >= N, пишем нулевую массу — вклад такой частицы будет 0.
        if (idx < N) {
            tile[tid] = (float4)(posX[idx], posY[idx], posZ[idx], mass[idx]);
        } else {
            tile[tid] = (float4)(0.0f);
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        if (active) {
            // Разворачиваем цикл: GPU легче планировать инструкции
            #pragma unroll 8
            for (int j = 0; j < TILE_SIZE; ++j) {
                const float4 p_j = tile[j];

                // Вектор разности координат
                const float3 r = p_j.xyz - pos_i;
                const float dist_sq = dot(r, r) + SIM_EPSILON * SIM_EPSILON;

                // Быстрый обратный корень (аппаратная инструкция GPU)
                const float inv_dist = native_rsqrt(dist_sq);
                const float inv_dist_cube = inv_dist * inv_dist * inv_dist;

                const float s = p_j.w * inv_dist_cube;

                // Векторное накопление ускорения
                acc += r * s;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (active) {
        acc *= SIM_G;   // домножаем вектор на G
        accX[i] += acc.x;
        accY[i] += acc.y;
        accZ[i] += acc.z;
    }
}