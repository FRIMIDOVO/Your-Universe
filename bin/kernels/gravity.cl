#define TILE_SIZE 128   // такой же как при вызове ядра!

// ===========================================================================
//  Ядро рассчёта гравитации.
//  Оптимизированно за счёт использования быстрых инструкций видеокарты,
//  в т.ч. векторных.
// ===========================================================================
__kernel void calculate_forces_nbody(
    __global float* restrict  accX,         // Ускорения
    __global float* restrict  accY,
    __global float* restrict  accZ,

    __global const float* restrict  posX,   // Координаты
    __global const float* restrict  posY,
    __global const float* restrict  posZ,

    __global const float* restrict  mass,   // Массы

    const float G,
    const float epsilon,

    const int   N                           // Кол-во частиц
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
                const float dist_sq = dot(r, r) + epsilon * epsilon;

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
        acc *= G;           // домножаем вектор на G
        accX[i] += acc.x;
        accY[i] += acc.y;
        accZ[i] += acc.z;
    }
}