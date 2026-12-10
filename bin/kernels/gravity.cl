#define TILE_SIZE 128   // такой же как при вызове ядра!
#define UNROLL_FACTOR 8 

// Определяем точность расчётов
#define PRECISION   2   // по умолчанию максимальная точность
#if PRECISION == 0
    #define MY_RSQRT(x) native_rsqrt(x)
#elif PRECISION == 1
    #define MY_RSQRT(x) half_rsqrt(x)
#elif PRECISION == 2
    #define MY_RSQRT(x) rsqrt(x)
#else
    #error "PRECISION must be 0, 1 or 2"
#endif

// ===========================================================================
//  Ядро рассчёта гравитации.
//  Оптимизированно за счёт использования быстрых инструкций видеокарты,
//  тайтлитнга.
// ===========================================================================
__kernel void calculate_forces_nbody(
    __global float* restrict        accX,   // Ускорения
    __global float* restrict        accY,
    __global float* restrict        accZ,

    __global const float* restrict  posX,   // Координаты
    __global const float* restrict  posY,
    __global const float* restrict  posZ,

    __global const float* restrict  mass,   // Массы

    const float G,                          // Космологическая постоянная
    const float epsilon,                    // Сглаживание гравитации
    const int   N                           // Кол-во частиц
) {
    __local float4 tile[TILE_SIZE];

    const int  i      = get_global_id(0);
    const int  tid    = get_local_id(0);
    const bool active = (i < N);

    // Один раз читаем позицию текущей частицы (или 0, если вне диапазона).
    const float3 pos_i = active
        ? (float3)(posX[i], posY[i], posZ[i])
        : (float3)(0.0f);

    float3 acc = (float3)(0.0f);
    const float eps2 = epsilon * epsilon;

    // Проход по всем частицам тайлами по TILE_SIZE.
    for (int base = 0; base < N; base += TILE_SIZE) {
        const int idx = base + tid;

        // Загрузка тайла; "пустые" слоты получают массу 0 → вклад 0.
        tile[tid] = (idx < N)
            ? (float4)(posX[idx], posY[idx], posZ[idx], mass[idx])
            : (float4)(0.0f);

        barrier(CLK_LOCAL_MEM_FENCE);

        if (active) {
            #pragma unroll UNROLL_FACTOR
            for (int j = 0; j < TILE_SIZE; ++j) {
                const float4 p_j = tile[j];

                const float3 r      = p_j.xyz - pos_i;
                const float  dist_sq = dot(r, r) + eps2;

                const float inv_d   = MY_RSQRT(dist_sq);
                const float inv_d3  = inv_d * inv_d * inv_d;

                acc += r * (p_j.w * inv_d3);
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (active) {
        acc *= G;
        accX[i] += acc.x;
        accY[i] += acc.y;
        accZ[i] += acc.z;
    }
}