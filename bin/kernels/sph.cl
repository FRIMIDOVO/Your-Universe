#include "units.h"

// ===========================================================================
//  Вспомогательные функции
// ===========================================================================

// Сборка нижней части ключа (X и Y по 21 биту)
inline ulong make_cell_key_xy(int cx, int cy, int offset) {
    ulong ux = ((ulong)(cx + offset)) & 0x1FFFFFUL;
    ulong uy = ((ulong)(cy + offset)) & 0x1FFFFFUL;
    return ux | (uy << 21);
}

// Формирование полного ключа ячейки добавлением координаты Z
inline ulong make_cell_key_z(ulong key_xy, int cz, int offset) {
    return key_xy | ((((ulong)(cz + offset)) & 0x1FFFFFUL) << 42);
}

// Бинарный поиск ячейки в отсортированном массиве уникальных ключей
inline int find_cell(
    __global const ulong* unique_keys,
    int n_uniq,
    ulong target
) {
    int lo = 0;
    int hi = n_uniq - 1;

    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        ulong key = unique_keys[mid];

        if (key < target)      lo = mid + 1;
        else if (key > target) hi = mid - 1;
        else                   return mid;
    }
    return -1;
}

// ===========================================================================
//  Расчёт плотностей, давлений, скоростей звука
// ===========================================================================
__kernel void calculate_density_pressure_sph(
    // Выходные буферы
    __global float* density,
    __global float* pressure,
    __global float* sound_speed,

    // Входные буферы
    __global const float* posX,
    __global const float* posY,
    __global const float* posZ,
    
    __global const float* mass,
    __global const char*  is_dark,
    __global const float* energy,

    const int   N,
    const float h,

    // Данные из хэш-сетки
    __global const ulong* unique_keys,
    __global const uint*  sorted_indices,
    __global const int*   cell_start,
    __global const int*   cell_count,

    const int   n_uniq,
    const int   offset,
    const float inv_cell_size
) {
    uint i = get_global_id(0);
    if (i >= (uint)N || is_dark[i] == 1) return;

    float3 pos_i = (float3)(posX[i], posY[i], posZ[i]);

    // Целочисленные координаты ячейки частицы i
    int cx0 = (int)floor(pos_i.x * inv_cell_size);
    int cy0 = (int)floor(pos_i.y * inv_cell_size);
    int cz0 = (int)floor(pos_i.z * inv_cell_size);

    float rho_i = 0.0f;

    float search_radius_sq = 4.0f * h * h;
    float norm_W = 1.0f / (M_PI_F * h * h * h);
    float inv_h = 1.0f / h;

    // Перебор куба 3x3x3 вокруг ячейки частицы i
    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            ulong key_xy = make_cell_key_xy(cx0 + dx, cy0 + dy, offset);

            for (int dz = -1; dz <= 1; dz++) {
                ulong target_key = make_cell_key_z(key_xy, cz0 + dz, offset);

                int cell_idx = find_cell(unique_keys, n_uniq, target_key);
                if (cell_idx == -1) continue;

                int start = cell_start[cell_idx];
                int count = cell_count[cell_idx];

                for (int k = 0; k < count; k++) {
                    uint j = sorted_indices[start + k];

                    if (is_dark[j] == 1) continue;

                    float3 pos_j = (float3)(posX[j], posY[j], posZ[j]);
                    float3 dr = pos_i - pos_j;
                    float dist_sq = dot(dr, dr);

                    if (dist_sq < search_radius_sq) {
                        float dist = sqrt(dist_sq);
                        float q = dist * inv_h;

                        // Кусочный профиль кубического сплайна f(q)
                        float f_q;
                        if (q < 1.0f) {
                            f_q = 1.0f - 1.5f * q * q + 0.75f * q * q * q;
                        } else {
                            float t = 2.0f - q;
                            f_q = 0.25f * t * t * t;
                        }

                        rho_i += mass[j] * f_q;
                    }
                }
            }
        }
    }

    // Применяем нормировку один раз после всех циклов
    rho_i *= norm_W;

    // Считаем давление и скорость звука один раз для частицы i
    float u_i = energy[i];
    float P_i  = (SIM_GAMMA - 1.0f) * rho_i * u_i;
    float cs_i = sqrt(SIM_GAMMA * (SIM_GAMMA - 1.0f) * u_i);

    density[i]     = rho_i;
    pressure[i]    = P_i;
    sound_speed[i] = cs_i;
}


// ===========================================================================
//  Расчёт сил давления и скорости нагрева
// ===========================================================================
__kernel void calculate_forces_sph(
    // Выходные буферы
    __global float* accX,
    __global float* accY,
    __global float* accZ,
    __global float* d_energy_rate,

    // Входные буферы
    __global const float* posX,
    __global const float* posY,
    __global const float* posZ,

    __global const float* velX,
    __global const float* velY,
    __global const float* velZ,

    __global const float* mass,
    __global const char*  is_dark,
    __global const float* density,
    __global const float* pressure,
    __global const float* sound_speed,
    __global const float* energy,

    const int   N,
    const float h,

    // Данные из хэш-сетки
    __global const ulong* unique_keys,
    __global const uint*  sorted_indices,
    __global const int*   cell_start,
    __global const int*   cell_count,

    const int   n_uniq,
    const int   offset,
    const float inv_cell_size
) {
    uint i = get_global_id(0);
    if (i >= (uint)N || is_dark[i] == 1) return;

    float3 pos_i = (float3)(posX[i], posY[i], posZ[i]);
    float3 vel_i = (float3)(velX[i], velY[i], velZ[i]);

    float  rho_i = density[i];
    float  P_i   = pressure[i];
    float  c_i   = sound_speed[i];
    float  u_i   = energy[i];

    int cx0 = (int)floor(pos_i.x * inv_cell_size);
    int cy0 = (int)floor(pos_i.y * inv_cell_size);
    int cz0 = (int)floor(pos_i.z * inv_cell_size);

    float3 acc_sph = (float3)(0.0f, 0.0f, 0.0f);
    float  energy_rate = 0.0f;

    float search_radius_sq = 4.0f * h * h;

    float gradW_coeff = 1.0f / (M_PI_F * h * h * h * h);
    float inv_h = 1.0f / h;

    float P_inv_rho_sq_i = P_i / (rho_i * rho_i);

    // ========================================================================
    //  Гидродинамика (SPH)
    // ========================================================================
    {
        // Перебор куба 3x3x3 вокруг ячейки частицы i
        for (int dx = -1; dx <= 1; dx++) {
            for (int dy = -1; dy <= 1; dy++) {
                ulong key_xy = make_cell_key_xy(cx0 + dx, cy0 + dy, offset);

                for (int dz = -1; dz <= 1; dz++) {
                    ulong target_key = make_cell_key_z(key_xy, cz0 + dz, offset);

                    int cell_idx = find_cell(unique_keys, n_uniq, target_key);
                    if (cell_idx == -1) continue;

                    int start = cell_start[cell_idx];
                    int count = cell_count[cell_idx];

                    for (int k = 0; k < count; k++) {
                        uint j = sorted_indices[start + k];
                        if (i == j || is_dark[j] == 1) continue;

                        float3 pos_j = (float3)(posX[j], posY[j], posZ[j]);
                        float3 dr = pos_i - pos_j;
                        float dist_sq = dot(dr, dr);

                        if (dist_sq < search_radius_sq) {
                            float  dist  = sqrt(dist_sq);
                            float3 vel_j = (float3)(velX[j], velY[j], velZ[j]);
                            float3 dv    = vel_i - vel_j;

                            float m_j   = mass[j];
                            float rho_j = density[j];
                            float P_j   = pressure[j];
                            float c_j   = sound_speed[j];

                            // Градиент ядра
                            float q = dist * inv_h;
                            float df_dq_over_q;

                            if (q < 1.0f) {
                                df_dq_over_q = -3.0f + 2.25f * q;
                            } else {
                                float t = 2.0f - q;
                                // Защита на случай q == 0 (хотя здесь q >= 1.0)
                                df_dq_over_q = (-0.75f * t * t) / q;
                            }

                            float3 gradW = (gradW_coeff * df_dq_over_q) * dr;
                            
                            // Искусственная вязкость
                            float Pi_ij = 0.0f;
                            float dv_dot_dr = dot(dv, dr); // Скалярное произведение векторов dv и dr

                            if (dv_dot_dr < 0.0f) {        // Работает только при сближении частиц
                                float c_ij   = 0.5f * (c_i + c_j);
                                float rho_ij = 0.5f * (rho_i + rho_j);
                                
                                // Коэффициент сближения mu_ij (защита 0.01*h^2 от деления на ноль)
                                float mu_ij = (h * dv_dot_dr) / (dist_sq + 0.01f * h * h);
                                
                                Pi_ij = (-SIM_ALPHA * c_ij * mu_ij + SIM_BETA * mu_ij * mu_ij) / rho_ij;
                            }

                            float P_inv_rho_sq_j = P_j / (rho_j * rho_j);
                            float term = P_inv_rho_sq_i + P_inv_rho_sq_j + Pi_ij;
                        
                            acc_sph -= m_j * term * gradW;  // ускорение

                            /*  Пока что убираем в пользу чисто радиационного охлаждения
                            energy_rate += 0.5f * m_j * term * dot(dv, gradW);  // изменение энергии
                            */

                        }
                    }
                }
            }
        }
    }

    // ====================================================
    //  Радиационное охлаждение газа (водорода)
    // ====================================================
    {
        // Температура газа
        float T_i = (float)COOL_TEMP_FACTOR * u_i;

        // Некорректное состояние частицы
        if (T_i <= 0.0f || rho_i <= 0.0f)
            return;

        // Нижняя граница температуры модели
        T_i = fmax(T_i, (float)COOLING_MIN_T);

        // Общие промежуточные значения
        float inv_T = native_recip(T_i);
        float sqrt_T = native_sqrt(T_i);

        // Концентрация водорода
        float n_H = rho_i * (float)COOL_NH_FACTOR;
        float n_H_sq = n_H * n_H;

        // Общий знаменатель для Lambda_e и Lambda_i
        float denominator_ei =
            1.0f + sqrt_T * 0.00316227766f; // 1 / sqrt(1e5)

        // Электронное возбуждение
        float L_e =
            (float)COOL_LAMBDA_E *
            native_exp(-118348.0f * inv_T) /
            denominator_ei;

        // Ионизация
        float L_i =
            (float)COOL_LAMBDA_I *
            sqrt_T *
            native_exp(-157809.1f * inv_T) /
            denominator_ei;

        // Рекомбинация и столкновительные процессы
        float L_r =
            (float)COOL_LAMBDA_2 *
            sqrt_T *
            native_powr(T_i * 0.001f, -0.2f) /
            (1.0f + native_powr(T_i * 1.0e-6f, 0.7f));

        // Свободно-свободное излучение
        float L_f =
            (float)COOL_LAMBDA_F * sqrt_T;

        // Суммарная мощность охлаждения
        float L =
            n_H_sq *
            (
                COOL_WEIGHT_EI * (L_e + L_i) +
                COOL_WEIGHT_RF * (L_r + L_f)
            );

        // Энергетическая скорость охлаждения
        energy_rate -= L / rho_i;
    }

    // Прибавляем к общему буферу ускорений
    accX[i]  += acc_sph.x;
    accY[i]  += acc_sph.y;
    accZ[i]  += acc_sph.z;
    d_energy_rate[i] = energy_rate;
}
