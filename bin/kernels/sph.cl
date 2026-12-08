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
inline int find_cell(__global const ulong* unique_keys, int n_uniq, ulong target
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
//  Расчёт плотностей и давлений (баротропная модель)
// ===========================================================================
__kernel void calculate_density_pressure_sph(
    __global float* density,                // Плотность
    __global float* pressure,               // Давление

    __global const float* posX,             // Координаты
    __global const float* posY,
    __global const float* posZ,
    
    __global const float* mass,             // Массы
    __global const char*  is_dark,          // Тип материи

    const float h,                          // Радиус сглаживания
    const float stiffness,                  // Жёсткость газа
    const float gamma,                      // Показатель адиабаты
    const float rest_density,               // Плотность покоя

    const int   N,                          // Кол-во частиц
    
    __global const ulong* unique_keys,      // Данные из хэш-сетки
    __global const uint*  sorted_indices,
    __global const int*   cell_start,
    __global const int*   cell_count,

    const int   n_uniq,
    const int   offset,
    const float inv_cell_size
) {
    uint i = get_global_id(0);
    if (i >= (uint)N) return;
    if (is_dark[i] == 1) return;

    // Координата частицы i
    float3 pos_i = (float3)(posX[i], posY[i], posZ[i]);

    // Целочисленные координаты ячейки частицы i
    int cx0 = (int)floor(pos_i.x * inv_cell_size);
    int cy0 = (int)floor(pos_i.y * inv_cell_size);
    int cz0 = (int)floor(pos_i.z * inv_cell_size);

    float rho_i = 0.0f; // для накопления плотности частицы i

    // Предварительные вычисления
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

                    if (is_dark[j] == 1) continue;  // пропускаем тёмную материю

                    // Позиция и масса частицы j
                    float3 pos_j = (float3)(posX[j], posY[j], posZ[j]);
                    float mass_j = mass[j];

                    float3 dr = pos_i - pos_j;      // вектор разности координат
                    float dist_sq = dot(dr, dr);    // квадрат расстояния

                    if (dist_sq < search_radius_sq) {
                        float dist = sqrt(dist_sq);     // расстояние
                        float q = dist * inv_h;         // нормированное расстояние

                        // Кусочный профиль кубического сплайна
                        float f_q;
                        if (q < 1.0f) {
                            f_q = 1.0f - 1.5f * q * q + 0.75f * q * q * q;
                        } else {
                            float t = 2.0f - q;
                            f_q = 0.25f * t * t * t;
                        }

                        rho_i += mass_j * f_q;
                    }
                }
            }
        }
    }

    // Применяем нормировку один раз после всех циклов
    rho_i *= norm_W;

    // Считаем давление
    float ratio = rho_i / rest_density;
    float P_i = stiffness * rest_density / gamma * (pow(ratio, gamma) - 1.0f);

    // Записываем результаты в выходные буферы
    density[i]  = rho_i;
    pressure[i] = P_i;
}


// ===========================================================================
//  Расчёт гидродинамических ускорений (баротропная модель)
// ===========================================================================
__kernel void calculate_forces_sph(
    __global float* accX,                   // Ускорения
    __global float* accY,
    __global float* accZ,

    __global const float* posX,             // Координаты
    __global const float* posY,
    __global const float* posZ,

    __global const float* velX,             // Скорости
    __global const float* velY,
    __global const float* velZ,

    __global const float* mass,             // Массы
    __global const char*  is_dark,          // Тип материи

    __global const float* density,          // Плотность
    __global const float* pressure,         // Давление

    const float h,                          // Радиус сглаживания
    const float stiffness,                  // Жёсткость газа
    const float gamma,                      // Показатель адиабаты
    const float alpha,                      // Параметр искусственной вязкости
    const float beta,                       // Параметр искусственной вязкости
    const float rest_density,               // Плотность покоя

    const int   N,                          // Кол-во частиц

    __global const ulong* unique_keys,      // Данные из хэш-сетки
    __global const uint*  sorted_indices,
    __global const int*   cell_start,
    __global const int*   cell_count,

    const int   n_uniq,
    const int   offset,
    const float inv_cell_size
) {
    uint i = get_global_id(0);
    if (i >= (uint)N) return;
    if (is_dark[i] == 1) return;

    // Координата и скорость частицы i
    float3 pos_i = (float3)(posX[i], posY[i], posZ[i]);
    float3 vel_i = (float3)(velX[i], velY[i], velZ[i]);

    // Плотность и давление частицы i
    float rho_i = density[i];
    float P_i = pressure[i];

    // Для накопления ускорения
    float3 acc_sph = (float3)(0.0f);

    // Целочисленные координаты ячейки частицы i
    int cx0 = (int)floor(pos_i.x * inv_cell_size);
    int cy0 = (int)floor(pos_i.y * inv_cell_size);
    int cz0 = (int)floor(pos_i.z * inv_cell_size);

    // Предварительные вычисления
    float search_radius_sq = 4.0f * h * h;
    float gradW_coeff = 1.0f / (M_PI_F * h * h * h * h);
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

                    if (j == i) continue;           // пропускаем саму частицу i
                    if (is_dark[j] == 1) continue;  // пропускаем тёмную материю

                    // Координата частицы j
                    float3 pos_j = (float3)(posX[j], posY[j], posZ[j]);

                    float3 dr = pos_i - pos_j;      // вектор разности координат
                    float dist_sq = dot(dr, dr);    // квадрат расстояния

                    if (dist_sq <= 0.0f || dist_sq >= search_radius_sq) continue;

                    float dist = sqrt(dist_sq);    // расстояние
                    float q = dist * inv_h;        // нормированное расстояние

                    // Скорость частицы j
                    float3 vel_j = (float3)(velX[j], velY[j], velZ[j]);

                    float3 dv = vel_i - vel_j;     // разность скоростей

                    // Масса, плотность и давление частицы j
                    float m_j = mass[j];
                    float rho_j = density[j];
                    float P_j = pressure[j];

                    // --------------------------------------------------------
                    // Градиент SPH-ядра
                    // --------------------------------------------------------

                    float df_dq_over_q;

                    if (q < 1.0f) {
                        df_dq_over_q = -3.0f + 2.25f * q;
                    } else {
                        float t = 2.0f - q;
                        df_dq_over_q = -0.75f * t * t / q;
                    }

                    float3 gradW = gradW_coeff * df_dq_over_q * dr;

                    // --------------------------------------------------------
                    // Искусственная вязкость
                    // --------------------------------------------------------

                    float Pi_ij = 0.0f;

                    float dv_dot_dr = dot(dv, dr);

                    if (dv_dot_dr < 0.0f) {
                        float c_i = sqrt(
                            stiffness * pow(rho_i / rest_density, gamma - 1.0f)
                        );

                        float c_j = sqrt(
                            stiffness * pow(rho_j / rest_density, gamma - 1.0f)
                        );

                        float c_ij = 0.5f * (c_i + c_j);
                        float rho_ij = 0.5f * (rho_i + rho_j);

                        float mu_ij =
                            (h * dv_dot_dr) / (dist_sq + 0.01f * h * h);

                        Pi_ij =
                            (-alpha * c_ij * mu_ij
                            + beta * mu_ij * mu_ij) / rho_ij;
                    }

                    // --------------------------------------------------------
                    // Гидродинамическое ускорение
                    // --------------------------------------------------------

                    float pressure_term =
                        P_i / (rho_i * rho_i)
                        + P_j / (rho_j * rho_j);

                    acc_sph -=
                        m_j * (pressure_term + Pi_ij) * gradW;
                }
            }
        }
    }

    // Запись ускорений
    accX[i] += acc_sph.x;
    accY[i] += acc_sph.y;
    accZ[i] += acc_sph.z;
}

