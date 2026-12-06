#include "universe.h"
#include "analyzer.h"
#include "units.h"
#include "data_storage.h" // Убедитесь, что заголовок с CpuFrame подключен

#include <iostream>     // для std::cout
#include <chrono>       // для std::chrono
#include <nlohmann/json.hpp>
#include <filesystem>   // для std::filesystem

#include <random>
#include <cmath>


#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
    std::mt19937 rng(std::random_device{}());

    float random_float(float min, float max) {
        return std::uniform_real_distribution<float>(min, max)(rng);
    }

    constexpr float PROFILE_SCALE = 0.2f;

    struct MassProfile {
        float total_mass;
        float radius;
        float scale;
        float normalization;
    };

    // Доля массы внутри радиуса для профиля Пламмера.
    float plummer_fraction(float r, float a) {
        const float r2 = r * r;
        const float a2 = a * a;

        return (r * r2) / std::pow(r2 + a2, 1.5f);
    }

    MassProfile make_profile(int count, float particle_mass, float radius) {
        if (count < 0 || particle_mass < 0.0f || radius <= 0.0f) {
            throw std::invalid_argument("Invalid cluster parameters");
        }

        const float scale = radius * PROFILE_SCALE;

        return {
            count * particle_mass,
            radius,
            scale,
            plummer_fraction(radius, scale)
        };
    }

    // Случайная точка с распределением Пламмера.
    void random_plummer_position(
        const MassProfile& profile,
        float& x, float& y, float& z
    ) {
        const float u = random_float(0.0f, 1.0f) * profile.normalization;

        // Обратная функция распределения Пламмера.
        const float q = std::pow(u, 2.0f / 3.0f);
        const float r = profile.scale * std::sqrt(q / (1.0f - q));

        const float cos_theta = random_float(-1.0f, 1.0f);
        const float phi = random_float(0.0f, 2.0f * PI);
        const float sin_theta = std::sqrt(1.0f - cos_theta * cos_theta);

        x = r * sin_theta * std::cos(phi);
        y = r * sin_theta * std::sin(phi);
        z = r * cos_theta;
    }

    // Масса компонента внутри заданного радиуса.
    float enclosed_mass(const MassProfile& profile, float r) {
        if (profile.total_mass <= 0.0f || r <= 0.0f)
            return 0.0f;

        const float fraction =
            plummer_fraction(std::min(r, profile.radius), profile.scale);

        return profile.total_mass * fraction / profile.normalization;
    }

    // Скорость вращения вокруг оси Z.
    void calculate_velocity(
        float px, float py, float pz,
        const MassProfile& baryons,
        const MassProfile& dark_matter,
        float rotation_fraction,
        float& vx, float& vy, float& vz
    ) {
        const float r = std::sqrt(px * px + py * py + pz * pz);
        const float r_xy = std::sqrt(px * px + py * py);

        if (r < 1e-6f) {
            vx = vy = vz = 0.0f;
            return;
        }

        const float mass =
            enclosed_mass(baryons, r) +
            enclosed_mass(dark_matter, r);

        // Круговая скорость с учётом гравитационного смягчения.
        const float eps2 = SIM_EPSILON * SIM_EPSILON;
        const float denom = std::pow(r * r + eps2, 1.5f);

        const float vc = std::sqrt(
            fmaxf(0.0f, SIM_G * mass * r * r / denom)
        );

        const float speed = vc * rotation_fraction;

        // Направление вращения вокруг оси Z.
        if (r_xy > 1e-6f) {
            vx = -py / r_xy * speed;
            vy =  px / r_xy * speed;
            vz = 0.0f;
        } else {
            // Для точки на оси Z выбираем произвольное
            // перпендикулярное направление.
            vx = speed;
            vy = 0.0f;
            vz = 0.0f;
        }
    }
}


void Universe::switch_render(bool flag) {
    if (flag && visualizer == nullptr) {
        visualizer = std::make_unique<Visualizer>(viz, physics.max_particles);
    } else if (!flag && visualizer != nullptr) {
        visualizer = nullptr;
    }
    
    viz.render = flag;
}

void Universe::render() {
    // Рендерим, если есть отрисовщик
    if (viz.render && visualizer != nullptr) {
        const CpuBuffers& frame = engine.get_cpu_buffers();
        const int N = static_cast<int>(engine.get_particles_count());
        
        visualizer->draw(
            frame.posX, frame.posY, frame.posZ,
            frame.is_dark, frame.energy,
            N
        );
    }
}

void Universe::add_particle(
    float m,
    float t,
    float px, float py, float pz,
    float vx, float vy, float vz,
    bool dm
) {
    // Переводим температуру в энергию
    float u = (SIM_R * t) / (SIM_MU * (SIM_GAMMA - 1));
    
    engine.add_particle(
        m,
        u,
        px, py, pz,
        vx, vy, vz,
        dm
    );
}


void Universe::spawn_cluster(
    int   b_count,  float b_mass,  float t,
    float b_spawn_r, float b_rotation,
    int   dm_count, float dm_mass,
    float dm_spawn_r, float dm_rotation
) {
    // Создаём профили обоих компонентов.
    const MassProfile baryons =
        make_profile(b_count, b_mass, b_spawn_r);

    const MassProfile dark_matter =
        make_profile(dm_count, dm_mass, dm_spawn_r);

    // Барионная материя.
    for (int i = 0; i < b_count; ++i) {
        float px, py, pz;
        random_plummer_position(baryons, px, py, pz);

        float vx, vy, vz;
        calculate_velocity(
            px, py, pz,
            baryons, dark_matter,
            std::clamp(b_rotation, 0.0f, 1.0f),
            vx, vy, vz
        );

        add_particle(
            b_mass, t,
            px, py, pz,
            vx, vy, vz,
            false
        );
    }

    // Тёмная материя.
    for (int i = 0; i < dm_count; ++i) {
        float px, py, pz;
        random_plummer_position(dark_matter, px, py, pz);

        float vx, vy, vz;
        calculate_velocity(
            px, py, pz,
            baryons, dark_matter,
            std::clamp(dm_rotation, 0.0f, 1.0f),
            vx, vy, vz
        );

        add_particle(
            dm_mass, 0.0f,
            px, py, pz,
            vx, vy, vz,
            true
        );
    }

    engine.update_cell_size();
}


void Universe::save_cluster(const std::filesystem::path& save) {
    if (save.empty()) return;

    // Используем стабильный кадр рендеринга для сохранения, чтобы избежать сохранения "наполовину" обновлённых данных
    const CpuBuffers& data = engine.get_cpu_buffers();

    // Сохранение данных частиц в CSV
    GalaxySaver::save(
        save.string(),
        data.posX, data.posY, data.posZ,
        data.velX, data.velY, data.velZ,
        data.mass, data.energy, data.is_dark
    );

    // Анализ данных для получения параметров нормализации
    Analyzer::prepare_data(
        data.posX, data.posY, data.posZ,
        data.velX, data.velY, data.velZ,
        data.mass, data.is_dark
    );

    GalaxySaver::save_meta(
        save.string(),
        engine.get_time(),
        Analyzer::posDX, Analyzer::posDY, Analyzer::posDZ,
        Analyzer::velDX, Analyzer::velDY, Analyzer::velDZ,
        Analyzer::rot
    );
}

void Universe::load_cluster(
    const std::filesystem::path& save,
    const bool normal,
    const float dpx, const float dpy, const float dpz,
    const float dvx, const float dvy, const float dvz,
    const float rot[3][3]
) {
    if (save.empty() || !std::filesystem::exists(save) || !std::filesystem::is_directory(save)) return;

    // 1. Загрузка
    std::vector<float> posX, posY, posZ, velX, velY, velZ, temperature, mass;
    std::vector<std::uint8_t> is_dark;
    GalaxySaver::load((save / "galaxy.csv").string(), posX, posY, posZ, velX, velY, velZ, mass, temperature, is_dark);

    // 2. Метаданные
    float meta_time = 0.0f;
    float meta_pos[3] = {0.0f, 0.0f, 0.0f};
    float meta_vel[3] = {0.0f, 0.0f, 0.0f};
    float meta_rot[3][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    GalaxySaver::load_meta(save.string(), meta_time, meta_pos[0], meta_pos[1], meta_pos[2], meta_vel[0], meta_vel[1], meta_vel[2], meta_rot);
    engine.set_time(meta_time);

    // 3. Матрица пользовательского поворота
    const float identity[3][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    const float (*R)[3] = rot ? rot : identity;

    // 4. Центр вращения позиций (0 если normal, иначе meta_pos)
    const float cx = normal ? 0.0f : meta_pos[0];
    const float cy = normal ? 0.0f : meta_pos[1];
    const float cz = normal ? 0.0f : meta_pos[2];

    // 5. Цикл добавления частиц
    // Примечание: При загрузке большого количества частиц вызов add_particle в цикле может быть медленным.
    // В будущем это можно оптимизировать, добавив в PhysicsEngine метод batch_add_particles.
    for (size_t i = 0; i < posX.size(); ++i) {
        float x = posX[i], y = posY[i], z = posZ[i];
        float vx = velX[i], vy = velY[i], vz = velZ[i];

        // --- ПОЗИЦИИ ---
        // Нормализация
        if (normal) {
            float dx = x - meta_pos[0];
            float dy = y - meta_pos[1];
            float dz = z - meta_pos[2];
            x = meta_rot[0][0]*dx + meta_rot[0][1]*dy + meta_rot[0][2]*dz;
            y = meta_rot[1][0]*dx + meta_rot[1][1]*dy + meta_rot[1][2]*dz;
            z = meta_rot[2][0]*dx + meta_rot[2][1]*dy + meta_rot[2][2]*dz;
        }

        // Поворот вокруг центра
        float dx_local = x - cx;
        float dy_local = y - cy;
        float dz_local = z - cz;

        float x_rot = R[0][0]*dx_local + R[0][1]*dy_local + R[0][2]*dz_local;
        float y_rot = R[1][0]*dx_local + R[1][1]*dy_local + R[1][2]*dz_local;
        float z_rot = R[2][0]*dx_local + R[2][1]*dy_local + R[2][2]*dz_local;

        float x_final = x_rot + cx + dpx;
        float y_final = y_rot + cy + dpy;
        float z_final = z_rot + cz + dpz;

        // --- СКОРОСТИ ---
        // Нормализация (если normal)
        if (normal) {
            float dvx_m = vx - meta_vel[0];
            float dvy_m = vy - meta_vel[1];
            float dvz_m = vz - meta_vel[2];
            vx = meta_rot[0][0]*dvx_m + meta_rot[0][1]*dvy_m + meta_rot[0][2]*dvz_m;
            vy = meta_rot[1][0]*dvx_m + meta_rot[1][1]*dvy_m + meta_rot[1][2]*dvz_m;
            vz = meta_rot[2][0]*dvx_m + meta_rot[2][1]*dvy_m + meta_rot[2][2]*dvz_m;
        }

        // Поворот скоростей
        float vx_rot = R[0][0]*vx + R[0][1]*vy + R[0][2]*vz;
        float vy_rot = R[1][0]*vx + R[1][1]*vy + R[1][2]*vz;
        float vz_rot = R[2][0]*vx + R[2][1]*vy + R[2][2]*vz;

        // Добавление пользовательского смещения скоростей
        float vx_final = vx_rot + dvx;
        float vy_final = vy_rot + dvy;
        float vz_final = vz_rot + dvz;

        engine.add_particle(
            mass[i],
            temperature[i],
            x_final, y_final, z_final,
            vx_final, vy_final, vz_final,
            is_dark[i]
        );
    }
}

void Universe::density_profile(float* bin_r, float* b_density, float* dm_density) {
    // Используем стабильный кадр для анализа
    const CpuBuffers& data = engine.get_cpu_buffers();

    Analyzer::prepare_data(
        data.posX, data.posY, data.posZ,
        data.velX, data.velY, data.velZ,
        data.mass, data.is_dark
    );

    Analyzer::density_profile(
        bin_r, b_density, dm_density,
        data.posX, data.posY, data.posZ,
        data.mass, data.is_dark
    );
}

void Universe::rotation_curve(float* r_b, float* b_tang_vel, float* r_dm, float* dm_tang_vel) {
    // Используем стабильный кадр для анализа
    const CpuBuffers& data = engine.get_cpu_buffers();

    Analyzer::prepare_data(
        data.posX, data.posY, data.posZ,
        data.velX, data.velY, data.velZ,
        data.mass, data.is_dark
    );

    Analyzer::rotation_curve(
        r_b, b_tang_vel, r_dm, dm_tang_vel,
        data.posX, data.posY, data.posZ,
        data.velX, data.velY, data.velZ,
        data.is_dark
    );
}