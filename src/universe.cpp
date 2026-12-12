#include "universe.h"
#include "analyzer.h"
#include "data_storage.h"

#include <nlohmann/json.hpp>
#include <filesystem>

#include <random>
#include <cmath>

#include <algorithm>
#include <stdexcept>

Universe::Universe()
    : physics(),
      viz(),
      engine(physics) {}

void Universe::switch_render(bool flag) {
    if (flag && visualizer == nullptr) {
        visualizer = std::make_unique<Visualizer>(viz);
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
            frame.is_dark,
            N
        );
    }
}

void Universe::add_particle(
    float px, float py, float pz,
    float vx, float vy, float vz,
    float m, bool dm
) {
    engine.add_particle(
        px, py, pz,
        vx, vy, vz,
        m, dm
    );
}

std::pair<size_t, size_t> Universe::get_particle_count() {
    std::pair<float, float> particle_count = {0, 0};

    particle_count.first    = engine.get_count_baryons();
    particle_count.second   = engine.get_count_dark();

    return particle_count;
}

/*
void Universe::save_cluster(const std::filesystem::path& save) {
    if (save.empty()) return;

    // Используем стабильный кадр рендеринга для сохранения
    const CpuBuffers& data = engine.get_cpu_buffers();

    // Сохранение данных частиц в CSV
    GalaxySaver::save(
        save.string(),
        data.posX, data.posY, data.posZ,
        data.velX, data.velY, data.velZ,
        data.mass, data.is_dark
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
    std::vector<float> posX, posY, posZ, velX, velY, velZ, mass;
    std::vector<std::uint8_t> is_dark;

    GalaxySaver::load(
        (save / "galaxy.csv").string(),
        posX, posY, posZ,
        velX, velY, velZ,
        mass, is_dark
    );

    // 2. Метаданные
    float meta_time = 0.0f;
    float meta_pos[3] = {0.0f, 0.0f, 0.0f};
    float meta_vel[3] = {0.0f, 0.0f, 0.0f};
    float meta_rot[3][3] = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f}
    };

    GalaxySaver::load_meta(
        save.string(),
        meta_time,
        meta_pos[0], meta_pos[1], meta_pos[2],
        meta_vel[0], meta_vel[1], meta_vel[2],
        meta_rot
    );

    engine.set_time(meta_time);

    // 3. Матрица пользовательского поворота
    const float identity[3][3] = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f}
    };

    const float (*R)[3] = rot ? rot : identity;

    // 4. Центр вращения позиций
    const float cx = normal ? 0.0f : meta_pos[0];
    const float cy = normal ? 0.0f : meta_pos[1];
    const float cz = normal ? 0.0f : meta_pos[2];

    // 5. Добавление частиц
    for (size_t i = 0; i < posX.size(); ++i) {
        float x = posX[i], y = posY[i], z = posZ[i];
        float vx = velX[i], vy = velY[i], vz = velZ[i];

        // --- ПОЗИЦИИ ---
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

        // Добавление смещения скоростей
        float vx_final = vx_rot + dvx;
        float vy_final = vy_rot + dvy;
        float vz_final = vz_rot + dvz;

        engine.add_particle(
            mass[i],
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
*/