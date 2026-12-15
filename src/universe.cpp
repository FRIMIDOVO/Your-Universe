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

void Universe::density_profile(float* bin_r, float* b_density, float* dm_density) {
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