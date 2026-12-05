#pragma once

#include <vector>
#include <cstdint>
#include "opencl_manager.h"


// ============================================================================
//  Удобные структуры данных с CPU и GPU буферами
// ============================================================================

struct CpuBuffers {
    std::vector<float> accX, accY, accZ;
    std::vector<float> posX, posY, posZ;
    std::vector<float> velX, velY, velZ;
    std::vector<float> mass;
    std::vector<float> energy;
    std::vector<float> energy_delta;
    std::vector<uint8_t> is_dark;
};

struct GpuBuffers {
    cl_mem d_accX          = nullptr;
    cl_mem d_accY          = nullptr;
    cl_mem d_accZ          = nullptr;

    cl_mem d_posX          = nullptr;
    cl_mem d_posY          = nullptr;
    cl_mem d_posZ          = nullptr;

    cl_mem d_velX          = nullptr;
    cl_mem d_velY          = nullptr;
    cl_mem d_velZ          = nullptr;
    
    cl_mem d_mass          = nullptr;
    cl_mem d_energy        = nullptr;
    cl_mem d_energy_delta  = nullptr;
    cl_mem d_density       = nullptr;
    cl_mem d_pressure      = nullptr;
    cl_mem d_sound_speed   = nullptr;
    cl_mem d_is_dark       = nullptr;
};

// ============================================================================
//  Хранилище данных с CPU и GPU буферами для расчёта и рендера.
//
//  На данный момент простое устройство и api, рассчитанное
//  на один поток работы.
// ============================================================================
class DataStorage {
public:
    explicit DataStorage(OpenCLManager& clm);
    ~DataStorage();

    // Защита от копирования
    DataStorage(const DataStorage&) = delete;
    DataStorage& operator=(const DataStorage&) = delete;

    // Инициализация
    void initialize(size_t max_particles);  // создаёт буферы под максимальное кол-во частиц\
    
    void clear();

    void add(
        float px, float py, float pz,
        float vx, float vy, float vz,
        float m, float u, uint8_t dm
    );

    // Геттеры цельных структур
    CpuBuffers& get_cpu_buffers() { return cpu_buffers_; }
    GpuBuffers& get_gpu_buffers() { return gpu_buffers_; }

    // Геттеры отдельных CPU-буферов
    std::vector<float>& accX() { return cpu_buffers_.accX; }
    std::vector<float>& accY() { return cpu_buffers_.accY; }
    std::vector<float>& accZ() { return cpu_buffers_.accZ; }
    std::vector<float>& posX() { return cpu_buffers_.posX; }
    std::vector<float>& posY() { return cpu_buffers_.posY; }
    std::vector<float>& posZ() { return cpu_buffers_.posZ; }
    std::vector<float>& velX() { return cpu_buffers_.velX; }
    std::vector<float>& velY() { return cpu_buffers_.velY; }
    std::vector<float>& velZ() { return cpu_buffers_.velZ; }
    std::vector<float>& mass() { return cpu_buffers_.mass; }
    std::vector<float>& energy() { return cpu_buffers_.energy; }
    std::vector<float>& energy_delta() { return cpu_buffers_.energy_delta; }
    std::vector<uint8_t>& is_dark() { return cpu_buffers_.is_dark; }

    // Геттеры отдельных GPU-буферов
    cl_mem& d_accX() { return gpu_buffers_.d_accX; }
    cl_mem& d_accY() { return gpu_buffers_.d_accY; }
    cl_mem& d_accZ() { return gpu_buffers_.d_accZ; }
    cl_mem& d_posX() { return gpu_buffers_.d_posX; }
    cl_mem& d_posY() { return gpu_buffers_.d_posY; }
    cl_mem& d_posZ() { return gpu_buffers_.d_posZ; }
    cl_mem& d_velX() { return gpu_buffers_.d_velX; }
    cl_mem& d_velY() { return gpu_buffers_.d_velY; }
    cl_mem& d_velZ() { return gpu_buffers_.d_velZ; }
    cl_mem& d_mass() { return gpu_buffers_.d_mass; }
    cl_mem& d_energy() { return gpu_buffers_.d_energy; }
    cl_mem& d_energy_delta() { return gpu_buffers_.d_energy_delta; }
    cl_mem& d_density() { return gpu_buffers_.d_density; }
    cl_mem& d_pressure() { return gpu_buffers_.d_pressure; }
    cl_mem& d_sound_speed() { return gpu_buffers_.d_sound_speed; }
    cl_mem& d_is_dark() { return gpu_buffers_.d_is_dark; }

    // Синхронизация CPU <-> GPU
    void upload_to_gpu();
    void download_from_gpu();

    // Инфо о кол-ве частиц
    size_t get_max_particles() const { return max_particles_; }
    size_t get_current_particles() const { return current_particles_; }

private:
    OpenCLManager& clm_;

    CpuBuffers cpu_buffers_;
    GpuBuffers gpu_buffers_;


    size_t max_particles_ = 0;
    size_t current_particles_ = 0;

    void release_gpu(); // освобождает буферы gpu (nullptr)
    void clear_cpu();   // заполняет буферы cpu нулями
};
 