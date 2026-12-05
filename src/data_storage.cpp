#include "data_storage.h"


DataStorage::DataStorage(OpenCLManager& clm)
    : clm_(clm) {}

DataStorage::~DataStorage() {
    release_gpu();
}

void DataStorage::add(
    float px, float py, float pz,
    float vx, float vy, float vz,
    float m, float u, uint8_t dm
) {
    if (current_particles_ >= max_particles_) {
        throw std::overflow_error("DataStorage: max_particles limit reached.");
    }

    const size_t i = current_particles_;

    cpu_buffers_.posX[i] = px;
    cpu_buffers_.posY[i] = py;
    cpu_buffers_.posZ[i] = pz;

    cpu_buffers_.velX[i] = vx;
    cpu_buffers_.velY[i] = vy;
    cpu_buffers_.velZ[i] = vz;

    cpu_buffers_.accX[i] = 0.0f;
    cpu_buffers_.accY[i] = 0.0f;
    cpu_buffers_.accZ[i] = 0.0f;

    cpu_buffers_.mass[i]         = m;
    cpu_buffers_.energy[i]       = u;
    cpu_buffers_.energy_delta[i] = 0.0f;
    cpu_buffers_.is_dark[i]      = dm;

    ++current_particles_;
}


void DataStorage::initialize(size_t max_particles) {
    if (max_particles == 0) return;

    release_gpu();
    max_particles_ = max_particles;

    // Заполняем CPU-буферы
    auto assign_vec = [&](auto& vec) {
        vec.assign(max_particles, 0);
    };

    assign_vec(cpu_buffers_.accX);
    assign_vec(cpu_buffers_.accY);
    assign_vec(cpu_buffers_.accZ);

    assign_vec(cpu_buffers_.posX);
    assign_vec(cpu_buffers_.posY);
    assign_vec(cpu_buffers_.posZ);

    assign_vec(cpu_buffers_.velX);
    assign_vec(cpu_buffers_.velY);
    assign_vec(cpu_buffers_.velZ);

    assign_vec(cpu_buffers_.mass);
    assign_vec(cpu_buffers_.energy);
    assign_vec(cpu_buffers_.energy_delta);

    assign_vec(cpu_buffers_.is_dark);

    // Заполняем GPU-буферы
    auto create_buf = [&](auto& ptr) {
        ptr = clm_.createBuffer(max_particles * sizeof(float), CL_MEM_READ_WRITE);
    };

    create_buf(gpu_buffers_.d_accX);
    create_buf(gpu_buffers_.d_accY);
    create_buf(gpu_buffers_.d_accZ);

    create_buf(gpu_buffers_.d_posX);
    create_buf(gpu_buffers_.d_posY);
    create_buf(gpu_buffers_.d_posZ);

    create_buf(gpu_buffers_.d_velX);
    create_buf(gpu_buffers_.d_velY);
    create_buf(gpu_buffers_.d_velZ);

    create_buf(gpu_buffers_.d_mass);
    create_buf(gpu_buffers_.d_energy);
    create_buf(gpu_buffers_.d_energy_delta);
    create_buf(gpu_buffers_.d_density);
    create_buf(gpu_buffers_.d_pressure);
    create_buf(gpu_buffers_.d_sound_speed);
    gpu_buffers_.d_is_dark = clm_.createBuffer(max_particles * sizeof(uint8_t), CL_MEM_READ_WRITE);
}

void DataStorage::clear() {
    clear_cpu();
}

void DataStorage::release_gpu() {
    // Очистка GPU-буферов
    auto clear_buf = [](auto& ptr) {
        if (ptr != nullptr) {
            clReleaseMemObject(ptr);
            ptr = nullptr;
        }
    };

    clear_buf(gpu_buffers_.d_accX);
    clear_buf(gpu_buffers_.d_accY);
    clear_buf(gpu_buffers_.d_accZ);

    clear_buf(gpu_buffers_.d_posX);
    clear_buf(gpu_buffers_.d_posY);
    clear_buf(gpu_buffers_.d_posZ);

    clear_buf(gpu_buffers_.d_velX);
    clear_buf(gpu_buffers_.d_velY);
    clear_buf(gpu_buffers_.d_velZ);

    clear_buf(gpu_buffers_.d_mass);
    clear_buf(gpu_buffers_.d_energy);
    clear_buf(gpu_buffers_.d_energy_delta);
    clear_buf(gpu_buffers_.d_density);
    clear_buf(gpu_buffers_.d_pressure);
    clear_buf(gpu_buffers_.d_sound_speed);
    clear_buf(gpu_buffers_.d_is_dark);
}

void DataStorage::clear_cpu() {
    current_particles_ = 0;

    // Заполнение CPU-буферов нулями без перевыделения памяти
    auto zero_buf = [](auto& vec) {
        std::fill(vec.begin(), vec.end(), 0);
    };

    zero_buf(cpu_buffers_.accX);
    zero_buf(cpu_buffers_.accY);
    zero_buf(cpu_buffers_.accZ);

    zero_buf(cpu_buffers_.posX);
    zero_buf(cpu_buffers_.posY);
    zero_buf(cpu_buffers_.posZ);

    zero_buf(cpu_buffers_.velX);
    zero_buf(cpu_buffers_.velY);
    zero_buf(cpu_buffers_.velZ);

    zero_buf(cpu_buffers_.mass);
    zero_buf(cpu_buffers_.energy);
    zero_buf(cpu_buffers_.energy_delta);
    zero_buf(cpu_buffers_.is_dark);
}



void DataStorage::upload_to_gpu() {
    if (current_particles_ == 0) return;

    auto upload = [&](cl_mem dst, const auto& src_vec) {
        using T = typename std::decay_t<decltype(src_vec)>::value_type;
        const size_t bytes = current_particles_ * sizeof(T);
        clm_.writeBufferAsync(dst, src_vec.data(), bytes);
    };

    upload(gpu_buffers_.d_accX, cpu_buffers_.accX);
    upload(gpu_buffers_.d_accY, cpu_buffers_.accY);
    upload(gpu_buffers_.d_accZ, cpu_buffers_.accZ);

    upload(gpu_buffers_.d_posX, cpu_buffers_.posX);
    upload(gpu_buffers_.d_posY, cpu_buffers_.posY);
    upload(gpu_buffers_.d_posZ, cpu_buffers_.posZ);

    upload(gpu_buffers_.d_velX, cpu_buffers_.velX);
    upload(gpu_buffers_.d_velY, cpu_buffers_.velY);
    upload(gpu_buffers_.d_velZ, cpu_buffers_.velZ);

    upload(gpu_buffers_.d_mass, cpu_buffers_.mass);
    upload(gpu_buffers_.d_energy, cpu_buffers_.energy);
    upload(gpu_buffers_.d_energy_delta, cpu_buffers_.energy_delta);
    upload(gpu_buffers_.d_is_dark, cpu_buffers_.is_dark);

    // Ждём завершения асинхронной записи
    clm_.finish_queue();
}

void DataStorage::download_from_gpu() {
    if (current_particles_ == 0) return;

    auto download = [&](auto& dst_vec, cl_mem src) {
        using T = typename std::decay_t<decltype(dst_vec)>::value_type;
        const size_t bytes = current_particles_ * sizeof(T);
        clm_.readBufferAsync(src, dst_vec.data(), bytes);
    };

    download(cpu_buffers_.accX, gpu_buffers_.d_accX);
    download(cpu_buffers_.accY, gpu_buffers_.d_accY);
    download(cpu_buffers_.accZ, gpu_buffers_.d_accZ);

    download(cpu_buffers_.posX, gpu_buffers_.d_posX);
    download(cpu_buffers_.posY, gpu_buffers_.d_posY);
    download(cpu_buffers_.posZ, gpu_buffers_.d_posZ);

    download(cpu_buffers_.velX, gpu_buffers_.d_velX);
    download(cpu_buffers_.velY, gpu_buffers_.d_velY);
    download(cpu_buffers_.velZ, gpu_buffers_.d_velZ);

    download(cpu_buffers_.mass, gpu_buffers_.d_mass);
    download(cpu_buffers_.energy, gpu_buffers_.d_energy);
    download(cpu_buffers_.energy_delta, gpu_buffers_.d_energy_delta);
    download(cpu_buffers_.is_dark, gpu_buffers_.d_is_dark);

    // Ждём завершения асинхронного чтения
    clm_.finish_queue();
}
