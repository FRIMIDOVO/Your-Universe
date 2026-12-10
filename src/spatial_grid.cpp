#include "spatial_grid.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

// Освобождение OpenCL-буфера.
void release_opencl_buffer(cl_mem& buffer) {
    if (buffer != nullptr) {
        clReleaseMemObject(buffer);
        buffer = nullptr;
    }
}

} // namespace


// ============================================================
// CONSTRUCTOR / DESTRUCTOR
// ============================================================

SpatialGrid::SpatialGrid(OpenCLManager& clm)
    : clm_(clm) {
}

SpatialGrid::~SpatialGrid() {
    release_buffers();
}


// ============================================================
// CONFIGURATION
// ============================================================

void SpatialGrid::set_cell_size(float cell_size) {
    if (!std::isfinite(cell_size) || cell_size <= 0.0f) {
        throw std::invalid_argument(
            "SpatialGrid: cell size must be greater than zero."
        );
    }

    cell_size_ = cell_size;
    inv_cell_size_ = 1.0f / cell_size_;

    if (!std::isfinite(inv_cell_size_)) {
        throw std::invalid_argument(
            "SpatialGrid: cell size is too small."
        );
    }
}


// ============================================================
// MEMORY MANAGEMENT
// ============================================================

void SpatialGrid::release_buffers() noexcept {
    release_opencl_buffer(d_unique_keys_);
    release_opencl_buffer(d_sorted_indices_);
    release_opencl_buffer(d_cell_start_);
    release_opencl_buffer(d_cell_count_);

    buffer_capacity_ = 0;
}


void SpatialGrid::ensure_capacity(int required_particles) {
    if (required_particles <= buffer_capacity_) {
        return;
    }

    // Перед освобождением старых буферов завершаем
    // операции, которые могли использовать их.
    clFinish(clm_.getQueue());

    const size_t key_bytes =
        static_cast<size_t>(required_particles) * sizeof(uint64_t);

    const size_t index_bytes =
        static_cast<size_t>(required_particles) * sizeof(uint32_t);

    const size_t range_bytes =
        static_cast<size_t>(required_particles) * sizeof(int);

    // Сначала создаём новые буферы.
    // Если выделение памяти завершится ошибкой,
    // старые буферы останутся действительными.
    cl_mem new_unique_keys = nullptr;
    cl_mem new_sorted_indices = nullptr;
    cl_mem new_cell_start = nullptr;
    cl_mem new_cell_count = nullptr;

    try {
        new_unique_keys =
            clm_.createBuffer(key_bytes, CL_MEM_READ_WRITE);

        new_sorted_indices =
            clm_.createBuffer(index_bytes, CL_MEM_READ_WRITE);

        new_cell_start =
            clm_.createBuffer(range_bytes, CL_MEM_READ_WRITE);

        new_cell_count =
            clm_.createBuffer(range_bytes, CL_MEM_READ_WRITE);
    }
    catch (...) {
        release_opencl_buffer(new_unique_keys);
        release_opencl_buffer(new_sorted_indices);
        release_opencl_buffer(new_cell_start);
        release_opencl_buffer(new_cell_count);
        throw;
    }

    // Теперь старые буферы можно освободить.
    release_buffers();

    d_unique_keys_ = new_unique_keys;
    d_sorted_indices_ = new_sorted_indices;
    d_cell_start_ = new_cell_start;
    d_cell_count_ = new_cell_count;

    buffer_capacity_ = required_particles;

    // Увеличиваем CPU-буферы только при необходимости.
    cell_keys_.resize(required_particles);
    baryon_to_global_.resize(required_particles);
    order_.resize(required_particles);
    sorted_global_indices_.resize(required_particles);

    unique_cell_keys_.resize(required_particles);
    cell_starts_.resize(required_particles);
    cell_counts_.resize(required_particles);
}


// ============================================================
// CELL KEY GENERATION
// ============================================================

uint64_t SpatialGrid::make_key(
    int64_t x,
    int64_t y,
    int64_t z
) const {

    // Допустимый диапазон каждой координаты:
    // [-2^20, 2^20 - 1].
    //
    // Нельзя просто обрезать старшие биты:
    // это приведёт к совпадению ключей разных ячеек.

    const auto valid_coordinate = [](int64_t value) {
        return value >= -static_cast<int64_t>(kCoordinateOffset)
            && value < static_cast<int64_t>(kCoordinateOffset);
    };

    if (!valid_coordinate(x) ||
        !valid_coordinate(y) ||
        !valid_coordinate(z)) {

        throw std::out_of_range(
            "SpatialGrid: cell coordinate is outside the key range."
        );
    }

    // Переносим координаты в положительный диапазон.
    const uint64_t ux = static_cast<uint64_t>(x + kCoordinateOffset);
    const uint64_t uy = static_cast<uint64_t>(y + kCoordinateOffset);
    const uint64_t uz = static_cast<uint64_t>(z + kCoordinateOffset);

    // Упаковываем три координаты в один 64-битный ключ.
    return (ux & kAxisMask)
         | ((uy & kAxisMask) << kBitsPerAxis)
         | ((uz & kAxisMask) << (2 * kBitsPerAxis));
}


// ============================================================
// PARTICLE COLLECTION
// ============================================================

int SpatialGrid::count_baryons(
    const std::vector<uint8_t>& is_dark,
    int N
) const {

    int count = 0;

    for (int i = 0; i < N; ++i) {
        if (!is_dark[i]) {
            ++count;
        }
    }

    return count;
}


void SpatialGrid::collect_baryons(
    const std::vector<float>& posX,
    const std::vector<float>& posY,
    const std::vector<float>& posZ,
    const std::vector<uint8_t>& is_dark,
    int N
) {

    int baryon_index = 0;

    for (int i = 0; i < N; ++i) {

        // Тёмная материя не участвует в SPH.
        if (is_dark[i]) {
            continue;
        }

        const float x = posX[i];
        const float y = posY[i];
        const float z = posZ[i];

        if (!std::isfinite(x) ||
            !std::isfinite(y) ||
            !std::isfinite(z)) {

            throw std::invalid_argument(
                "SpatialGrid: particle position contains NaN or infinity."
            );
        }

        // Определяем координаты ячейки.
        //
        // floor() необходим для корректной работы
        // с отрицательными координатами.
        const double cell_x = std::floor(
            static_cast<double>(x) * inv_cell_size_
        );

        const double cell_y = std::floor(
            static_cast<double>(y) * inv_cell_size_
        );

        const double cell_z = std::floor(
            static_cast<double>(z) * inv_cell_size_
        );

        const double min_cell = -static_cast<double>(kCoordinateOffset);
        const double max_cell =  static_cast<double>(kCoordinateOffset - 1);

        // Проверяем диапазон до преобразования в int64_t.
        if (!std::isfinite(cell_x) ||
            !std::isfinite(cell_y) ||
            !std::isfinite(cell_z) ||
            cell_x < min_cell || cell_x > max_cell ||
            cell_y < min_cell || cell_y > max_cell ||
            cell_z < min_cell || cell_z > max_cell) {

            throw std::out_of_range(
                "SpatialGrid: particle is outside the supported grid range."
            );
        }

        const int64_t cx = static_cast<int64_t>(cell_x);
        const int64_t cy = static_cast<int64_t>(cell_y);
        const int64_t cz = static_cast<int64_t>(cell_z);

        // Вычисляем ключ ячейки.
        cell_keys_[baryon_index] = make_key(cx, cy, cz);

        // Сохраняем исходный индекс частицы.
        baryon_to_global_[baryon_index] =
            static_cast<uint32_t>(i);

        ++baryon_index;
    }
}


// ============================================================
// PARTICLE SORTING
// ============================================================

void SpatialGrid::sort_particles(int baryon_count) {
    std::iota(
        order_.begin(),
        order_.begin() + baryon_count,
        uint32_t{0}
    );

    // Сортируем индексы по ключам ячеек.
    // Сами массивы частиц при этом не перемещаются.
    std::sort(
        order_.begin(),
        order_.begin() + baryon_count,
        [this](uint32_t a, uint32_t b) {
            return cell_keys_[a] < cell_keys_[b];
        }
    );

    // Восстанавливаем глобальные индексы частиц.
    for (int i = 0; i < baryon_count; ++i) {

        const uint32_t compact_index = order_[i];

        sorted_global_indices_[i] =
            baryon_to_global_[compact_index];
    }
}


// ============================================================
// CELL RANGE GENERATION
// ============================================================

void SpatialGrid::build_cell_ranges(int baryon_count) {
    num_unique_cells_ = 0;

    if (baryon_count == 0) return;

    uint64_t previous_key = std::numeric_limits<uint64_t>::max();

    int current_cell_start = 0;

    for (int i = 0; i < baryon_count; ++i) {

        const uint32_t compact_index = order_[i];
        const uint64_t key = cell_keys_[compact_index];

        if (key == previous_key) continue;

        // Закрываем предыдущую ячейку.
        if (num_unique_cells_ > 0) {
            cell_counts_[num_unique_cells_ - 1] = i - current_cell_start;
        }

        // Начинаем новую ячейку.
        previous_key = key;
        current_cell_start = i;

        unique_cell_keys_[num_unique_cells_] = key;
        cell_starts_[num_unique_cells_] = i;

        ++num_unique_cells_;
    }

    // Закрываем последнюю ячейку
    cell_counts_[num_unique_cells_ - 1] = baryon_count - current_cell_start;
}

void SpatialGrid::upload_to_gpu(int baryon_count) {
    if (baryon_count == 0 || num_unique_cells_ == 0) return;

    clm_.writeBufferAsync(
        d_sorted_indices_,
        sorted_global_indices_.data(),
        static_cast<size_t>(baryon_count) * sizeof(uint32_t)
    );

    clm_.writeBufferAsync(
        d_unique_keys_,
        unique_cell_keys_.data(),
        static_cast<size_t>(num_unique_cells_) * sizeof(uint64_t)
    );

    clm_.writeBufferAsync(
        d_cell_start_,
        cell_starts_.data(),
        static_cast<size_t>(num_unique_cells_) * sizeof(int)
    );

    clm_.writeBufferAsync(
        d_cell_count_,
        cell_counts_.data(),
        static_cast<size_t>(num_unique_cells_) * sizeof(int)
    );
}

void SpatialGrid::build(
    const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
    const std::vector<uint8_t>& is_dark,
    int N
) {
    num_unique_cells_ = 0;

    if (N == 0) return;

    // Считаем количество барионных частиц.
    const int baryon_count = count_baryons(is_dark, N);

    // Если барионов нет, гидродинамическая сетка пуста
    if (baryon_count == 0) { return; }

    // Проверяем и при необходимости увеличиваем буферы
    ensure_capacity(baryon_count);

    // Собираем барионы и вычисляем ключи их ячеек
    collect_baryons(
        posX, posY, posZ,
        is_dark,
        N
    );

    // Сортируем частицы по ключам
    sort_particles(baryon_count);

    // Формируем список занятых ячеек и диапазоны частиц
    build_cell_ranges(baryon_count);

    // Передаём подготовленные данные на GPU
    upload_to_gpu(baryon_count);
}