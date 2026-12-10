#pragma once

#include <cstdint>
#include <vector>

#include "opencl_manager.h"

// ============================================================================
//  Пространственная хэш-сетка для ускорения поиска соседей в SPH.
//
//  В сетку добавляются только барионные частицы.
//  Каждая ячейка кодируется 64-битным ключом из трёх координат по 21 биту.
//
//  build() для каждой частицы высчитывает ключ ячейки,
//  сортирует индексы, формирует уникальные ключи и диапазоны.
// ============================================================================
class SpatialGrid {
public:
    explicit SpatialGrid(OpenCLManager& clm);
    ~SpatialGrid();

    SpatialGrid(const SpatialGrid&) = delete;
    SpatialGrid& operator=(const SpatialGrid&) = delete;

    // Устанавливает размер стороны одной ячейки.
    void set_cell_size(float cell_size);

    // Перестраивает сетку по текущему расположению частиц.
    void build(
        const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
        const std::vector<uint8_t>& is_dark,
        int N
    );

    // GPU-буферы, используемые SPH-ядром.
    cl_mem getUniqueKeys()    const { return d_unique_keys_; }
    cl_mem getSortedIndices() const { return d_sorted_indices_; }
    cl_mem getCellStart()     const { return d_cell_start_; }
    cl_mem getCellCount()     const { return d_cell_count_; }

    // Количество непустых ячеек.
    int getNumUniqueCells() const { return num_unique_cells_; }

    // Смещение координат при формировании ключа.
    int getOffset() const { return kCoordinateOffset; }

    // Обратный размер ячейки: 1 / cell_size.
    float getInvCellSize() const { return inv_cell_size_; }

private:
    // Три координаты по 21 биту помещаются в один uint64_t.
    static constexpr int kBitsPerAxis = 21;
    static constexpr int kCoordinateOffset = 1 << 20;

    static constexpr uint64_t kAxisMask = (uint64_t{1} << kBitsPerAxis) - 1;

    OpenCLManager& clm_;

    // ---------------- GPU BUFFERS ----------------

    cl_mem d_unique_keys_ = nullptr;
    cl_mem d_sorted_indices_ = nullptr;
    cl_mem d_cell_start_ = nullptr;
    cl_mem d_cell_count_ = nullptr;

    // ---------------- CPU BUFFERS ----------------

    // Ключ ячейки для каждой барионной частицы.
    std::vector<uint64_t> cell_keys_;

    // Связь компактного индекса бариона с исходным индексом частицы.
    std::vector<uint32_t> baryon_to_global_;

    // Индексы барионов после сортировки.
    std::vector<uint32_t> order_;

    // Глобальные индексы частиц в отсортированном порядке.
    std::vector<uint32_t> sorted_global_indices_;

    // Информация о занятых ячейках.
    std::vector<uint64_t> unique_cell_keys_;
    std::vector<int> cell_starts_;
    std::vector<int> cell_counts_;

    // ---------------- PARAMETERS ----------------

    int buffer_capacity_ = 0;
    int num_unique_cells_ = 0;

    float cell_size_ = 1.0f;
    float inv_cell_size_ = 1.0f;

    // ---------------- INTERNAL METHODS ----------------

    // Управление памятью.
    void ensure_capacity(int required_particles);
    void release_buffers() noexcept;

    // Преобразование координат ячейки в 64-битный ключ.
    uint64_t make_key(int64_t x, int64_t y, int64_t z) const;

    // Подсчёт барионных частиц.
    int count_baryons(
        const std::vector<uint8_t>& is_dark,
        int N
    ) const;

    // Вычисление ключей и сбор исходных индексов барионов.
    void collect_baryons(
        const std::vector<float>& posX,
        const std::vector<float>& posY,
        const std::vector<float>& posZ,
        const std::vector<uint8_t>& is_dark,
        int N
    );

    // Сортировка частиц по ключам ячеек.
    void sort_particles(int baryon_count);

    // Формирование уникальных ключей и диапазонов частиц.
    void build_cell_ranges(int baryon_count);

    // Передача подготовленных данных на GPU.
    void upload_to_gpu(int baryon_count);
};