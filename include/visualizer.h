#pragma once

#include "Raylib/raylib.h"
#include "Raylib/rlgl.h"
#include "Raylib/raymath.h"
#include <vector>
#include <cstdint>
#include <algorithm>
#include "config.h"

extern "C" {
    __declspec(dllimport) void __stdcall glDrawArrays(
        unsigned int mode, int first, int count
    );

    __declspec(dllimport) void __stdcall glEnable(
        unsigned int cap
    );
}

static constexpr unsigned int GL_POINTS_VALUE = 0x0000;
static constexpr unsigned int GL_PROGRAM_POINT_SIZE_VALUE = 0x8642;


// Орбитальная камера
struct OrbitCamera {
    Vector3 target = {0.0f, 0.0f, 0.0f};
    float distance = 20.0f;
    float yaw = -45.0f;
    float pitch = 0.0f;
    float mouse_sensitivity = 0.15f;

    void update(float dt);
    Camera get_camera() const;
};

// Свободная камера
struct FreeCamera {
    Vector3 position = {0.0f, 15.0f, 15.0f};
    float yaw = -90.0f;
    float pitch = -20.0f;
    float speed = 50.0f;
    float mouse_sensitivity = 0.15f;

    void update(float dt);
    Camera get_camera() const;
};

// Класс отрисовщика
class Renderer {
public:
    Renderer() = default;
    void init(size_t max_cap);
    void shutdown();
    ~Renderer();

    template<typename CameraType>
    void draw(
        const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
        const std::vector<uint8_t>& is_dark, bool show_dark_matter,
        const std::vector<float>& colors,
        int N,
        const CameraType& camera
    ) {
        if (N == 0) return;

        // Проверка размера: цвета должны быть по 4 float на частицу
        const bool has_colors = (colors.size() >= static_cast<size_t>(N) * 4);

        for (int i = 0; i < N; ++i) {
            float* v = &packed_data_[i * 8];

            v[0] = posX[i];
            v[1] = posY[i];
            v[2] = posZ[i];
            v[3] = is_dark[i] ? 1.0f : 0.0f;       // TYPE

            if (has_colors) {
                v[4] = colors[i * 4 + 0];          // R
                v[5] = colors[i * 4 + 1];          // G
                v[6] = colors[i * 4 + 2];          // B
                v[7] = colors[i * 4 + 3];          // A
            } else {
                // Фолбэк: белый непрозрачный
                v[4] = 1.0f; v[5] = 1.0f; v[6] = 1.0f; v[7] = 1.0f;
            }
        }

        
        rlUpdateVertexBuffer(vbo_, packed_data_.data(), N * 4 * sizeof(float), 0);

        BeginMode3D(camera.get_camera());

        BeginShaderMode(particle_shader_);
        rlEnableVertexArray(vao_);

        int show_dark = show_dark_matter ? 1 : 0;
        SetShaderValue(particle_shader_, show_dark_location_, &show_dark, SHADER_UNIFORM_INT);

        Camera cam = camera.get_camera();

        Matrix view = GetCameraMatrix(cam);
        Matrix projection = MatrixPerspective(cam.fovy * DEG2RAD, (double)GetScreenWidth() / GetScreenHeight(), 0.01, 100000.0);

        Matrix mvp = MatrixMultiply(projection, view);
        SetShaderValueMatrix(particle_shader_, mvp_location_, mvp);

        glEnable(GL_PROGRAM_POINT_SIZE_VALUE);
        glDrawArrays(GL_POINTS_VALUE, 0, N);
        
        rlDisableVertexArray();

        EndShaderMode();
        EndMode3D();
    }

private:
    size_t max_particles_ = 0;
    unsigned int vao_ = 0;
    unsigned int vbo_ = 0;
    std::vector<float> packed_data_;   // X, Y, Z, TYPE, R, G, B, A

    // Шеёдер
    Shader particle_shader_{};
    int mvp_location_ = -1;
    int show_dark_location_ = -1;
};

// Основной класс, соединяющий отрисовщих и камеры
class Visualizer {
public:
    Visualizer(VisualizerConfig& viz_config, size_t max_particles);
    ~Visualizer();

    void draw(
        const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
        const std::vector<uint8_t>& is_dark, const std::vector<float>& range_of_values, int N
    );

private:
    VisualizerConfig& viz_config_;

    // Камеры
    OrbitCamera orbit_camera;
    FreeCamera  free_camera;

    // Отрисовщик
    Renderer renderer;

    bool use_orbit = true;
    bool show_dark_matter = true;

    // Вспомогательная функция для конвертации диапазона значений в цвета
    std::vector<float> map_colors(float& range_min, float& range_max, const std::vector<float>& values, int count);
};