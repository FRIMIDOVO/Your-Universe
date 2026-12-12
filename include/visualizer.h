#pragma once

#include "Raylib/raylib.h"

#include <vector>
#include <cstdint>

#include "config.h"

// Орбитальная камера
struct OrbitCamera {
    Vector3 target = {0.0f, 0.0f, 0.0f};
    float distance = 20.0f;
    float yaw = -45.0f;
    float pitch = 0.0f;
    float mouse_sensitivity = 0.15f;

    void update();
    Camera getCamera() const;
};

// Свободная камера
struct FreeCamera {
    Vector3 position = {0.0f, 15.0f, 15.0f};
    float yaw = -90.0f;
    float pitch = -20.0f;
    float speed = 50.0f;
    float mouse_sensitivity = 0.15f;

    void update();
    Camera getCamera() const;
};

// Класс отрисовщика
class Renderer {
public:
    Renderer() = default;
    void init(size_t max_cap);  // ленивый инит
    void shutdown();            // принудительный деструктор
    ~Renderer() = default;

    void draw(
        const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
        const std::vector<uint8_t>& is_dark,
        const Camera& camera,
        bool show_dark_matter,
        int N
    );

private:
    size_t max_particles_ = 0;

    unsigned int vao_ = 0;  // Vertex Array  Object
    unsigned int vbo_ = 0;  // Vertex Buffer Object

    std::vector<float> packed_data_;

    Shader particle_shader_{};
    int mvp_location_ = -1;
    int show_dark_location_ = -1;
};

// Основной класс визуализации
class Visualizer {
public:
    Visualizer(VisualizerConfig& viz_config);
    ~Visualizer();

    void draw(
        const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
        const std::vector<uint8_t>& is_dark,
        int N
    );

private:
    VisualizerConfig& viz_config_;

    OrbitCamera orbit_camera_;
    FreeCamera free_camera_;
    Renderer renderer_;

    bool use_orbit_ = true;
    bool show_dark_matter_ = true;
};