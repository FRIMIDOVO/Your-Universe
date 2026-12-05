#include "visualizer.h"
#include <cstring>


void Renderer::init(size_t max_cap) {
    max_particles_ = max_cap;

    particle_shader_ = LoadShader("bin/shaders/particle.vs", "bin/shaders/particle.fs");

    // X, Y, Z, TYPE, R, G, B, A — 8 float на частицу
    packed_data_.resize(max_particles_ * 8);

    mvp_location_       = GetShaderLocation(particle_shader_, "mvp");
    show_dark_location_ = GetShaderLocation(particle_shader_, "showDarkMatter");

    vao_ = rlLoadVertexArray();
    rlEnableVertexArray(vao_);

    vbo_ = rlLoadVertexBuffer(nullptr, max_particles_ * 8 * sizeof(float), true);

    const int stride = 8 * sizeof(float);

    // Атрибут 0: pos (3 float, offset 0)
    rlEnableVertexBuffer(vbo_);
    rlSetVertexAttribute(0, 3, RL_FLOAT, false, stride, 0);
    rlEnableVertexAttribute(0);

    // Атрибут 1: type (1 float, offset 3*sizeof(float))
    rlSetVertexAttribute(1, 1, RL_FLOAT, false, stride, 3 * sizeof(float));
    rlEnableVertexAttribute(1);

    // Атрибут 2: color (4 float, offset 4*sizeof(float))
    rlSetVertexAttribute(2, 4, RL_FLOAT, false, stride, 4 * sizeof(float));
    rlEnableVertexAttribute(2);

    rlDisableVertexBuffer();
    rlDisableVertexArray();
}

void Renderer::shutdown() {
    if (particle_shader_.id != 0) {
        UnloadShader(particle_shader_);
        particle_shader_ = {};
    }

    if (vbo_ != 0) {
        rlUnloadVertexBuffer(vbo_);
        vbo_ = 0;
    }

    if (vao_ != 0) {
        rlUnloadVertexArray(vao_);
        vao_ = 0;
    }
}

Renderer::~Renderer() {
    shutdown();
}

Visualizer::Visualizer(VisualizerConfig& viz_config, size_t max_particles) : viz_config_(viz_config), renderer() {
    SetTraceLogLevel(LOG_ERROR);

    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(viz_config_.window_width, viz_config_.window_height, "My Universe");
    SetTargetFPS(viz_config_.target_fps);

    renderer.init(max_particles);
}


Visualizer::~Visualizer() {
    renderer.shutdown();
    CloseWindow();
}

void Visualizer::draw(
    const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
    const std::vector<uint8_t>& is_dark, const std::vector<float>& range_of_values, int N
)
{
    float dt = GetFrameTime();

    // Смена камеры
    if (IsKeyPressed(KEY_TAB)) use_orbit = !use_orbit;

    if (IsKeyPressed(KEY_T)) show_dark_matter = !show_dark_matter;

    // Апдейт активной камеры
    if (use_orbit)  orbit_camera.update(dt);
    else            free_camera.update(dt);

    // Начинаем отрисовку
    BeginDrawing();
    ClearBackground(BLACK); // цвет фона

    // Конвертируем диапазон значений(температура, к примеру) в цвета
    std::vector<float> colors = map_colors(viz_config_.range_min, viz_config_.range_max, range_of_values, N);

    // Рисуем вид активной камеры
    if (use_orbit) {
        renderer.draw(posX, posY, posZ, is_dark, show_dark_matter, colors, N, orbit_camera);
    } else {
        renderer.draw(posX, posY, posZ, is_dark, show_dark_matter, colors, N, free_camera);
    }

    // UI
    DrawFPS(10, 10);

    // Заканчиваем отрисовку
    EndDrawing();
}

std::vector<float> Visualizer::map_colors(float range_min, float range_max, const std::vector<float>& values, int count) {
    if (values.empty() || count <= 0) return {};

    const size_t n = std::min<size_t>(count, values.size());
    std::vector<float> colors(n * 4);

    const float range = range_max - range_min;
    const float inv_range = (range > 1e-8f) ? (1.0f / range) : 0.0f;

    // Опорные точки градиента: {позиция t, R, G, B, Alpha}
    struct Stop { float t, r, g, b, a; };
    constexpr Stop stops[] = {
        { 0.00f, 0.04f, 0.08f, 0.28f, 0.25f }, // Холодный разреженный газ (тёмно-синий)
        { 0.25f, 0.12f, 0.45f, 0.85f, 0.45f }, // Средняя плотность (насыщенный голубой)
        { 0.55f, 0.95f, 0.65f, 0.20f, 0.70f }, // Нагрев (тёплый золотисто-янтарный)
        { 0.80f, 1.00f, 0.35f, 0.10f, 0.88f }, // Сильное сжатие (яркий оранжево-красный)
        { 1.00f, 1.00f, 0.96f, 0.88f, 1.00f }  // Ядро / ударная волна (раскалённый белый)
    };
    constexpr int num_stops = sizeof(stops) / sizeof(stops[0]);

    for (size_t i = 0; i < n; ++i) {
        float t = (inv_range > 0.0f) ? (values[i] - range_min) * inv_range : 0.5f;
        t = std::clamp(t, 0.0f, 1.0f);

        // Находим нужный сегмент между опорными точками
        int idx = 0;
        while (idx < num_stops - 2 && t > stops[idx + 1].t) {
            ++idx;
        }

        const Stop& s0 = stops[idx];
        const Stop& s1 = stops[idx + 1];

        // Локальный прогресс внутри сегмента [0..1]
        float k = (t - s0.t) / (s1.t - s0.t);

        // Кубическое сглаживание (S-кривая): убирает резкие изломы на стыках цветов
        k = k * k * (3.0f - 2.0f * k);

        colors[i * 4 + 0] = s0.r + (s1.r - s0.r) * k;
        colors[i * 4 + 1] = s0.g + (s1.g - s0.g) * k;
        colors[i * 4 + 2] = s0.b + (s1.b - s0.b) * k;
        colors[i * 4 + 3] = s0.a + (s1.a - s0.a) * k;
    }

    return colors;
}


void OrbitCamera::update(float dt) {
    // Вращение вокруг цели (ПКМ)
    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
        //DisableCursor();
        Vector2 delta = GetMouseDelta();
        yaw -= delta.x * mouse_sensitivity;
        pitch += delta.y * mouse_sensitivity;
        
        // Ограничиваем наклон, чтобы не переворачивалась
        if (pitch > 89.0f) pitch = 89.0f;
        if (pitch < -89.0f) pitch = -89.0f;
    } else {
        //EnableCursor();
    }

    // Приближение/Отдаление (Колесико)
    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        distance -= wheel * (distance * 0.1f);
        if (distance < 1.0f) distance = 1.0f; // Не даем пролететь сквозь центр
    }

    // Перемещение цели (WASD)
    float speed = distance * 0.5f * dt;

    float yawRad = yaw * DEG2RAD;

    // Направление взгляда по горизонтали
    Vector3 forward = {sinf(yawRad), 0.0f, cosf(yawRad)};

    // Вектор вправо относительно камеры
    Vector3 right = {cosf(yawRad), 0.0f, -sinf(yawRad)};

    if (IsKeyDown(KEY_W)) target = Vector3Add(target, Vector3Scale(forward, -speed));
    if (IsKeyDown(KEY_S)) target = Vector3Subtract(target, Vector3Scale(forward, -speed));
    if (IsKeyDown(KEY_D)) target = Vector3Add(target, Vector3Scale(right, speed));
    if (IsKeyDown(KEY_A)) target = Vector3Subtract(target, Vector3Scale(right, speed));
    if (IsKeyDown(KEY_SPACE)) target.y += speed;
    if (IsKeyDown(KEY_LEFT_SHIFT)) target.y -= speed;
}

Camera OrbitCamera::get_camera() const {
    // Переводим сферические координаты (yaw, pitch, distance) в декартовы (x, y, z)
    float rad_yaw = yaw * DEG2RAD;
    float rad_pitch = pitch * DEG2RAD;

    Vector3 pos;
    pos.x = target.x + distance * cosf(rad_pitch) * sinf(rad_yaw);
    pos.y = target.y + distance * sinf(rad_pitch);
    pos.z = target.z + distance * cosf(rad_pitch) * cosf(rad_yaw);

    Camera cam;
    cam.position = pos;
    cam.target = target;
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fovy = 60.0f;
    cam.projection = CAMERA_PERSPECTIVE;
    return cam;
}

void FreeCamera::update(float dt) {
    // Вращение головы (ПКМ)
    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
        //DisableCursor();
        Vector2 delta = GetMouseDelta();
        yaw += delta.x * mouse_sensitivity;
        pitch -= delta.y * mouse_sensitivity;
        
        if (pitch > 89.0f) pitch = 89.0f;
        if (pitch < -89.0f) pitch = -89.0f;
    } else {
        //EnableCursor();
    }

    // Вычисляем вектор направления (куда смотрит камера)
    Vector3 front = {
        cosf(yaw * DEG2RAD) * cosf(pitch * DEG2RAD),
        sinf(pitch * DEG2RAD),
        sinf(yaw * DEG2RAD) * cosf(pitch * DEG2RAD)
    };
    front = Vector3Normalize(front);
    
    // Вектор "вправо" (перпендикулярен направлению взгляда)
    Vector3 right = Vector3Normalize(Vector3CrossProduct(front, {0.0f, 1.0f, 0.0f}));

    // Движение (WASD + Space/Shift)
    float velocity = speed * dt;
    if (IsKeyDown(KEY_W)) position = Vector3Add(position, Vector3Scale(front, velocity));
    if (IsKeyDown(KEY_S)) position = Vector3Subtract(position, Vector3Scale(front, velocity));
    if (IsKeyDown(KEY_A)) position = Vector3Subtract(position, Vector3Scale(right, velocity));
    if (IsKeyDown(KEY_D)) position = Vector3Add(position, Vector3Scale(right, velocity));
    if (IsKeyDown(KEY_SPACE)) position.y += velocity;
    if (IsKeyDown(KEY_LEFT_SHIFT)) position.y -= velocity;

    // Изменение скорости полета (Колесико)
    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        speed += wheel * 100.0f;
        if (speed < 5.0f) speed = 5.0f;
    }
}

Camera FreeCamera::get_camera() const {
    // Вычисляем точку, куда смотрит камера
    Vector3 front = {
        cosf(yaw * DEG2RAD) * cosf(pitch * DEG2RAD),
        sinf(pitch * DEG2RAD),
        sinf(yaw * DEG2RAD) * cosf(pitch * DEG2RAD)
    };
    front = Vector3Normalize(front);

    Camera cam;
    cam.position = position;
    cam.target = Vector3Add(position, front); // Смотрим на вектор впереди
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fovy = 60.0f;
    cam.projection = CAMERA_PERSPECTIVE;
    return cam;
}