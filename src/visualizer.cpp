#include "visualizer.h"
#include "Raylib/rlgl.h"
#include "Raylib/raymath.h"

extern "C" {
    void glDrawArrays(unsigned int mode, int first, int count);
    void glEnable(unsigned int cap);
}

// ============================================================================
//  Renderer
// ============================================================================

namespace {
    // Пути к шейдерам
    constexpr const char* PATH_VS = "bin/shaders/particle.vs";
    constexpr const char* PATH_FS = "bin/shaders/particle.fs";

    // Имена юниформ переменных в шейдере
    constexpr const char* NAME_UNIFORM_MVP = "MVP";
    constexpr const char* NAME_UNIFORM_SDM = "showDarkMatter";

    // Константы OpenGL
    constexpr unsigned int GL_POINTS_VALUE = 0x0000;
    constexpr unsigned int GL_PROGRAM_POINT_SIZE_VALUE = 0x8642;
}

void Renderer::init(size_t max_cap)
{
    max_particles_ = max_cap;

    // Загружаем шейдер
    particle_shader_ = LoadShader(PATH_VS, PATH_FS);

    // Резервируем память
    packed_data_.resize(max_particles_ * 4);

    // Находим юниформы (глобальные шейдреные переменные)
    mvp_location_       = GetShaderLocation(particle_shader_, NAME_UNIFORM_MVP);
    show_dark_location_ = GetShaderLocation(particle_shader_, NAME_UNIFORM_SDM);

    // Создаём инструкцию VAO
    vao_ = rlLoadVertexArray();
    rlEnableVertexArray(vao_);

    // Создаём пустой VBO под максимальное кол-во частиц
    vbo_ = rlLoadVertexBuffer(nullptr, max_particles_ * 4 * sizeof(float), true);

    constexpr int stride = static_cast<int>(4 * sizeof(float));
    constexpr int offset_type = static_cast<int>(3 * sizeof(float));

    rlEnableVertexBuffer(vbo_);

    // Атрибут 0: позиция (3 float, offset 0)
    rlSetVertexAttribute(0, 3, RL_FLOAT, false, stride , 0);
    rlEnableVertexAttribute(0);

    // Атрибут 1: тип материи (1 float, offset 3*sizeof(float))
    rlSetVertexAttribute(1, 1, RL_FLOAT, false, stride, offset_type);
    rlEnableVertexAttribute(1);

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

void Renderer::draw(
    const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
    const std::vector<uint8_t>& is_dark,
    const Camera& camera,
    bool show_dark_matter,
    int N
) {
    if (N == 0) return;

    // Заполняем packed_data_
    for (int i = 0; i < N; ++i) {
        float* p = &packed_data_[i * 4];

        p[0] = posX[i];
        p[1] = posY[i];
        p[2] = posZ[i];
        p[3] = static_cast<float>(is_dark[i]);
    }

    // Отправляем данные в VBO
    rlUpdateVertexBuffer(vbo_, packed_data_.data(), N * 4 * sizeof(float), 0);

    BeginMode3D(camera);

    BeginShaderMode(particle_shader_);
    rlEnableVertexArray(vao_);

    // Передаём юниформ-переменные
    int show_dark = show_dark_matter ? 1 : 0;
    SetShaderValue(particle_shader_, show_dark_location_, &show_dark, SHADER_UNIFORM_INT);

    Matrix mvp = MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection());
    SetShaderValueMatrix(particle_shader_, mvp_location_, mvp);

    // Запускаем шейдер
    glEnable(GL_PROGRAM_POINT_SIZE_VALUE);  // режим отрисовки точек
    glDrawArrays(GL_POINTS_VALUE, 0, N);    // разрешаем задавать размер

    rlDisableVertexArray();

    EndShaderMode();
    EndMode3D();
}

// ============================================================================
//  Visualizer
// ============================================================================

Visualizer::Visualizer(VisualizerConfig& viz_config)
    : viz_config_(viz_config)
{
    SetTraceLogLevel(LOG_ERROR);
    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(viz_config_.window_width, viz_config_.window_height, "My Universe");
    SetTargetFPS(viz_config_.target_fps);

    renderer_.init(viz_config_.max_particles);
}

Visualizer::~Visualizer() {
    renderer_.shutdown();
    CloseWindow();
}

void Visualizer::draw(
    const std::vector<float>& posX, const std::vector<float>& posY, const std::vector<float>& posZ,
    const std::vector<uint8_t>& is_dark,
    int N
) {
    // Переключение камеры (TAB) и видимости тёмной материи (T)
    if (IsKeyPressed(KEY_TAB)) use_orbit_ = !use_orbit_;
    if (IsKeyPressed(KEY_T))   show_dark_matter_ = !show_dark_matter_;

    // Обновляем активную камеру
    if (use_orbit_) orbit_camera_.update();
    else            free_camera_.update();

    // Начинаем отрисовку кадра
    BeginDrawing();
    ClearBackground(BLACK);

    // Рисуем от вида активной камеры
    if (use_orbit_) {
        renderer_.draw(posX, posY, posZ, is_dark, orbit_camera_.getCamera(), show_dark_matter_, N);
    } else {
        renderer_.draw(posX, posY, posZ, is_dark, free_camera_.getCamera(), show_dark_matter_, N);
    }

    // UI
    DrawFPS(10, 10);

    // Заканчиваем кадр
    EndDrawing();
}

// ============================================================================
//  Camera
// ============================================================================

// Orbit
void OrbitCamera::update() {
    // Вращение вокруг цели
    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
        Vector2 delta = GetMouseDelta();
        yaw -= delta.x * mouse_sensitivity;
        pitch += delta.y * mouse_sensitivity;
        
        // Ограничиваем наклон, чтобы не переворачивалась
        if (pitch > 89.0f) pitch = 89.0f;
        if (pitch < -89.0f) pitch = -89.0f;
    }

    // Приближение/Отдаление
    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        distance -= wheel * (distance * 0.1f);
        if (distance < 1.0f) distance = 1.0f;
    }

    // Перемещение цели
    float speed = distance * 0.5f * GetFrameTime();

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

Camera OrbitCamera::getCamera() const {
    // Переводим сферические координаты в декартовы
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

// Free
void FreeCamera::update() {
    // Вращение головы
    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
        Vector2 delta = GetMouseDelta();
        yaw += delta.x * mouse_sensitivity;
        pitch -= delta.y * mouse_sensitivity;
        
        if (pitch > 89.0f) pitch = 89.0f;
        if (pitch < -89.0f) pitch = -89.0f;
    }

    // Вычисляем вектор взгляда
    Vector3 front = {
        cosf(yaw * DEG2RAD) * cosf(pitch * DEG2RAD),
        sinf(pitch * DEG2RAD),
        sinf(yaw * DEG2RAD) * cosf(pitch * DEG2RAD)
    };
    front = Vector3Normalize(front);
    
    // Вектор вправо
    Vector3 right = Vector3Normalize(Vector3CrossProduct(front, {0.0f, 1.0f, 0.0f}));

    // Движение (WASD + Space/Shift)
    float velocity = speed * GetFrameTime();
    if (IsKeyDown(KEY_W)) position = Vector3Add(position, Vector3Scale(front, velocity));
    if (IsKeyDown(KEY_S)) position = Vector3Subtract(position, Vector3Scale(front, velocity));
    if (IsKeyDown(KEY_A)) position = Vector3Subtract(position, Vector3Scale(right, velocity));
    if (IsKeyDown(KEY_D)) position = Vector3Add(position, Vector3Scale(right, velocity));
    if (IsKeyDown(KEY_SPACE)) position.y += velocity;
    if (IsKeyDown(KEY_LEFT_SHIFT)) position.y -= velocity;

    // Изменение скорости полета
    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        speed += wheel * 100.0f;
        if (speed < 5.0f) speed = 5.0f;
    }
}

Camera FreeCamera::getCamera() const {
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