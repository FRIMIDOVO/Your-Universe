#version 330

// Входные атрибуты
in vec3  vertexPosition;   // атрибут 0: X, Y, Z
in float vertexType;       // атрибут 1: 0.0 — барион, 1.0 — тёмная материя

// Юниформ-переменная: матрица камеры
uniform mat4 MVP;

// Передаём тип во фрагментный шейдер
out float fragType;

void main() {
    gl_Position  = MVP * vec4(vertexPosition, 1.0);
    gl_PointSize = 2.0;          // размер точки в пикселях
    fragType     = vertexType;
}