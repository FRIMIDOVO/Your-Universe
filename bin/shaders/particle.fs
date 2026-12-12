#version 330

in float fragType;

// Юниформ-переменная: показ тёмной материи
uniform int showDarkMatter;

out vec4 finalColor;

void main() {
    // Определяем типа материи
    bool is_dark = fragType > 0.5;

    // Если частица - ТМ и выкл показ тм -> скип
    if (is_dark && showDarkMatter == 0) discard;

    // Цвет от типа материи
    finalColor = is_dark
        ? vec4(0.3, 0.4, 1.0, 1.0)
        : vec4(1.0, 0.9, 0.5, 1.0);
}