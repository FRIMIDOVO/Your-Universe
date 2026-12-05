#version 330

in vec4 fragColor;
in float fragType;

out vec4 finalColor;

void main() {
    // У тёмной материи один цвет, а барионной задаём из вне
    if (fragType > 0.5)
        finalColor = vec4(0.35, 0.2, 0.8, 1.0);
    else
        finalColor = fragColor;
}