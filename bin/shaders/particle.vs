// particle.vs
#version 330

layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in float vertexType;
layout(location = 2) in vec4 vertexColor;

uniform mat4 mvp;
uniform int showDarkMatter;

out vec4 fragColor;
out float fragType;

void main() {
    if (vertexType > 0.5 && showDarkMatter == 0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        fragColor = vec4(0.0);
        fragType = vertexType;
        return;
    }
    gl_Position  = mvp * vec4(vertexPosition, 1.0);
    gl_PointSize = 2.0;
    fragColor = vertexColor;
    fragType  = vertexType;
}