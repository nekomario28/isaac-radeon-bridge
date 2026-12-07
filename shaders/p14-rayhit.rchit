#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT uvec2 payload;
hitAttributeEXT vec2 attributes;

void main()
{
    payload = uvec2(1u, floatBitsToUint(gl_HitTEXT));
}
