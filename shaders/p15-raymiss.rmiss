#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT uvec3 payload;
void main()
{
    payload = uvec3(0u);
}
