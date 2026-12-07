#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT uvec3 payload;
hitAttributeEXT vec2 attribs;
void main()
{
    payload = uvec3(1u, floatBitsToUint(gl_HitTEXT), gl_InstanceCustomIndexEXT);
}
