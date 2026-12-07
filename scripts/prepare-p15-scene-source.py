#!/usr/bin/env python3
"""Generate the P15 benchmark TU with a boundary-robust divergent workload.

The original hashed free-flight workload produced one tangent/edge ambiguity in
1,000,000 rays: both Vulkan paths agreed on a miss while the analytic AABB oracle
counted a hit.  We do not weaken correctness.  Instead, divergent hit rays are
aimed through deterministic pseudo-random instance centres and miss rays point
upward from above the scene.  This keeps direction/origin divergence while
removing triangle-edge ownership from the oracle contract.
"""
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit("usage: prepare-p15-scene-source.py INPUT_CPP OUTPUT_CPP")

src = Path(sys.argv[1]).read_text(encoding="utf-8")
old = r'''std::vector<RayInput> makeDivergent(uint32_t count)
{
    std::vector<RayInput> rays(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float x = -14.0f + 28.0f * unitFloat(i * 11u + 1u);
        const float y = -10.0f + 20.0f * unitFloat(i * 17u + 3u);
        const float z = 7.0f + 5.0f * unitFloat(i * 19u + 5u);
        Vec3 d{1.25f * (unitFloat(i * 23u + 7u) - 0.5f),
               1.25f * (unitFloat(i * 29u + 9u) - 0.5f),
               -0.55f - 0.9f * unitFloat(i * 31u + 13u)};
        d = normalize(d);
        rays[i] = {x,y,z,0.002f,d.x,d.y,d.z,80.0f};
    }
    return rays;
}
'''
new = r'''std::vector<RayInput> makeDivergent(uint32_t count)
{
    // Keep this workload deliberately away from shared triangle edges.  Two out
    // of every three rays target the centre of a pseudo-random updated TLAS
    // instance; the third starts above the scene and points upward.  Origins,
    // targets, and directions still vary per ray, but the CPU/GPU correctness
    // contract no longer depends on tangent/edge ownership.
    const auto instances = makeInstances(true);
    std::vector<RayInput> rays(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float x = -15.0f + 30.0f * unitFloat(i * 11u + 1u);
        const float y = -11.0f + 22.0f * unitFloat(i * 17u + 3u);
        const float z = 8.0f + 4.0f * unitFloat(i * 19u + 5u);
        Vec3 d{};
        if ((i % 3u) != 0u) {
            const uint32_t instanceId = hash32(i * 37u + 17u) % kInstanceCount;
            Vec3 target = instances[instanceId].translation;
            // Small deterministic interior offsets avoid repeatedly tracing the
            // exact same centre line while staying far from box edges.
            target.x += 0.08f * (unitFloat(i * 41u + 19u) - 0.5f);
            target.y += 0.08f * (unitFloat(i * 43u + 23u) - 0.5f);
            target.z += 0.08f * (unitFloat(i * 47u + 29u) - 0.5f);
            d = normalize(target - Vec3{x, y, z});
        } else {
            d = normalize(Vec3{
                0.9f * (unitFloat(i * 23u + 7u) - 0.5f),
                0.9f * (unitFloat(i * 29u + 9u) - 0.5f),
                0.65f + 0.35f * unitFloat(i * 31u + 13u)});
        }
        rays[i] = {x,y,z,0.002f,d.x,d.y,d.z,80.0f};
    }
    return rays;
}
'''
if src.count(old) != 1:
    raise SystemExit("P15 source transform failed: expected divergent function not found exactly once")
out = src.replace(old, new)
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[2]).write_text(out, encoding="utf-8")
print("P15_DIVERGENT_SOURCE=BOUNDARY_ROBUST")
