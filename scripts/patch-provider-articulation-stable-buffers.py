#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"
text = path.read_text(encoding="utf-8")
text.encode("ascii")

marker = "P12_STABLE_ARTICULATION_BUFFERS"
if marker in text:
    print("P12_STABLE_ARTICULATION_BUFFERS_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)
if "P8_ARTICULATION_PROVIDER_ENABLED" not in text:
    raise SystemExit("stable articulation buffers require P8 articulation provider")

# The official JointStateSensor obtains the position pointer first, then calls
# getDofVelocitiesHost() and getDofEffortsHost(), and only afterwards copies all
# three arrays. Therefore a provider must keep previously returned field pointers
# valid across sibling getter calls. std::vector::assign() invalidates those
# pointers; retain fixed storage once the articulation shape is known instead.
old = r'''        const size_t dofCount = static_cast<size_t>(m_count) * m_maxDofs;
        m_dofPositions.assign(dofCount, 0.0f);
        m_dofVelocities.assign(dofCount, 0.0f);
        m_dofEfforts.assign(dofCount, 0.0f);
        m_rootTransforms.assign(static_cast<size_t>(m_count) * 7, 0.0f);
        m_rootVelocities.assign(static_cast<size_t>(m_count) * 6, 0.0f);
'''
new = r'''        // P12_STABLE_ARTICULATION_BUFFERS
        // Keep storage stable across getDof*Host() calls. The official sensor
        // intentionally holds pointers from multiple getters before copying.
        const size_t dofCount = static_cast<size_t>(m_count) * m_maxDofs;
        if (m_dofPositions.size() != dofCount)
            m_dofPositions.resize(dofCount);
        if (m_dofVelocities.size() != dofCount)
            m_dofVelocities.resize(dofCount);
        if (m_dofEfforts.size() != dofCount)
            m_dofEfforts.resize(dofCount);
        const size_t rootTransformCount = static_cast<size_t>(m_count) * 7;
        if (m_rootTransforms.size() != rootTransformCount)
            m_rootTransforms.resize(rootTransformCount);
        const size_t rootVelocityCount = static_cast<size_t>(m_count) * 6;
        if (m_rootVelocities.size() != rootVelocityCount)
            m_rootVelocities.resize(rootVelocityCount);
'''
count = text.count(old)
if count != 1:
    raise SystemExit(f"unexpected articulation state allocation block count: {count}")
text = text.replace(old, new, 1)
text.encode("ascii")
path.write_text(text, encoding="utf-8")
print("P12_STABLE_ARTICULATION_BUFFERS_PATCH=APPLIED")
