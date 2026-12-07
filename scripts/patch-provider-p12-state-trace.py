#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"
text = path.read_text(encoding="utf-8")
text.encode("ascii")

marker = "P12_RAW_STATE_TRACE_ENABLED"
if marker in text:
    print("P12_RAW_STATE_TRACE_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)
if "P8_ARTICULATION_PROVIDER_ENABLED" not in text:
    raise SystemExit("P12 state trace requires P8 articulation provider")

old = r'''        auto rootVelocityDesc = _tensor(m_rootVelocities.data(), static_cast<int>(m_rootVelocities.size()),
                                        omni::physics::tensors::TensorDataType::eFloat32);
        if (!m_rawView->getRootVelocities(&rootVelocityDesc))
            m_rootVelocities.clear();

        return true;
    }
'''
new = r'''        auto rootVelocityDesc = _tensor(m_rootVelocities.data(), static_cast<int>(m_rootVelocities.size()),
                                        omni::physics::tensors::TensorDataType::eFloat32);
        if (!m_rawView->getRootVelocities(&rootVelocityDesc))
            m_rootVelocities.clear();

        // P12_RAW_STATE_TRACE_ENABLED
        // Emit a bounded set of snapshots both before and after commanded motion.
        // This distinguishes TensorApi state from any later sensor/binding issue.
        static int p12EarlyTraceEmitted = 0;
        static int p12CommandTraceEmitted = 0;
        float p12MaxAbsPosition = 0.0f;
        for (float value : m_dofPositions)
            p12MaxAbsPosition = std::max(p12MaxAbsPosition, std::abs(value));
        const bool p12CommandPhase = m_dofPositions.size() > 3 && std::abs(m_dofPositions[3]) > 0.20f;
        const bool p12TraceEnabled = std::getenv("ISAAC_RADEON_P12_TRACE") != nullptr;
        const bool p12Emit = p12TraceEnabled &&
                             ((p12CommandPhase && p12CommandTraceEmitted < 8) ||
                              (!p12CommandPhase && p12EarlyTraceEmitted < 4 && p12MaxAbsPosition > 0.05f));
        if (p12Emit)
        {
            std::fprintf(stderr, "P12_RAW_STATE_BEGIN phase=%s count=%u max_dofs=%u\n",
                         p12CommandPhase ? "command" : "early",
                         static_cast<unsigned>(m_count), static_cast<unsigned>(m_maxDofs));
            for (uint32_t i = 0; i < m_maxDofs && i < m_dofPositions.size(); ++i)
            {
                const char* dofPath = m_rawView->getUsdDofPath(0, i);
                const float velocity = i < m_dofVelocities.size() ? m_dofVelocities[i] : 0.0f;
                const float effort = i < m_dofEfforts.size() ? m_dofEfforts[i] : 0.0f;
                std::fprintf(stderr,
                             "P12_RAW_STATE_DOF index=%u path=%s position=%.9g velocity=%.9g effort=%.9g\n",
                             static_cast<unsigned>(i), dofPath ? dofPath : "<null>",
                             m_dofPositions[i], velocity, effort);
            }
            std::fprintf(stderr, "P12_RAW_STATE_END\n");
            if (p12CommandPhase)
                ++p12CommandTraceEmitted;
            else
                ++p12EarlyTraceEmitted;
        }

        return true;
    }
'''
count = text.count(old)
if count != 1:
    raise SystemExit(f"unexpected _refreshState tail count: {count}")
text = text.replace(old, new, 1)

# Trace exactly what the official JointStateSensor receives from each host getter.
# This does not alter storage or values; it only records pointer/count/value evidence
# once joint3 is in the commanded-motion region.
host_old = r'''    const float* getDofPositionsHost(int* c) override { return getDofPositions(c); }
    const float* getDofVelocitiesHost(int* c) override { return getDofVelocities(c); }
    const float* getDofEffortsHost(int* c) override { return getDofEfforts(c); }
'''
host_new = r'''    const float* getDofPositionsHost(int* c) override
    {
        const float* p = getDofPositions(c);
        _traceHostGetter("positions", p, c ? *c : 0);
        return p;
    }
    const float* getDofVelocitiesHost(int* c) override
    {
        const float* p = getDofVelocities(c);
        _traceHostGetter("velocities", p, c ? *c : 0);
        return p;
    }
    const float* getDofEffortsHost(int* c) override
    {
        const float* p = getDofEfforts(c);
        _traceHostGetter("efforts", p, c ? *c : 0);
        return p;
    }
'''
if text.count(host_old) != 1:
    raise SystemExit("unexpected P12 host getter block")
text = text.replace(host_old, host_new, 1)

private_anchor = r'''private:
    template <typename T>
    static const T* _returnVector(const std::vector<T>& values, int* outCount)
'''
private_new = r'''private:
    void _traceHostGetter(const char* kind, const float* values, int count)
    {
        static int emitted = 0;
        if (std::getenv("ISAAC_RADEON_P12_TRACE") == nullptr ||
            !values || count <= 3 || emitted >= 18 || std::abs(values[3]) <= 0.20f)
            return;
        std::fprintf(stderr, "P12_HOST_GETTER kind=%s ptr=%p count=%d values=",
                     kind, static_cast<const void*>(values), count);
        for (int i = 0; i < count && i < 8; ++i)
            std::fprintf(stderr, "%s%.9g", i ? "," : "", values[i]);
        std::fprintf(stderr, "\n");
        ++emitted;
    }

    template <typename T>
    static const T* _returnVector(const std::vector<T>& values, int* outCount)
'''
if text.count(private_anchor) != 1:
    raise SystemExit("unexpected P12 articulation private anchor")
text = text.replace(private_anchor, private_new, 1)

text.encode("ascii")
path.write_text(text, encoding="utf-8")
print("P12_RAW_STATE_TRACE_PATCH=APPLIED")
print("P12_HOST_GETTER_TRACE=OPT_IN_ISAAC_RADEON_P12_TRACE")
