#include <carb/PluginUtils.h>

#include <isaacsim/core/experimental/prims/IPrimDataReader.h>
#include <isaacsim/core/experimental/prims/IPrimDataReaderManager.h>
#include <isaacsim/core/experimental/prims/SdfPathToken.h>
#include <isaacsim/core/simulation_manager/ISimulationManager.h>

#include <cstdio>
#include <omni/physics/tensors/IArticulationView.h>
#include <omni/physics/tensors/ISimulationView.h>
#include <omni/physics/tensors/TensorApi.h>
#include <omni/physics/tensors/TensorDesc.h>

#include <omni/physx/IPhysxSimulation.h>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/relationship.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/stageCache.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdUtils/stageCache.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace isaacsim::radeon::primdata
{
using namespace isaacsim::core::experimental::prims;

namespace
{

bool P12TraceEnabled()
{
    return std::getenv("ISAAC_RADEON_P12_TRACE") != nullptr;
}

template <typename T>
const T* Empty(int* outCount)
{
    if (outCount)
        *outCount = 0;
    return nullptr;
}

class CpuXformDataView : public IXformDataView
{
public:
    CpuXformDataView(pxr::UsdStageRefPtr stage, std::vector<std::string> paths)
        : m_stage(std::move(stage)), m_paths(std::move(paths))
    {
        update();
    }

    const float* getWorldPositions(int* outCount) override
    {
        update();
        return _returnVector(m_worldPositions, outCount);
    }

    const float* getWorldOrientations(int* outCount) override
    {
        update();
        return _returnVector(m_worldOrientations, outCount);
    }

    const float* getLocalTranslations(int* outCount) override { return Empty<float>(outCount); }
    const float* getLocalOrientations(int* outCount) override { return Empty<float>(outCount); }
    const float* getLocalScales(int* outCount) override { return Empty<float>(outCount); }

    const float* getWorldPositionsHost(int* outCount) override { return getWorldPositions(outCount); }
    const float* getWorldOrientationsHost(int* outCount) override { return getWorldOrientations(outCount); }
    const float* getLocalTranslationsHost(int* outCount) override { return Empty<float>(outCount); }
    const float* getLocalOrientationsHost(int* outCount) override { return Empty<float>(outCount); }
    const float* getLocalScalesHost(int* outCount) override { return Empty<float>(outCount); }

    Poses getWorldPoses() override
    {
        update();
        return {
            m_worldPositions.empty() ? nullptr : m_worldPositions.data(),
            static_cast<int>(m_worldPositions.size()),
            m_worldOrientations.empty() ? nullptr : m_worldOrientations.data(),
            static_cast<int>(m_worldOrientations.size()),
        };
    }

    Poses getWorldPosesHost() override { return getWorldPoses(); }

    bool update() override
    {
        m_worldPositions.assign(m_paths.size() * 3, 0.0f);
        m_worldOrientations.assign(m_paths.size() * 4, 0.0f);

        bool allValid = static_cast<bool>(m_stage);
        for (size_t i = 0; i < m_paths.size(); ++i)
        {
            float pos[3] = {};
            float ori[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
            if (!getPrimWorldTransform(m_paths[i].c_str(), pos, ori))
            {
                allValid = false;
            }

            std::copy(pos, pos + 3, m_worldPositions.begin() + static_cast<std::ptrdiff_t>(i * 3));
            std::copy(ori, ori + 4, m_worldOrientations.begin() + static_cast<std::ptrdiff_t>(i * 4));
        }

        for (auto& [name, callback] : m_callbacks)
        {
            (void)name;
            if (callback)
                callback();
        }
        return allValid;
    }

    bool allocateBufferFloat(const char* fieldName, size_t count) override
    {
        if (!fieldName)
            return false;
        m_floatBuffers[fieldName].assign(count, 0.0f);
        return true;
    }

    bool allocateBufferUint8(const char* fieldName, size_t count) override
    {
        if (!fieldName)
            return false;
        m_u8Buffers[fieldName].assign(count, uint8_t{ 0 });
        return true;
    }

    uintptr_t getBufferPtr(const char* fieldName) override
    {
        if (!fieldName)
            return 0;
        if (auto it = m_floatBuffers.find(fieldName); it != m_floatBuffers.end())
            return reinterpret_cast<uintptr_t>(it->second.data());
        if (auto it = m_u8Buffers.find(fieldName); it != m_u8Buffers.end())
            return reinterpret_cast<uintptr_t>(it->second.data());
        return 0;
    }

    size_t getBufferSize(const char* fieldName) override
    {
        if (!fieldName)
            return 0;
        // Stock primdata returns the allocation element count here (and its
        // Python tests assert that contract), despite the interface comment
        // historically calling this a byte size.
        if (auto it = m_floatBuffers.find(fieldName); it != m_floatBuffers.end())
            return it->second.size();
        if (auto it = m_u8Buffers.find(fieldName); it != m_u8Buffers.end())
            return it->second.size();
        return 0;
    }

    int getBufferDevice() override { return -1; }

    void registerFieldCallback(const char* fieldName, std::function<void()> callback) override
    {
        if (fieldName)
            m_callbacks[fieldName] = std::move(callback);
    }

    bool getPrimFrameName(const char* primPath, char* outName, size_t maxLen) override
    {
        if (!m_stage || !primPath || !outName || maxLen == 0)
            return false;

        const pxr::UsdPrim prim = m_stage->GetPrimAtPath(pxr::SdfPath(primPath));
        if (!prim.IsValid())
            return false;

        std::string name;
        pxr::UsdAttribute overrideAttr = prim.GetAttribute(pxr::TfToken("isaac:nameOverride"));
        if (overrideAttr.IsValid())
            overrideAttr.Get(&name);
        if (name.empty())
            name = prim.GetName().GetString();

        const size_t n = std::min(maxLen - 1, name.size());
        std::memcpy(outName, name.data(), n);
        outName[n] = '\0';
        return true;
    }

    bool getPrimWorldTransform(const char* primPath, float* outPos3, float* outOri4) override
    {
        if (!m_stage || !primPath || !outPos3 || !outOri4)
            return false;

        const pxr::UsdPrim prim = m_stage->GetPrimAtPath(pxr::SdfPath(primPath));
        if (!prim.IsValid())
            return false;

        pxr::UsdGeomXformable xformable(prim);
        if (!xformable)
            return false;

        const pxr::GfMatrix4d world =
            xformable.ComputeLocalToWorldTransform(pxr::UsdTimeCode::Default());
        const pxr::GfVec3d t = world.ExtractTranslation();
        const pxr::GfQuatd q = world.ExtractRotation().GetQuat();

        outPos3[0] = static_cast<float>(t[0]);
        outPos3[1] = static_cast<float>(t[1]);
        outPos3[2] = static_cast<float>(t[2]);

        outOri4[0] = static_cast<float>(q.GetReal());
        const pxr::GfVec3d imag = q.GetImaginary();
        outOri4[1] = static_cast<float>(imag[0]);
        outOri4[2] = static_cast<float>(imag[1]);
        outOri4[3] = static_cast<float>(imag[2]);
        return true;
    }

    const std::vector<float>& cachedWorldPositions() const { return m_worldPositions; }
    const std::vector<float>& cachedWorldOrientations() const { return m_worldOrientations; }

private:
    static const float* _returnVector(const std::vector<float>& v, int* outCount)
    {
        if (outCount)
            *outCount = static_cast<int>(v.size());
        return v.empty() ? nullptr : v.data();
    }

    pxr::UsdStageRefPtr m_stage;
    std::vector<std::string> m_paths;
    std::vector<float> m_worldPositions;
    std::vector<float> m_worldOrientations;
    std::unordered_map<std::string, std::vector<float>> m_floatBuffers;
    std::unordered_map<std::string, std::vector<uint8_t>> m_u8Buffers;
    std::unordered_map<std::string, std::function<void()>> m_callbacks;
};

class CpuRigidBodyDataView : public IRigidBodyDataView
{
public:
    CpuRigidBodyDataView(pxr::UsdStageRefPtr stage, std::vector<std::string> paths)
        : m_xform(std::move(stage), std::move(paths))
    {
        m_simManager =
            carb::getCachedInterface<isaacsim::core::simulation_manager::ISimulationManager>();
        update();
    }

    const float* getWorldPositions(int* c) override { return m_xform.getWorldPositions(c); }
    const float* getWorldOrientations(int* c) override { return m_xform.getWorldOrientations(c); }
    const float* getLocalTranslations(int* c) override { return m_xform.getLocalTranslations(c); }
    const float* getLocalOrientations(int* c) override { return m_xform.getLocalOrientations(c); }
    const float* getLocalScales(int* c) override { return m_xform.getLocalScales(c); }
    const float* getWorldPositionsHost(int* c) override { return m_xform.getWorldPositionsHost(c); }
    const float* getWorldOrientationsHost(int* c) override { return m_xform.getWorldOrientationsHost(c); }
    const float* getLocalTranslationsHost(int* c) override { return m_xform.getLocalTranslationsHost(c); }
    const float* getLocalOrientationsHost(int* c) override { return m_xform.getLocalOrientationsHost(c); }
    const float* getLocalScalesHost(int* c) override { return m_xform.getLocalScalesHost(c); }
    Poses getWorldPoses() override { return m_xform.getWorldPoses(); }
    Poses getWorldPosesHost() override { return m_xform.getWorldPosesHost(); }

    bool update() override
    {
        const bool ok = m_xform.update();
        const auto& pos = m_xform.cachedWorldPositions();
        const auto& ori = m_xform.cachedWorldOrientations();

        m_linearVelocities.assign(pos.size(), 0.0f);
        m_angularVelocities.assign(pos.size(), 0.0f);

        if (!m_simManager || pos.empty() || ori.empty())
            return ok;

        const double now = m_simManager->getSimulationTimeMonotonic();
        const size_t step = m_simManager->getNumPhysicsSteps();
        const double dt = now - m_prevTime;

        if (m_havePrevious && step != m_prevStep && dt > 1e-9 &&
            m_prevPositions.size() == pos.size() && m_prevOrientations.size() == ori.size())
        {
            for (size_t i = 0; i < pos.size() / 3; ++i)
            {
                const size_t p = i * 3;
                const size_t q = i * 4;
                m_linearVelocities[p + 0] = static_cast<float>((pos[p + 0] - m_prevPositions[p + 0]) / dt);
                m_linearVelocities[p + 1] = static_cast<float>((pos[p + 1] - m_prevPositions[p + 1]) / dt);
                m_linearVelocities[p + 2] = static_cast<float>((pos[p + 2] - m_prevPositions[p + 2]) / dt);

                double pw[4] = { m_prevOrientations[q + 0], m_prevOrientations[q + 1],
                                 m_prevOrientations[q + 2], m_prevOrientations[q + 3] };
                double cv[4] = { ori[q + 0], ori[q + 1], ori[q + 2], ori[q + 3] };

                // Align quaternion hemispheres so the shortest rotation is used.
                const double dot = pw[0] * cv[0] + pw[1] * cv[1] + pw[2] * cv[2] + pw[3] * cv[3];
                if (dot < 0.0)
                {
                    for (double& v : cv)
                        v = -v;
                }

                // dq = q_current * inverse(q_previous), all quaternions wxyz.
                double dw = cv[0] * pw[0] + cv[1] * pw[1] + cv[2] * pw[2] + cv[3] * pw[3];
                double dx = -cv[0] * pw[1] + cv[1] * pw[0] - cv[2] * pw[3] + cv[3] * pw[2];
                double dy = -cv[0] * pw[2] + cv[1] * pw[3] + cv[2] * pw[0] - cv[3] * pw[1];
                double dz = -cv[0] * pw[3] - cv[1] * pw[2] + cv[2] * pw[1] + cv[3] * pw[0];

                const double qn = std::sqrt(dw * dw + dx * dx + dy * dy + dz * dz);
                if (qn > 1e-16)
                {
                    dw /= qn;
                    dx /= qn;
                    dy /= qn;
                    dz /= qn;
                }

                const double vn = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (vn > 1e-12)
                {
                    constexpr double kPi = 3.1415926535897932384626433832795;
                    double angle = 2.0 * std::atan2(vn, std::clamp(dw, -1.0, 1.0));
                    if (angle > kPi)
                        angle -= 2.0 * kPi;
                    const double scale = angle / (vn * dt);
                    m_angularVelocities[p + 0] = static_cast<float>(dx * scale);
                    m_angularVelocities[p + 1] = static_cast<float>(dy * scale);
                    m_angularVelocities[p + 2] = static_cast<float>(dz * scale);
                }
            }
        }

        m_prevPositions = pos;
        m_prevOrientations = ori;
        m_prevTime = now;
        m_prevStep = step;
        m_havePrevious = true;
        return ok;
    }

    bool allocateBufferFloat(const char* n, size_t c) override { return m_xform.allocateBufferFloat(n, c); }
    bool allocateBufferUint8(const char* n, size_t c) override { return m_xform.allocateBufferUint8(n, c); }
    uintptr_t getBufferPtr(const char* n) override { return m_xform.getBufferPtr(n); }
    size_t getBufferSize(const char* n) override { return m_xform.getBufferSize(n); }
    int getBufferDevice() override { return -1; }
    void registerFieldCallback(const char* n, std::function<void()> cb) override
    {
        m_xform.registerFieldCallback(n, std::move(cb));
    }
    bool getPrimFrameName(const char* p, char* n, size_t l) override { return m_xform.getPrimFrameName(p, n, l); }
    bool getPrimWorldTransform(const char* p, float* x, float* q) override
    {
        return m_xform.getPrimWorldTransform(p, x, q);
    }

    const float* getLinearVelocities(int* c) override { return _returnVelocity(m_linearVelocities, c); }
    const float* getAngularVelocities(int* c) override { return _returnVelocity(m_angularVelocities, c); }
    const float* getLinearVelocitiesHost(int* c) override { return _returnVelocity(m_linearVelocities, c); }
    const float* getAngularVelocitiesHost(int* c) override { return _returnVelocity(m_angularVelocities, c); }

private:
    static const float* _returnVelocity(const std::vector<float>& values, int* outCount)
    {
        if (outCount)
            *outCount = static_cast<int>(values.size());
        return values.empty() ? nullptr : values.data();
    }

    CpuXformDataView m_xform;
    isaacsim::core::simulation_manager::ISimulationManager* m_simManager = nullptr;
    std::vector<float> m_linearVelocities;
    std::vector<float> m_angularVelocities;
    std::vector<float> m_prevPositions;
    std::vector<float> m_prevOrientations;
    double m_prevTime = 0.0;
    size_t m_prevStep = 0;
    bool m_havePrevious = false;
};


// P8_ARTICULATION_PROVIDER_ENABLED
class CpuArticulationDataView : public IArticulationDataView
{
public:
    CpuArticulationDataView(pxr::UsdStageRefPtr stage,
                            std::vector<std::string> paths,
                            omni::physics::tensors::IArticulationView* rawView)
        : m_xform(stage, paths), m_stage(std::move(stage)), m_paths(std::move(paths)), m_rawView(rawView)
    {
        if (m_rawView)
        {
            m_count = m_rawView->getCount();
            m_maxDofs = m_rawView->getMaxDofs();
            _refreshMetadata();
            _refreshState();
        }
    }

    ~CpuArticulationDataView() override
    {
        if (m_rawView)
        {
            m_rawView->release();
            m_rawView = nullptr;
        }
    }

    const float* getWorldPositions(int* c) override { return m_xform.getWorldPositions(c); }
    const float* getWorldOrientations(int* c) override { return m_xform.getWorldOrientations(c); }
    const float* getLocalTranslations(int* c) override { return m_xform.getLocalTranslations(c); }
    const float* getLocalOrientations(int* c) override { return m_xform.getLocalOrientations(c); }
    const float* getLocalScales(int* c) override { return m_xform.getLocalScales(c); }
    const float* getWorldPositionsHost(int* c) override { return m_xform.getWorldPositionsHost(c); }
    const float* getWorldOrientationsHost(int* c) override { return m_xform.getWorldOrientationsHost(c); }
    const float* getLocalTranslationsHost(int* c) override { return m_xform.getLocalTranslationsHost(c); }
    const float* getLocalOrientationsHost(int* c) override { return m_xform.getLocalOrientationsHost(c); }
    const float* getLocalScalesHost(int* c) override { return m_xform.getLocalScalesHost(c); }
    Poses getWorldPoses() override { return m_xform.getWorldPoses(); }
    Poses getWorldPosesHost() override { return m_xform.getWorldPosesHost(); }

    bool update() override
    {
        const bool xformOk = m_xform.update();
        return _refreshState() && xformOk;
    }

    bool allocateBufferFloat(const char* n, size_t c) override { return m_xform.allocateBufferFloat(n, c); }
    bool allocateBufferUint8(const char* n, size_t c) override { return m_xform.allocateBufferUint8(n, c); }
    uintptr_t getBufferPtr(const char* n) override { return m_xform.getBufferPtr(n); }
    size_t getBufferSize(const char* n) override { return m_xform.getBufferSize(n); }
    int getBufferDevice() override { return -1; }
    void registerFieldCallback(const char* n, std::function<void()> cb) override
    {
        m_xform.registerFieldCallback(n, std::move(cb));
    }
    bool getPrimFrameName(const char* p, char* n, size_t l) override { return m_xform.getPrimFrameName(p, n, l); }
    bool getPrimWorldTransform(const char* p, float* x, float* q) override
    {
        return m_xform.getPrimWorldTransform(p, x, q);
    }

    const float* getDofPositions(int* c) override
    {
        if (!_refreshState())
            return Empty<float>(c);
        return _returnVector(m_dofPositions, c);
    }
    const float* getDofVelocities(int* c) override
    {
        if (!_refreshState())
            return Empty<float>(c);
        return _returnVector(m_dofVelocities, c);
    }
    const float* getDofEfforts(int* c) override
    {
        if (!_refreshState())
            return Empty<float>(c);
        return _returnVector(m_dofEfforts, c);
    }
    const float* getRootTransforms(int* c) override
    {
        if (!_refreshState())
            return Empty<float>(c);
        return _returnVector(m_rootTransforms, c);
    }
    const float* getRootVelocities(int* c) override
    {
        if (!_refreshState())
            return Empty<float>(c);
        return _returnVector(m_rootVelocities, c);
    }
    const uint8_t* getDofTypes(int* c) override { return _returnVector(m_dofTypes, c); }

    const float* getDofPositionsHost(int* c) override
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
    const float* getRootTransformsHost(int* c) override { return getRootTransforms(c); }
    const float* getRootVelocitiesHost(int* c) override { return getRootVelocities(c); }
    const uint8_t* getDofTypesHost(int* c) override { return getDofTypes(c); }

    int getDofIndex(const char* dofPrimPath) override
    {
        if (!m_rawView || !dofPrimPath)
        {
            if (P12TraceEnabled())
                std::fprintf(stderr, "P12_DOF_LOOKUP_INVALID raw_view=%d path=%s\n",
                             m_rawView ? 1 : 0, dofPrimPath ? dofPrimPath : "<null>");
            return -1;
        }

        // P12_DOF_PATH_FALLBACK_ENABLED
        const pxr::SdfPath targetPath(dofPrimPath);
        const std::string target = targetPath.GetString();
        const std::string targetName = targetPath.GetName();
        int uniqueNameMatch = -1;

        if (P12TraceEnabled())
            std::fprintf(stderr, "P12_DOF_LOOKUP_REQUEST target=%s leaf=%s max_dofs=%u\n",
                         target.c_str(), targetName.c_str(), static_cast<unsigned>(m_maxDofs));
        for (uint32_t i = 0; i < m_maxDofs; ++i)
        {
            const char* path = m_rawView->getUsdDofPath(0, i);
            if (P12TraceEnabled())
                std::fprintf(stderr, "P12_DOF_LOOKUP_CANDIDATE index=%u path=%s\n",
                             static_cast<unsigned>(i), path ? path : "<null>");
            if (!path)
                continue;
            if (target == path)
            {
                if (P12TraceEnabled())
                    std::fprintf(stderr, "P12_DOF_LOOKUP_RESULT kind=exact index=%u\n",
                                 static_cast<unsigned>(i));
                return static_cast<int>(i);
            }

            const pxr::SdfPath rawPath(path);
            if (rawPath.GetName() == targetName)
            {
                if (uniqueNameMatch >= 0)
                {
                    if (P12TraceEnabled())
                        std::fprintf(stderr, "P12_DOF_LOOKUP_RESULT kind=ambiguous index=-1\n");
                    return -1;
                }
                uniqueNameMatch = static_cast<int>(i);
            }
        }
        if (P12TraceEnabled())
            std::fprintf(stderr, "P12_DOF_LOOKUP_RESULT kind=%s index=%d\n",
                         uniqueNameMatch >= 0 ? "unique_leaf" : "none", uniqueNameMatch);
        return uniqueNameMatch;
    }

    const char* const* getDofNames(int* outCount) override
    {
        if (outCount)
            *outCount = static_cast<int>(m_dofNamePtrs.size());
        return m_dofNamePtrs.empty() ? nullptr : m_dofNamePtrs.data();
    }

    bool getArticulationLinks(const char*, const LinkInfo** outLinks, size_t* outCount) override
    {
        if (outLinks)
            *outLinks = nullptr;
        if (outCount)
            *outCount = 0;
        return false;
    }

private:
    void _traceHostGetter(const char* kind, const float* values, int count)
    {
        static int emitted = 0;
        if (!P12TraceEnabled() || !values || count <= 3 || emitted >= 18 || std::abs(values[3]) <= 0.20f)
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
    {
        if (outCount)
            *outCount = static_cast<int>(values.size());
        return values.empty() ? nullptr : values.data();
    }

    static omni::physics::tensors::TensorDesc _tensor(void* data,
                                                       int elements,
                                                       omni::physics::tensors::TensorDataType type)
    {
        omni::physics::tensors::TensorDesc desc;
        desc.device = -1;
        desc.dtype = type;
        desc.numDims = 1;
        desc.dims[0] = elements;
        desc.data = data;
        desc.ownData = true;
        return desc;
    }

    void _refreshMetadata()
    {
        m_dofNames.clear();
        m_dofNamePtrs.clear();
        m_dofTypes.assign(m_maxDofs, uint8_t{ 0 });

        if (!m_rawView || !m_stage || m_count == 0 || m_maxDofs == 0)
            return;

        for (uint32_t i = 0; i < m_maxDofs; ++i)
        {
            const char* dofPath = m_rawView->getUsdDofPath(0, i);
            if (!dofPath)
            {
                m_dofNames.emplace_back();
                continue;
            }
            const pxr::UsdPrim prim = m_stage->GetPrimAtPath(pxr::SdfPath(dofPath));
            m_dofNames.push_back(prim.IsValid() ? prim.GetName().GetString() : std::string());
        }
        m_dofNamePtrs.resize(m_dofNames.size());
        for (size_t i = 0; i < m_dofNames.size(); ++i)
            m_dofNamePtrs[i] = m_dofNames[i].c_str();

        auto typeDesc = _tensor(m_dofTypes.data(), static_cast<int>(m_dofTypes.size()),
                                omni::physics::tensors::TensorDataType::eUint8);
        if (!m_rawView->getDofTypes(&typeDesc))
            m_dofTypes.assign(m_maxDofs, uint8_t{ 0 });
    }

    bool _refreshState()
    {
        if (!m_rawView || m_count == 0 || m_maxDofs == 0 || !m_rawView->check())
            return false;

        // P12_STABLE_ARTICULATION_BUFFERS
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

        auto posDesc = _tensor(m_dofPositions.data(), static_cast<int>(m_dofPositions.size()),
                               omni::physics::tensors::TensorDataType::eFloat32);
        if (!m_rawView->getDofPositions(&posDesc))
        {
            m_dofPositions.clear();
            return false;
        }

        auto velDesc = _tensor(m_dofVelocities.data(), static_cast<int>(m_dofVelocities.size()),
                               omni::physics::tensors::TensorDataType::eFloat32);
        if (!m_rawView->getDofVelocities(&velDesc))
            std::fill(m_dofVelocities.begin(), m_dofVelocities.end(), 0.0f);

        auto effortDesc = _tensor(m_dofEfforts.data(), static_cast<int>(m_dofEfforts.size()),
                                  omni::physics::tensors::TensorDataType::eFloat32);
        if (!m_rawView->getDofProjectedJointForces(&effortDesc))
            std::fill(m_dofEfforts.begin(), m_dofEfforts.end(), 0.0f);

        auto rootTransformDesc = _tensor(m_rootTransforms.data(), static_cast<int>(m_rootTransforms.size()),
                                         omni::physics::tensors::TensorDataType::eFloat32);
        if (!m_rawView->getRootTransforms(&rootTransformDesc))
            m_rootTransforms.clear();

        auto rootVelocityDesc = _tensor(m_rootVelocities.data(), static_cast<int>(m_rootVelocities.size()),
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
        const bool p12Emit = P12TraceEnabled() &&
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

    CpuXformDataView m_xform;
    pxr::UsdStageRefPtr m_stage;
    std::vector<std::string> m_paths;
    omni::physics::tensors::IArticulationView* m_rawView = nullptr;
    uint32_t m_count = 0;
    uint32_t m_maxDofs = 0;
    std::vector<std::string> m_dofNames;
    std::vector<const char*> m_dofNamePtrs;
    std::vector<uint8_t> m_dofTypes;
    std::vector<float> m_dofPositions;
    std::vector<float> m_dofVelocities;
    std::vector<float> m_dofEfforts;
    std::vector<float> m_rootTransforms;
    std::vector<float> m_rootVelocities;
};

std::vector<std::string> CopyPaths(const char** paths, size_t count)
{
    std::vector<std::string> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        if (paths && paths[i] && paths[i][0] != '\0')
            out.emplace_back(paths[i]);
    }
    return out;
}

} // namespace

class CpuPrimDataReader : public IPrimDataReader
{
public:
    void initialize(long stageId, int deviceOrdinal) override
    {
        (void)deviceOrdinal; // CPU provider always reports -1.
        // Destroy articulation children before their parent simulation view.
        m_views.clear();
        if (m_simulationView)
        {
            m_simulationView->release(true);
            m_simulationView = nullptr;
        }
        m_contactEvents.clear();
        m_contactPoints.clear();
        m_simManager =
            carb::getCachedInterface<isaacsim::core::simulation_manager::ISimulationManager>();
        ++m_generation;

        pxr::UsdStageCache& cache = pxr::UsdUtilsStageCache::Get();
        m_stage = cache.Find(pxr::UsdStageCache::Id::FromLongInt(stageId));
        m_stageId = m_stage ? stageId : 0;

        m_tensorApi = carb::getCachedInterface<omni::physics::tensors::TensorApi>();
        if (m_tensorApi && m_stageId != 0)
        {
            m_simulationView = m_tensorApi->createSimulationView(m_stageId, "physx");
            if (m_simulationView && m_simulationView->getDeviceOrdinal() != -1)
            {
                // CPU provider must never expose a GPU tensor view.
                m_simulationView->release(true);
                m_simulationView = nullptr;
            }
        }
    }

    void shutdown() override
    {
        m_views.clear();
        if (m_simulationView)
        {
            m_simulationView->release(true);
            m_simulationView = nullptr;
        }
        m_tensorApi = nullptr;
        m_contactEvents.clear();
        m_contactPoints.clear();
        m_simManager = nullptr;
        m_stage = nullptr;
        m_stageId = 0;
        ++m_generation;
    }

    IXformDataView* createXformView(
        const char* viewId, const char** paths, size_t numPaths, const char* engineType) override
    {
        (void)engineType;
        if (!m_stage || !viewId || numPaths == 0)
            return nullptr;
        auto copiedPaths = CopyPaths(paths, numPaths);
        if (copiedPaths.empty())
            return nullptr;
        auto view = std::make_unique<CpuXformDataView>(m_stage, std::move(copiedPaths));
        auto* raw = view.get();
        m_views[viewId] = std::move(view);
        return raw;
    }

    IRigidBodyDataView* createRigidBodyView(
        const char* viewId, const char** paths, size_t numPaths, const char* engineType) override
    {
        (void)engineType;
        if (!m_stage || !viewId || numPaths == 0)
            return nullptr;
        auto copiedPaths = CopyPaths(paths, numPaths);
        if (copiedPaths.empty())
            return nullptr;
        auto view = std::make_unique<CpuRigidBodyDataView>(m_stage, std::move(copiedPaths));
        auto* raw = view.get();
        m_views[viewId] = std::move(view);
        return raw;
    }

    IArticulationDataView* createArticulationView(
        const char* viewId, const char** paths, size_t numPaths, const char* engineType) override
    {
        const bool p12Trace = P12TraceEnabled();
        if (p12Trace)
        {
            std::fprintf(stderr, "P12_ARTICULATION_VIEW_CREATE view_id=%s num_paths=%zu engine=%s\n",
                         viewId ? viewId : "<null>", numPaths, engineType ? engineType : "<null>");
            for (size_t i = 0; paths && i < numPaths; ++i)
            {
                std::fprintf(stderr, "P12_ARTICULATION_VIEW_PATH index=%zu path=%s\n",
                             i, paths[i] ? paths[i] : "<null>");
            }
        }
        if (!m_stage || !m_simulationView || !viewId || numPaths == 0)
        {
            if (p12Trace)
                std::fprintf(stderr, "P12_ARTICULATION_VIEW_RESULT kind=precondition_fail stage=%d simulation_view=%d\n",
                             m_stage ? 1 : 0, m_simulationView ? 1 : 0);
            return nullptr;
        }
        if (engineType && std::string(engineType) != "physx")
        {
            if (p12Trace)
                std::fprintf(stderr, "P12_ARTICULATION_VIEW_RESULT kind=engine_reject\n");
            return nullptr;
        }
        auto copiedPaths = CopyPaths(paths, numPaths);
        if (copiedPaths.empty())
        {
            if (p12Trace)
                std::fprintf(stderr, "P12_ARTICULATION_VIEW_RESULT kind=no_paths\n");
            return nullptr;
        }

        omni::physics::tensors::IArticulationView* rawView =
            m_simulationView->createArticulationView(copiedPaths);
        if (!rawView)
        {
            if (p12Trace)
                std::fprintf(stderr, "P12_ARTICULATION_VIEW_RESULT kind=raw_null\n");
            return nullptr;
        }
        if (p12Trace)
            std::fprintf(stderr, "P12_ARTICULATION_VIEW_RAW count=%u max_dofs=%u\n",
                         static_cast<unsigned>(rawView->getCount()),
                         static_cast<unsigned>(rawView->getMaxDofs()));
        if (rawView->getCount() == 0 || rawView->getMaxDofs() == 0)
        {
            rawView->release();
            if (p12Trace)
                std::fprintf(stderr, "P12_ARTICULATION_VIEW_RESULT kind=raw_empty\n");
            return nullptr;
        }

        auto view = std::make_unique<CpuArticulationDataView>(m_stage, std::move(copiedPaths), rawView);
        auto* raw = view.get();
        m_views[viewId] = std::move(view);
        if (p12Trace)
            std::fprintf(stderr, "P12_ARTICULATION_VIEW_RESULT kind=success\n");
        return raw;
    }

    void removeView(const char* viewId) override
    {
        if (viewId)
            m_views.erase(viewId);
    }

    void setArticulationDofMetadata(
        const char*, const char**, size_t, const uint8_t*, size_t) override
    {
    }

    uint64_t getGeneration() const override { return m_generation; }
    long getStageId() const override { return m_stageId; }
    int getDeviceOrdinal() const override { return -1; }

    // P7_CONTACT_PROVIDER_ENABLED
    // Mirrors the local-PhysX contact path in Isaac Sim 6.0.1 stock primdata,
    // but uses raw USD API-schema authoring so the generated physxSchema C++
    // headers/library are not a build dependency of this CPU provider.
    bool enableContactReporting(const char* bodyPath) override
    {
        if (!bodyPath || !m_stage)
            return false;

        const pxr::SdfPath sdfPath(bodyPath);
        pxr::UsdPrim prim = m_stage->GetPrimAtPath(sdfPath);
        if (!prim.IsValid())
            return false;

        const pxr::TfToken contactApiToken("PhysxContactReportAPI");
        const auto appliedSchemas = prim.GetAppliedSchemas();
        if (std::find(appliedSchemas.begin(), appliedSchemas.end(), contactApiToken) == appliedSchemas.end())
        {
            if (!prim.ApplyAPI(contactApiToken))
                return false;
        }

        const pxr::TfToken reportPairsToken("physxContactReport:reportPairs");
        pxr::UsdRelationship reportPairs = prim.GetRelationship(reportPairsToken);
        if (!reportPairs)
            reportPairs = prim.CreateRelationship(reportPairsToken, false);
        if (!reportPairs)
            return false;

        const pxr::TfToken thresholdToken("physxContactReport:threshold");
        pxr::UsdAttribute threshold = prim.GetAttribute(thresholdToken);
        if (!threshold)
        {
            threshold = prim.CreateAttribute(
                thresholdToken, pxr::SdfValueTypeNames->Float, false, pxr::SdfVariabilityVarying);
        }
        if (!threshold || !threshold.Set(0.0f))
            return false;

        // Stock primdata lowers the PhysxRigidBodyAPI sleep threshold when that
        // API is present. Do the same without forcing the API onto a body that
        // did not already have it.
        const pxr::TfToken rigidApiToken("PhysxRigidBodyAPI");
        if (std::find(appliedSchemas.begin(), appliedSchemas.end(), rigidApiToken) != appliedSchemas.end())
        {
            const pxr::TfToken sleepToken("physxRigidBody:sleepThreshold");
            pxr::UsdAttribute sleep = prim.GetAttribute(sleepToken);
            if (!sleep)
            {
                sleep = prim.CreateAttribute(
                    sleepToken, pxr::SdfValueTypeNames->Float, false, pxr::SdfVariabilityVarying);
            }
            if (sleep)
                sleep.Set(0.0f);
        }

        return true;
    }

    bool getContactReport(const char** bodyPaths, size_t numPaths, ContactReportData* outReport) override
    {
        m_contactEvents.clear();
        m_contactPoints.clear();

        if (outReport)
            *outReport = ContactReportData{};

        if (!bodyPaths && numPaths > 0)
            return false;

        auto* physxSim = carb::getCachedInterface<omni::physx::IPhysxSimulation>();
        if (!physxSim)
            return true;

        const omni::physx::ContactEventHeader* headers = nullptr;
        const omni::physx::ContactData* data = nullptr;
        const omni::physx::FrictionAnchor* frictionData = nullptr;
        uint32_t numContactData = 0;
        uint32_t numFrictionData = 0;
        const uint32_t numHeaders =
            physxSim->getFullContactReport(&headers, &data, numContactData, &frictionData, numFrictionData);
        (void)frictionData;
        (void)numFrictionData;

        std::unordered_set<uint64_t> requestedTokens;
        requestedTokens.reserve(numPaths);
        for (size_t i = 0; i < numPaths; ++i)
        {
            if (bodyPaths[i])
                requestedTokens.insert(sdfPathToToken(pxr::SdfPath(bodyPaths[i])));
        }

        m_contactEvents.reserve(numHeaders);
        m_contactPoints.reserve(numContactData);

        uint32_t dataIndex = 0;
        for (uint32_t h = 0; h < numHeaders; ++h)
        {
            const auto& header = headers[h];

            if (requestedTokens.count(header.actor0) == 0 && requestedTokens.count(header.actor1) == 0)
            {
                dataIndex += header.numContactData;
                continue;
            }

            for (uint32_t i = 0; i < header.numContactData; ++i)
            {
                const auto& cd = data[dataIndex + i];
                ContactPointData cp;
                cp.positionX = cd.position.x;
                cp.positionY = cd.position.y;
                cp.positionZ = cd.position.z;
                cp.normalX = cd.normal.x;
                cp.normalY = cd.normal.y;
                cp.normalZ = cd.normal.z;
                cp.impulseX = cd.impulse.x;
                cp.impulseY = cd.impulse.y;
                cp.impulseZ = cd.impulse.z;
                m_contactPoints.push_back(cp);
            }
            dataIndex += header.numContactData;

            ContactEventData event;
            event.body0 = header.actor0;
            event.body1 = header.actor1;
            event.eventType = static_cast<uint32_t>(header.type);
            event.numContacts = header.numContactData;
            event.contacts = nullptr;
            m_contactEvents.push_back(event);
        }

        size_t pointOffset = 0;
        for (auto& event : m_contactEvents)
        {
            event.contacts = event.numContacts > 0 ? m_contactPoints.data() + pointOffset : nullptr;
            pointOffset += event.numContacts;
        }

        if (outReport)
        {
            outReport->events = m_contactEvents.empty() ? nullptr : m_contactEvents.data();
            outReport->numEvents = static_cast<uint32_t>(m_contactEvents.size());
            outReport->simTime =
                m_simManager ? static_cast<float>(m_simManager->getSimulationTime()) : 0.0f;
            // Keep dt=0, matching stock local PhysX primdata. ContactSensorImpl
            // then uses its physics-step dt for force = impulse / dt.
        }
        return true;
    }

private:
    pxr::UsdStageRefPtr m_stage;
    long m_stageId = 0;
    uint64_t m_generation = 0;
    isaacsim::core::simulation_manager::ISimulationManager* m_simManager = nullptr;
    omni::physics::tensors::TensorApi* m_tensorApi = nullptr;
    omni::physics::tensors::ISimulationView* m_simulationView = nullptr;
    std::unordered_map<std::string, std::unique_ptr<IXformDataView>> m_views;
    std::vector<ContactEventData> m_contactEvents;
    std::vector<ContactPointData> m_contactPoints;
};

class CpuPrimDataReaderManager : public IPrimDataReaderManager
{
public:
    bool ensureInitialized(long stageId, int deviceOrdinal) override
    {
        (void)deviceOrdinal;
        if (stageId == 0)
            return false;

        if (!m_reader)
            m_reader = carb::getCachedInterface<IPrimDataReader>();
        if (!m_reader)
            return false;

        if (m_reader->getStageId() != stageId || m_reader->getDeviceOrdinal() != -1)
            m_reader->initialize(stageId, -1);

        m_generation = m_reader->getGeneration();
        return m_reader->getStageId() == stageId && m_reader->getDeviceOrdinal() == -1;
    }

    IPrimDataReader* getReader() override
    {
        if (!m_reader)
            m_reader = carb::getCachedInterface<IPrimDataReader>();
        return m_reader;
    }

    uint64_t getGeneration() const override
    {
        return m_reader ? m_reader->getGeneration() : m_generation;
    }

private:
    IPrimDataReader* m_reader = nullptr;
    uint64_t m_generation = 0;
};

} // namespace isaacsim::radeon::primdata

const struct carb::PluginImplDesc g_kPluginDesc = {
    "isaac.radeon.primdata.cpu.plugin",
    "CPU-only experimental IPrimDataReader provider",
    "Isaac Radeon project",
    carb::PluginHotReload::eDisabled,
    "dev",
};

CARB_PLUGIN_IMPL(
    g_kPluginDesc,
    isaacsim::radeon::primdata::CpuPrimDataReader,
    isaacsim::radeon::primdata::CpuPrimDataReaderManager)

void fillInterface(isaacsim::radeon::primdata::CpuPrimDataReader&)
{}

void fillInterface(isaacsim::radeon::primdata::CpuPrimDataReaderManager&)
{}
