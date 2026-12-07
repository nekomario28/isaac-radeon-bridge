#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"
text = path.read_text(encoding="utf-8")
text.encode("ascii")

marker = "P8_ARTICULATION_PROVIDER_ENABLED"
if marker in text:
    required = (
        "omni/physics/tensors/TensorApi.h",
        "class CpuArticulationDataView",
        "createSimulationView",
        "createArticulationView",
        "getDofPositionsHost",
        "getDofProjectedJointForces",
    )
    missing = [token for token in required if token not in text]
    if missing:
        raise SystemExit(f"P8 articulation patch partially present; missing: {missing}")
    print("P8_ARTICULATION_PROVIDER_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)

include_anchor = "#include <isaacsim/core/simulation_manager/ISimulationManager.h>\n"
include_block = include_anchor + r'''
#include <omni/physics/tensors/IArticulationView.h>
#include <omni/physics/tensors/ISimulationView.h>
#include <omni/physics/tensors/TensorApi.h>
#include <omni/physics/tensors/TensorDesc.h>
'''
if text.count(include_anchor) != 1:
    raise SystemExit("unexpected simulation-manager include anchor count")
text = text.replace(include_anchor, include_block, 1)

class_anchor = "\nstd::vector<std::string> CopyPaths(const char** paths, size_t count)\n"
class_block = r'''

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

    const float* getDofPositionsHost(int* c) override { return getDofPositions(c); }
    const float* getDofVelocitiesHost(int* c) override { return getDofVelocities(c); }
    const float* getDofEffortsHost(int* c) override { return getDofEfforts(c); }
    const float* getRootTransformsHost(int* c) override { return getRootTransforms(c); }
    const float* getRootVelocitiesHost(int* c) override { return getRootVelocities(c); }
    const uint8_t* getDofTypesHost(int* c) override { return getDofTypes(c); }

    int getDofIndex(const char* dofPrimPath) override
    {
        if (!m_rawView || !dofPrimPath)
            return -1;
        const std::string target(dofPrimPath);
        for (uint32_t i = 0; i < m_maxDofs; ++i)
        {
            const char* path = m_rawView->getUsdDofPath(0, i);
            if (path && target == path)
                return static_cast<int>(i);
        }
        return -1;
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

        const size_t dofCount = static_cast<size_t>(m_count) * m_maxDofs;
        m_dofPositions.assign(dofCount, 0.0f);
        m_dofVelocities.assign(dofCount, 0.0f);
        m_dofEfforts.assign(dofCount, 0.0f);
        m_rootTransforms.assign(static_cast<size_t>(m_count) * 7, 0.0f);
        m_rootVelocities.assign(static_cast<size_t>(m_count) * 6, 0.0f);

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
'''
if text.count(class_anchor) != 1:
    raise SystemExit("unexpected CopyPaths anchor count")
text = text.replace(class_anchor, class_block + class_anchor, 1)

init_old = r'''        (void)deviceOrdinal; // CPU provider always reports -1.
        m_views.clear();
        ++m_generation;

        pxr::UsdStageCache& cache = pxr::UsdUtilsStageCache::Get();
        m_stage = cache.Find(pxr::UsdStageCache::Id::FromLongInt(stageId));
        m_stageId = m_stage ? stageId : 0;
'''
init_new = r'''        (void)deviceOrdinal; // CPU provider always reports -1.
        // Destroy articulation children before their parent simulation view.
        m_views.clear();
        if (m_simulationView)
        {
            m_simulationView->release(true);
            m_simulationView = nullptr;
        }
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
                // This provider is deliberately CPU-only. Never expose a GPU
                // tensor view through an interface that promises device -1.
                m_simulationView->release(true);
                m_simulationView = nullptr;
            }
        }
'''
if text.count(init_old) != 1:
    raise SystemExit("unexpected initialize anchor count")
text = text.replace(init_old, init_new, 1)

shutdown_old = r'''    void shutdown() override
    {
        m_views.clear();
        m_stage = nullptr;
        m_stageId = 0;
        ++m_generation;
    }
'''
shutdown_new = r'''    void shutdown() override
    {
        m_views.clear();
        if (m_simulationView)
        {
            m_simulationView->release(true);
            m_simulationView = nullptr;
        }
        m_tensorApi = nullptr;
        m_stage = nullptr;
        m_stageId = 0;
        ++m_generation;
    }
'''
if text.count(shutdown_old) != 1:
    raise SystemExit("unexpected shutdown anchor count")
text = text.replace(shutdown_old, shutdown_new, 1)

create_old = r'''    IArticulationDataView* createArticulationView(
        const char*, const char**, size_t, const char*) override
    {
        return nullptr;
    }
'''
create_new = r'''    IArticulationDataView* createArticulationView(
        const char* viewId, const char** paths, size_t numPaths, const char* engineType) override
    {
        if (!m_stage || !m_simulationView || !viewId || numPaths == 0)
            return nullptr;
        if (engineType && std::string(engineType) != "physx")
            return nullptr;
        auto copiedPaths = CopyPaths(paths, numPaths);
        if (copiedPaths.empty())
            return nullptr;

        omni::physics::tensors::IArticulationView* rawView =
            m_simulationView->createArticulationView(copiedPaths);
        if (!rawView)
            return nullptr;
        if (rawView->getCount() == 0 || rawView->getMaxDofs() == 0)
        {
            rawView->release();
            return nullptr;
        }

        auto view = std::make_unique<CpuArticulationDataView>(m_stage, std::move(copiedPaths), rawView);
        auto* raw = view.get();
        m_views[viewId] = std::move(view);
        return raw;
    }
'''
if text.count(create_old) != 1:
    raise SystemExit("unexpected createArticulationView stub count")
text = text.replace(create_old, create_new, 1)

private_old = r'''private:
    pxr::UsdStageRefPtr m_stage;
    long m_stageId = 0;
    uint64_t m_generation = 0;
    std::unordered_map<std::string, std::unique_ptr<IXformDataView>> m_views;
};
'''
private_new = r'''private:
    pxr::UsdStageRefPtr m_stage;
    long m_stageId = 0;
    uint64_t m_generation = 0;
    omni::physics::tensors::TensorApi* m_tensorApi = nullptr;
    omni::physics::tensors::ISimulationView* m_simulationView = nullptr;
    std::unordered_map<std::string, std::unique_ptr<IXformDataView>> m_views;
};
'''
if text.count(private_old) != 1:
    raise SystemExit("unexpected reader private anchor count")
text = text.replace(private_old, private_new, 1)

text.encode("ascii")
path.write_text(text, encoding="utf-8")
print("P8_ARTICULATION_PROVIDER_PATCH=APPLIED")
