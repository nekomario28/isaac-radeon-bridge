#!/usr/bin/env python3
import ast
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source_path = root / "extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"
template_path = root / "scripts/patch-provider-articulation.py"
text = source_path.read_text(encoding="utf-8")
text.encode("ascii")

marker = "P8_ARTICULATION_PROVIDER_ENABLED"
if marker in text:
    print("P8_ARTICULATION_PROVIDER_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)
if "P7_CONTACT_PROVIDER_ENABLED" not in text:
    raise SystemExit("P8 articulation composer requires P7 contact patch first")

# Reuse the reviewed class body from the standalone P8 patch template without
# executing that template's base-v21-specific anchors.
tree = ast.parse(template_path.read_text(encoding="utf-8"))
class_block = None
for node in tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "class_block":
                class_block = ast.literal_eval(node.value)
                break
    if class_block is not None:
        break
if not isinstance(class_block, str) or marker not in class_block:
    raise SystemExit("failed to extract reviewed CpuArticulationDataView class block")

# Imported URDF assets can expose the same DOF with a TensorApi USD path whose
# hierarchy differs from the authored joint prim path passed by EffortSensor.
# Preserve exact-path matching first, then fall back only when the leaf joint
# name is unique inside this one articulation view. Ambiguous names fail closed.
# P12 can emit bounded stderr diagnostics here when ISAAC_RADEON_P12_TRACE is
# explicitly set. Normal interactive use stays quiet.
dof_index_old = r'''    int getDofIndex(const char* dofPrimPath) override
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
'''
dof_index_new = r'''    int getDofIndex(const char* dofPrimPath) override
    {
        const bool p12Trace = std::getenv("ISAAC_RADEON_P12_TRACE") != nullptr;
        if (!m_rawView || !dofPrimPath)
        {
            if (p12Trace)
                std::fprintf(stderr, "P12_DOF_LOOKUP_INVALID raw_view=%d path=%s\n",
                             m_rawView ? 1 : 0, dofPrimPath ? dofPrimPath : "<null>");
            return -1;
        }

        // P12_DOF_PATH_FALLBACK_ENABLED
        const pxr::SdfPath targetPath(dofPrimPath);
        const std::string target = targetPath.GetString();
        const std::string targetName = targetPath.GetName();
        int uniqueNameMatch = -1;

        if (p12Trace)
            std::fprintf(stderr, "P12_DOF_LOOKUP_REQUEST target=%s leaf=%s max_dofs=%u\n",
                         target.c_str(), targetName.c_str(), static_cast<unsigned>(m_maxDofs));
        for (uint32_t i = 0; i < m_maxDofs; ++i)
        {
            const char* path = m_rawView->getUsdDofPath(0, i);
            if (p12Trace)
                std::fprintf(stderr, "P12_DOF_LOOKUP_CANDIDATE index=%u path=%s\n",
                             static_cast<unsigned>(i), path ? path : "<null>");
            if (!path)
                continue;
            if (target == path)
            {
                if (p12Trace)
                    std::fprintf(stderr, "P12_DOF_LOOKUP_RESULT kind=exact index=%u\n",
                                 static_cast<unsigned>(i));
                return static_cast<int>(i);
            }

            const pxr::SdfPath rawPath(path);
            if (rawPath.GetName() == targetName)
            {
                if (uniqueNameMatch >= 0)
                {
                    if (p12Trace)
                        std::fprintf(stderr, "P12_DOF_LOOKUP_RESULT kind=ambiguous index=-1\n");
                    return -1;
                }
                uniqueNameMatch = static_cast<int>(i);
            }
        }
        if (p12Trace)
            std::fprintf(stderr, "P12_DOF_LOOKUP_RESULT kind=%s index=%d\n",
                         uniqueNameMatch >= 0 ? "unique_leaf" : "none", uniqueNameMatch);
        return uniqueNameMatch;
    }
'''
if class_block.count(dof_index_old) != 1:
    raise SystemExit("unexpected reviewed getDofIndex block")
class_block = class_block.replace(dof_index_old, dof_index_new, 1)


def replace_once(old: str, new: str, name: str) -> None:
    global text
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"cannot patch {name}: expected one match, found {count}")
    text = text.replace(old, new, 1)


include_anchor = "#include <isaacsim/core/simulation_manager/ISimulationManager.h>\n"
replace_once(
    include_anchor,
    include_anchor
    + "\n#include <cstdio>\n"
    + "#include <cstdlib>\n"
    + "#include <omni/physics/tensors/IArticulationView.h>\n"
    + "#include <omni/physics/tensors/ISimulationView.h>\n"
    + "#include <omni/physics/tensors/TensorApi.h>\n"
    + "#include <omni/physics/tensors/TensorDesc.h>\n",
    "P8 tensor includes",
)

class_anchor = "\nstd::vector<std::string> CopyPaths(const char** paths, size_t count)\n"
replace_once(class_anchor, class_block + class_anchor, "CpuArticulationDataView class")

init_old = r'''        (void)deviceOrdinal; // CPU provider always reports -1.
        m_views.clear();
        m_contactEvents.clear();
        m_contactPoints.clear();
        m_simManager =
            carb::getCachedInterface<isaacsim::core::simulation_manager::ISimulationManager>();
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
'''
replace_once(init_old, init_new, "reader initialize after P7")

shutdown_old = r'''    void shutdown() override
    {
        m_views.clear();
        m_contactEvents.clear();
        m_contactPoints.clear();
        m_simManager = nullptr;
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
        m_contactEvents.clear();
        m_contactPoints.clear();
        m_simManager = nullptr;
        m_stage = nullptr;
        m_stageId = 0;
        ++m_generation;
    }
'''
replace_once(shutdown_old, shutdown_new, "reader shutdown after P7")

create_old = r'''    IArticulationDataView* createArticulationView(
        const char*, const char**, size_t, const char*) override
    {
        return nullptr;
    }
'''
create_new = r'''    IArticulationDataView* createArticulationView(
        const char* viewId, const char** paths, size_t numPaths, const char* engineType) override
    {
        const bool p12Trace = std::getenv("ISAAC_RADEON_P12_TRACE") != nullptr;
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
'''
replace_once(create_old, create_new, "createArticulationView")

private_old = r'''private:
    pxr::UsdStageRefPtr m_stage;
    long m_stageId = 0;
    uint64_t m_generation = 0;
    isaacsim::core::simulation_manager::ISimulationManager* m_simManager = nullptr;
    std::unordered_map<std::string, std::unique_ptr<IXformDataView>> m_views;
    std::vector<ContactEventData> m_contactEvents;
    std::vector<ContactPointData> m_contactPoints;
};
'''
private_new = r'''private:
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
'''
replace_once(private_old, private_new, "reader private fields after P7")

text.encode("ascii")
source_path.write_text(text, encoding="utf-8")
print("P8_ARTICULATION_PROVIDER_PATCH=APPLIED_AFTER_P7")
print("P12_DOF_PATH_FALLBACK=UNIQUE_LEAF_NAME")
print("P12_DOF_LOOKUP_TRACE=OPT_IN_ISAAC_RADEON_P12_TRACE")
