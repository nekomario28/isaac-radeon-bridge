#!/usr/bin/env python3
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
path = root / "extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"
text = path.read_text(encoding="utf-8")
text.encode("ascii")

marker = "P7_CONTACT_PROVIDER_ENABLED"
if marker in text:
    required = (
        "#include <omni/physx/IPhysxSimulation.h>",
        "sdfPathToToken",
        "PhysxContactReportAPI",
        "getFullContactReport",
        "m_contactEvents",
        "m_contactPoints",
    )
    missing = [token for token in required if token not in text]
    if missing:
        raise SystemExit(f"P7 contact provider is partially patched; missing: {missing}")
    print("P7_CONTACT_PROVIDER_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)


def replace_once(old: str, new: str, name: str) -> None:
    global text
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"cannot patch {name}: expected one match, found {count}")
    text = text.replace(old, new, 1)


replace_once(
    "#include <isaacsim/core/experimental/prims/IPrimDataReaderManager.h>\n"
    "#include <isaacsim/core/simulation_manager/ISimulationManager.h>\n",
    "#include <isaacsim/core/experimental/prims/IPrimDataReaderManager.h>\n"
    "#include <isaacsim/core/experimental/prims/SdfPathToken.h>\n"
    "#include <isaacsim/core/simulation_manager/ISimulationManager.h>\n"
    "\n"
    "#include <omni/physx/IPhysxSimulation.h>\n",
    "contact includes",
)

replace_once(
    "#include <pxr/usd/sdf/path.h>\n"
    "#include <pxr/usd/usd/attribute.h>\n",
    "#include <pxr/usd/sdf/path.h>\n"
    "#include <pxr/usd/sdf/types.h>\n"
    "#include <pxr/usd/usd/attribute.h>\n",
    "Sdf type include",
)

replace_once(
    "#include <pxr/usd/usd/prim.h>\n"
    "#include <pxr/usd/usd/stage.h>\n",
    "#include <pxr/usd/usd/prim.h>\n"
    "#include <pxr/usd/usd/relationship.h>\n"
    "#include <pxr/usd/usd/stage.h>\n",
    "UsdRelationship include",
)

replace_once(
    "#include <unordered_map>\n"
    "#include <utility>\n",
    "#include <unordered_map>\n"
    "#include <unordered_set>\n"
    "#include <utility>\n",
    "unordered_set include",
)

replace_once(
    "        m_views.clear();\n"
    "        ++m_generation;\n\n"
    "        pxr::UsdStageCache& cache = pxr::UsdUtilsStageCache::Get();\n",
    "        m_views.clear();\n"
    "        m_contactEvents.clear();\n"
    "        m_contactPoints.clear();\n"
    "        m_simManager =\n"
    "            carb::getCachedInterface<isaacsim::core::simulation_manager::ISimulationManager>();\n"
    "        ++m_generation;\n\n"
    "        pxr::UsdStageCache& cache = pxr::UsdUtilsStageCache::Get();\n",
    "reader initialize contact state",
)

replace_once(
    "        m_views.clear();\n"
    "        m_stage = nullptr;\n"
    "        m_stageId = 0;\n"
    "        ++m_generation;\n",
    "        m_views.clear();\n"
    "        m_contactEvents.clear();\n"
    "        m_contactPoints.clear();\n"
    "        m_simManager = nullptr;\n"
    "        m_stage = nullptr;\n"
    "        m_stageId = 0;\n"
    "        ++m_generation;\n",
    "reader shutdown contact state",
)

old_contact = """    bool enableContactReporting(const char*) override { return false; }\n\n    bool getContactReport(const char**, size_t, ContactReportData* outReport) override\n    {\n        if (outReport)\n            *outReport = ContactReportData{};\n        return false;\n    }\n"""

new_contact = r'''    // P7_CONTACT_PROVIDER_ENABLED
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
'''

replace_once(old_contact, new_contact, "contact methods")

replace_once(
    "private:\n"
    "    pxr::UsdStageRefPtr m_stage;\n"
    "    long m_stageId = 0;\n"
    "    uint64_t m_generation = 0;\n"
    "    std::unordered_map<std::string, std::unique_ptr<IXformDataView>> m_views;\n",
    "private:\n"
    "    pxr::UsdStageRefPtr m_stage;\n"
    "    long m_stageId = 0;\n"
    "    uint64_t m_generation = 0;\n"
    "    isaacsim::core::simulation_manager::ISimulationManager* m_simManager = nullptr;\n"
    "    std::unordered_map<std::string, std::unique_ptr<IXformDataView>> m_views;\n"
    "    std::vector<ContactEventData> m_contactEvents;\n"
    "    std::vector<ContactPointData> m_contactPoints;\n",
    "contact storage fields",
)

text.encode("ascii")
path.write_text(text, encoding="utf-8")
print("P7_CONTACT_PROVIDER_PATCH=APPLIED")
