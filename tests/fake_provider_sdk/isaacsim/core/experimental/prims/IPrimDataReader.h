// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Simplified interface-shape test stub derived from Isaac Sim 6.0.1 source
// commit 987015050efebfd0cd5d3736ae47fffe5adee308. This file is used only for compile-contract tests.

#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
namespace isaacsim { namespace core { namespace experimental { namespace prims {
struct Poses { const float* positions; int posCount; const float* orientations; int oriCount; };
struct IXformDataView {
    virtual ~IXformDataView() = default;
    virtual const float* getWorldPositions(int*)=0;
    virtual const float* getWorldOrientations(int*)=0;
    virtual const float* getLocalTranslations(int*)=0;
    virtual const float* getLocalOrientations(int*)=0;
    virtual const float* getLocalScales(int*)=0;
    virtual const float* getWorldPositionsHost(int*)=0;
    virtual const float* getWorldOrientationsHost(int*)=0;
    virtual const float* getLocalTranslationsHost(int*)=0;
    virtual const float* getLocalOrientationsHost(int*)=0;
    virtual const float* getLocalScalesHost(int*)=0;
    virtual Poses getWorldPoses()=0;
    virtual Poses getWorldPosesHost()=0;
    virtual bool update()=0;
    virtual bool allocateBufferFloat(const char*, size_t)=0;
    virtual bool allocateBufferUint8(const char*, size_t)=0;
    virtual uintptr_t getBufferPtr(const char*)=0;
    virtual size_t getBufferSize(const char*)=0;
    virtual int getBufferDevice()=0;
    virtual void registerFieldCallback(const char*, std::function<void()>)=0;
    virtual bool getPrimFrameName(const char*, char*, size_t)=0;
    virtual bool getPrimWorldTransform(const char*, float*, float*)=0;
};
struct IRigidBodyDataView : public IXformDataView {
    virtual const float* getLinearVelocities(int*)=0;
    virtual const float* getAngularVelocities(int*)=0;
    virtual const float* getLinearVelocitiesHost(int*)=0;
    virtual const float* getAngularVelocitiesHost(int*)=0;
};
struct LinkInfo { const char* path; const char* parentPath; };
struct IArticulationDataView : public IXformDataView {
    virtual const float* getDofPositions(int*)=0;
    virtual const float* getDofVelocities(int*)=0;
    virtual const float* getDofEfforts(int*)=0;
    virtual const float* getRootTransforms(int*)=0;
    virtual const float* getRootVelocities(int*)=0;
    virtual const uint8_t* getDofTypes(int*)=0;
    virtual const float* getDofPositionsHost(int*)=0;
    virtual const float* getDofVelocitiesHost(int*)=0;
    virtual const float* getDofEffortsHost(int*)=0;
    virtual const float* getRootTransformsHost(int*)=0;
    virtual const float* getRootVelocitiesHost(int*)=0;
    virtual const uint8_t* getDofTypesHost(int*)=0;
    virtual int getDofIndex(const char*)=0;
    virtual const char* const* getDofNames(int*)=0;
    virtual bool getArticulationLinks(const char*, const LinkInfo**, size_t*)=0;
};
struct ContactPointData {
    float positionX{};
    float positionY{};
    float positionZ{};
    float normalX{};
    float normalY{};
    float normalZ{};
    float impulseX{};
    float impulseY{};
    float impulseZ{};
};
struct ContactEventData { uint64_t body0{}; uint64_t body1{}; uint32_t eventType{}; const ContactPointData* contacts{}; uint32_t numContacts{}; };
struct ContactReportData { const ContactEventData* events{}; uint32_t numEvents{}; float simTime{}; float dt{}; };
struct IPrimDataReader {
    virtual ~IPrimDataReader() = default;
    virtual void initialize(long,int)=0;
    virtual void shutdown()=0;
    virtual IXformDataView* createXformView(const char*,const char**,size_t,const char*)=0;
    virtual IRigidBodyDataView* createRigidBodyView(const char*,const char**,size_t,const char*)=0;
    virtual IArticulationDataView* createArticulationView(const char*,const char**,size_t,const char*)=0;
    virtual void removeView(const char*)=0;
    virtual void setArticulationDofMetadata(const char*,const char**,size_t,const uint8_t*,size_t)=0;
    virtual uint64_t getGeneration() const=0;
    virtual long getStageId() const=0;
    virtual int getDeviceOrdinal() const=0;
    virtual bool enableContactReporting(const char*)=0;
    virtual bool getContactReport(const char**,size_t,ContactReportData*)=0;
};
}}}}
