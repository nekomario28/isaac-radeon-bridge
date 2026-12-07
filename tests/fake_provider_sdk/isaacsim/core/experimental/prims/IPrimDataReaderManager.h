// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Simplified interface-shape test stub derived from Isaac Sim 6.0.1 source
// commit 987015050efebfd0cd5d3736ae47fffe5adee308. This file is used only for compile-contract tests.

#pragma once
#include <isaacsim/core/experimental/prims/IPrimDataReader.h>
namespace isaacsim { namespace core { namespace experimental { namespace prims {
struct IPrimDataReaderManager {
    virtual ~IPrimDataReaderManager() = default;
    virtual bool ensureInitialized(long,int)=0;
    virtual IPrimDataReader* getReader()=0;
    virtual uint64_t getGeneration() const=0;
};
}}}}
