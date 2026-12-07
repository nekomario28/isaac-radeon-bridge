#pragma once

#include <pxr/usd/sdf/path.h>

#include <cstdlib>
#include <cstdint>

namespace isaacsim
{
namespace core
{
namespace experimental
{
namespace prims
{

inline uint64_t sdfPathToToken(const pxr::SdfPath&)
{
    std::abort();
}

inline pxr::SdfPath tokenToSdfPath(uint64_t)
{
    std::abort();
}

} // namespace prims
} // namespace experimental
} // namespace core
} // namespace isaacsim
