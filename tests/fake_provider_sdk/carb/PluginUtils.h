#pragma once
namespace carb {
enum class PluginHotReload { eDisabled };
struct PluginImplDesc {
    const char* name;
    const char* description;
    const char* author;
    PluginHotReload hotReload;
    const char* build;
};
template <typename T> T* getCachedInterface() { return nullptr; }
}
#define CARB_PLUGIN_IMPL(...)
