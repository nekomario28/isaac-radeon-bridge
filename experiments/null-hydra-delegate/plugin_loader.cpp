#include "pxr/pxr.h"
#include "pxr/base/plug/plugin.h"
#include "pxr/base/plug/registry.h"
#include "pxr/base/tf/token.h"
#include "pxr/imaging/hd/pluginRenderDelegateUniqueHandle.h"
#include "pxr/imaging/hd/rendererCreateArgs.h"
#include "pxr/imaging/hd/rendererPlugin.h"
#include "pxr/imaging/hd/rendererPluginHandle.h"
#include "pxr/imaging/hd/rendererPluginRegistry.h"

#include <iostream>
#include <string>

PXR_NAMESPACE_USING_DIRECTIVE

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "usage: plugin_loader <plugin_dir> <plug_name>\n";
        return 2;
    }

    const std::string pluginDir = argv[1];
    const std::string plugName = argv[2];
    const TfToken rendererId("IsaacRadeonNullPlugin");

    auto& plugRegistry = PlugRegistry::GetInstance();
    auto added = plugRegistry.RegisterPlugins(pluginDir);

    std::cout << "registered:";
    for (auto const& plugin : added) {
        if (plugin) {
            std::cout << " " << plugin->GetName();
        }
    }
    std::cout << "\n";

    PlugPluginPtr target;
    for (auto const& plugin : plugRegistry.GetAllPlugins()) {
        if (plugin && plugin->GetName() == plugName) {
            target = plugin;
            break;
        }
    }
    if (!target) {
        std::cerr << "FAIL: Plug plugin not found: " << plugName << "\n";
        return 3;
    }
    if (!target->Load()) {
        std::cerr << "FAIL: Plug::Load returned false\n";
        return 4;
    }
    std::cout << "PASS: Plug::Load\n";

    auto& rendererRegistry = HdRendererPluginRegistry::GetInstance();
    HdRendererPluginHandle renderer =
        rendererRegistry.GetOrCreateRendererPlugin(rendererId);
    if (!renderer) {
        std::cerr << "FAIL: renderer registry could not instantiate "
                  << rendererId.GetString() << "\n";
        return 5;
    }
    std::cout << "PASS: HdRendererPluginRegistry instantiate\n";

    for (bool gpuEnabled : {false, true}) {
        HdRendererCreateArgs args;
        args.gpuEnabled = gpuEnabled;
        std::string reason;
        if (!renderer->IsSupported(args, &reason)) {
            std::cerr << "FAIL: IsSupported(gpuEnabled="
                      << (gpuEnabled ? "true" : "false")
                      << "): " << reason << "\n";
            return 6;
        }
        std::cout << "PASS: IsSupported(gpuEnabled="
                  << (gpuEnabled ? "true" : "false") << ")\n";
    }

    HdPluginRenderDelegateUniqueHandle delegate =
        rendererRegistry.CreateRenderDelegate(rendererId);
    if (!delegate) {
        std::cerr << "FAIL: CreateRenderDelegate returned null\n";
        return 7;
    }

    std::cout << "PASS: CreateRenderDelegate"
              << " plugin=" << delegate.GetPluginId().GetString()
              << " display=" << delegate->GetRendererDisplayName()
              << "\n";
    std::cout << "PASS: plugin loaded\n";
    return 0;
}
