#include "rendererPlugin.h"
#include "nullDelegate.h"

#include "pxr/base/tf/registryManager.h"
#include "pxr/base/tf/type.h"
#include "pxr/imaging/hd/rendererPluginRegistry.h"

PXR_NAMESPACE_USING_DIRECTIVE

TF_REGISTRY_FUNCTION(TfType)
{
    HdRendererPluginRegistry::Define<IsaacRadeonNullPlugin>();
}

PXR_NAMESPACE_OPEN_SCOPE

bool
IsaacRadeonNullPlugin::IsSupported(
    HdRendererCreateArgs const&,
    std::string* reason) const
{
    if (reason) {
        reason->clear();
    }
    return true;
}

HdRenderDelegate*
IsaacRadeonNullPlugin::CreateRenderDelegate()
{
    return new IsaacRadeonNullDelegate();
}

HdRenderDelegate*
IsaacRadeonNullPlugin::CreateRenderDelegate(HdRenderSettingsMap const&)
{
    return new IsaacRadeonNullDelegate();
}

void
IsaacRadeonNullPlugin::DeleteRenderDelegate(HdRenderDelegate* delegate)
{
    delete delegate;
}

PXR_NAMESPACE_CLOSE_SCOPE
