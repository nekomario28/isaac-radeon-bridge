#pragma once
#include "pxr/pxr.h"
#include "pxr/imaging/hd/rendererPlugin.h"
#include "pxr/imaging/hd/rendererCreateArgs.h"
PXR_NAMESPACE_OPEN_SCOPE
class IsaacRadeonNullPlugin final:public HdRendererPlugin{
public:
bool IsSupported(HdRendererCreateArgs const&,std::string* reasonWhyNot=nullptr) const override;
bool IsSupported(bool gpuEnabled=true) const override{return true;}
HdRenderDelegate* CreateRenderDelegate() override;
HdRenderDelegate* CreateRenderDelegate(HdRenderSettingsMap const&) override;
void DeleteRenderDelegate(HdRenderDelegate*) override;
};
PXR_NAMESPACE_CLOSE_SCOPE
