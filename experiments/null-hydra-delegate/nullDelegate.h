#pragma once
#include "pxr/pxr.h"
#include "pxr/imaging/hd/renderDelegate.h"
PXR_NAMESPACE_OPEN_SCOPE
class IsaacRadeonNullDelegate final:public HdRenderDelegate{
public:
~IsaacRadeonNullDelegate() override=default;
const TfTokenVector& GetSupportedRprimTypes() const override;
const TfTokenVector& GetSupportedSprimTypes() const override;
const TfTokenVector& GetSupportedBprimTypes() const override;
HdResourceRegistrySharedPtr GetResourceRegistry() const override{return {};}
HdRenderPassSharedPtr CreateRenderPass(HdRenderIndex*,HdRprimCollection const&) override{return {};}
HdInstancer* CreateInstancer(HdSceneDelegate*,SdfPath const&) override{return nullptr;} void DestroyInstancer(HdInstancer*) override{}
HdRprim* CreateRprim(TfToken const&,SdfPath const&) override{return nullptr;} void DestroyRprim(HdRprim*) override{}
HdSprim* CreateSprim(TfToken const&,SdfPath const&) override{return nullptr;} HdSprim* CreateFallbackSprim(TfToken const&) override{return nullptr;} void DestroySprim(HdSprim*) override{}
HdBprim* CreateBprim(TfToken const&,SdfPath const&) override{return nullptr;} HdBprim* CreateFallbackBprim(TfToken const&) override{return nullptr;} void DestroyBprim(HdBprim*) override{}
void CommitResources(HdChangeTracker*) override{}
};
PXR_NAMESPACE_CLOSE_SCOPE
