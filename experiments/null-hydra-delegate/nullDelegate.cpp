#include "nullDelegate.h"
PXR_NAMESPACE_OPEN_SCOPE
namespace{const TfTokenVector emptyTypes;}
const TfTokenVector& IsaacRadeonNullDelegate::GetSupportedRprimTypes() const{return emptyTypes;}
const TfTokenVector& IsaacRadeonNullDelegate::GetSupportedSprimTypes() const{return emptyTypes;}
const TfTokenVector& IsaacRadeonNullDelegate::GetSupportedBprimTypes() const{return emptyTypes;}
PXR_NAMESPACE_CLOSE_SCOPE
