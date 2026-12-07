#include "pxr/pxr.h"
#include "pxr/base/tf/token.h"
#include "pxr/usd/sdf/path.h"
#include <iostream>
PXR_NAMESPACE_USING_DIRECTIVE
int main(){TfToken t("isaac-radeon");SdfPath p("/World");std::cout<<t.GetString()<<":"<<p.GetString()<<"\n";return 0;}
