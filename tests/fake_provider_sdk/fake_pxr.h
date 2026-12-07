#pragma once
#include <memory>
#include <string>
#include <utility>
#include <vector>
namespace pxr {
class TfToken {
public:
    TfToken()=default;
    TfToken(const char* value):m_value(value ? value : ""){}
    std::string GetString() const {return m_value;}
    bool operator==(const TfToken& other) const { return m_value == other.m_value; }
private:
    std::string m_value;
};
class SdfPath {
public:
    SdfPath()=default;
    SdfPath(const char* value):m_value(value ? value : ""){}
    std::string GetString() const { return m_value; }
    std::string GetName() const
    {
        const auto pos = m_value.find_last_of('/');
        return pos == std::string::npos ? m_value : m_value.substr(pos + 1);
    }
private:
    std::string m_value;
};
class GfVec3d { public: double operator[](int) const {return 0.0;} };
class GfQuatd { public: double GetReal() const {return 1.0;} GfVec3d GetImaginary() const {return {};}};
class GfRotation { public: GfQuatd GetQuat() const {return {};}};
class GfMatrix4d { public: GfVec3d ExtractTranslation() const {return {};} GfRotation ExtractRotation() const {return {};} };
class UsdTimeCode { public: static UsdTimeCode Default(){return {};}};
struct SdfValueTypeName {};
struct SdfValueTypeNamesType { SdfValueTypeName Float; };
inline SdfValueTypeNamesType gSdfValueTypeNames;
inline SdfValueTypeNamesType* SdfValueTypeNames = &gSdfValueTypeNames;
enum SdfVariability { SdfVariabilityVarying };
class UsdAttribute {
public:
    bool IsValid() const {return false;}
    explicit operator bool() const { return IsValid(); }
    template<class T> bool Get(T*) const {return false;}
    template<class T> bool Set(const T&) { return true; }
};
class UsdRelationship {
public:
    explicit operator bool() const { return true; }
};
class UsdPrim {
public:
    bool IsValid() const {return true;}
    UsdAttribute GetAttribute(const TfToken&) const {return {};}
    TfToken GetName() const {return {};}
    std::vector<TfToken> GetAppliedSchemas() const { return {}; }
    bool ApplyAPI(const TfToken&) { return true; }
    UsdRelationship GetRelationship(const TfToken&) const { return {}; }
    UsdRelationship CreateRelationship(const TfToken&, bool) { return {}; }
    UsdAttribute CreateAttribute(const TfToken&, const SdfValueTypeName&, bool, SdfVariability) { return {}; }
};
class UsdStage { public: UsdPrim GetPrimAtPath(const SdfPath&) const {return {};} };
using UsdStageRefPtr=std::shared_ptr<UsdStage>;
class UsdStageCache { public: class Id { public: static Id FromLongInt(long){return {};} }; UsdStageRefPtr Find(const Id&) {return std::make_shared<UsdStage>();} };
class UsdUtilsStageCache { public: static UsdStageCache& Get(){static UsdStageCache c; return c;} };
class UsdGeomXformable { public: UsdGeomXformable(const UsdPrim&){} explicit operator bool() const {return true;} GfMatrix4d ComputeLocalToWorldTransform(const UsdTimeCode&) const {return {};} };
}
