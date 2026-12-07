#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo '=== provider quick audit ==='
bash -n "$ROOT/scripts/probe-provider-sdk.sh"
bash -n "$ROOT/scripts/prepare-provider-source.sh"
bash -n "$ROOT/scripts/prepare-physx-sdk.sh"
bash -n "$ROOT/scripts/build-cpu-provider.sh"
bash -n "$ROOT/scripts/run-cpu-provider-import.sh"
bash -n "$ROOT/scripts/run-cpu-provider-raycast.sh"
bash -n "$ROOT/scripts/run-cpu-provider-imu.sh"
bash -n "$ROOT/scripts/run-cpu-provider-imu-live.sh"
bash -n "$ROOT/scripts/run-cpu-provider-contact.sh"
bash -n "$ROOT/scripts/run-cpu-provider-joint-state.sh"
bash -n "$ROOT/scripts/run-cpu-provider-effort.sh"

python3 - "$ROOT" <<'PY_COMPILE'
import sys
from pathlib import Path
root=Path(sys.argv[1])
for rel in (
    'scripts/probe-cpu-provider-import.py',
    'scripts/probe-cpu-provider-raycast.py',
    'scripts/probe-cpu-provider-imu.py',
    'scripts/probe-cpu-provider-imu-live.py',
    'scripts/probe-cpu-provider-contact.py',
    'scripts/probe-cpu-provider-joint-state.py',
    'scripts/probe-cpu-provider-effort.py',
    'scripts/classify-imu-probe.py',
    'scripts/classify-live-imu-probe.py',
    'scripts/classify-contact-probe.py',
    'scripts/classify-joint-state-probe.py',
    'scripts/classify-effort-probe.py',
    'scripts/patch-provider-contact.py',
    'scripts/patch-provider-articulation.py',
    'scripts/patch-provider-articulation-after-contact.py',
    'scripts/audit-native-sensor-backend.py',
    'scripts/classify-first-failure.py',
    'scripts/summarize-provider-pipeline.py',
    'scripts/repair-provider-v21.py',
    'tests/test_live_imu_classifier.py',
):
    p=root/rel
    compile(p.read_text(encoding='utf-8'), str(p), 'exec')

assert not (root/'scripts/patch-provider-physx-interface-acquire.py').exists(), \
    'obsolete ABI-only PhysX descriptor workaround must not return'

for base in (root/'scripts', root/'tests'):
    for p in base.glob('*'):
        if p.is_file() and p.suffix in {'.py', '.sh'}:
            assert not p.read_bytes().startswith(b'\\\n'), f'leading literal backslash regression: {p.relative_to(root)}'
PY_COMPILE

python3 - "$ROOT" <<'PY'
import sys, tomllib
from pathlib import Path
root=Path(sys.argv[1])
for rel in (
    'apps/isaac.radeon.cpu.provider.import.kit',
    'apps/isaac.radeon.cpu.provider.raycast.kit',
    'apps/isaac.radeon.cpu.provider.imu.kit',
    'apps/isaac.radeon.cpu.provider.imu.live.kit',
    'apps/isaac.radeon.cpu.provider.contact.kit',
    'apps/isaac.radeon.cpu.provider.joint.state.kit',
    'apps/isaac.radeon.cpu.provider.effort.kit',
    'extensions/isaac.radeon.primdata.cpu/config/extension.toml',
):
    tomllib.loads((root/rel).read_text())

src_path=root/'extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp'
src=src_path.read_text(encoding='utf-8')
src.encode('ascii')
for bad in ('retur ok;', 'cr[1]', 'cÆ[2]', 'cV[', 'dwh='):
    assert bad not in src, f'provider corruption token: {bad!r}'
for token in (
    'IPrimDataReader', 'IPrimDataReaderManager', 'createRigidBodyView',
    'getPrimWorldTransform', 'getLinearVelocitiesHost', 'getAngularVelocitiesHost',
    'getSimulationTimeMonotonic', 'getNumPhysicsSteps', 'getContactReport',
    'pw[1] * cv[1]', 'cv[2] * pw[2]', 'double dx = -cv[0]',
):
    assert token in src, token
assert ('dw /= qn;' in src) or ('dw = dw / qn;' in src)

contact_patch=(root/'scripts/patch-provider-contact.py').read_text()
for token in (
    'P7_CONTACT_PROVIDER_ENABLED',
    '#include <omni/physx/IPhysxSimulation.h>',
    'PhysxContactReportAPI',
    'physxContactReport:threshold',
    'physxContactReport:reportPairs',
    'getFullContactReport',
    'sdfPathToToken',
    'm_contactEvents', 'm_contactPoints',
    'getCachedInterface<omni::physx::IPhysxSimulation>',
):
    assert token in contact_patch, f'contact provider patch contract missing: {token}'

articulation_template=(root/'scripts/patch-provider-articulation.py').read_text()
articulation_composer=(root/'scripts/patch-provider-articulation-after-contact.py').read_text()
for token in (
    'P8_ARTICULATION_PROVIDER_ENABLED',
    'class CpuArticulationDataView',
    'createSimulationView',
    'createArticulationView',
    'getDofPositionsHost',
    'getDofProjectedJointForces',
    'TensorDataType::eUint8',
):
    assert token in articulation_template, f'P8 articulation template missing: {token}'
for token in (
    'requires P7 contact patch first',
    'P8_ARTICULATION_PROVIDER_PATCH=APPLIED_AFTER_P7',
    'patch-provider-articulation.py',
):
    assert token in articulation_composer, f'P8 articulation composer missing: {token}'

physx_prep=(root/'scripts/prepare-physx-sdk.sh').read_text()
for token in (
    'COMMIT="517a0073715120e114ee055b63b26c95e00d9039"',
    'TAG="110.1-omni-and-physx-5.9.0"',
    'omni/ovruntime/include/omni/physx',
    'omni/ovruntime/include/omni/physics/tensors',
    'CARB_PLUGIN_INTERFACE("omni::physx::IPhysxSimulation", 5, 0)',
    'CARB_PLUGIN_INTERFACE("omni::physics::tensors::TensorApi", 0, 1)',
):
    assert token in physx_prep, f'PhysX 110.1 pin contract missing: {token}'
assert '3ca45ad36e9755f7c8c5bea9f7c57d308d9f0c54' not in physx_prep
assert 'ovphysx/ovruntime/include/omni/physx' not in physx_prep

build=(root/'scripts/build-cpu-provider.sh').read_text()
for token in (
    'patch-provider-articulation-after-contact.py',
    'omni/ovruntime/include/omni/physx/IPhysxSimulation.h',
    'omni/ovruntime/include/omni/physics/tensors/TensorApi.h',
    'CARB_PLUGIN_INTERFACE("omni::physx::IPhysxSimulation", 5, 0)',
    'CARB_PLUGIN_INTERFACE("omni::physics::tensors::TensorApi", 0, 1)',
    'getCachedInterface<omni::physx::IPhysxSimulation>',
    'getCachedInterface<omni::physics::tensors::TensorApi>',
):
    assert token in build, f'P8 build ABI guard missing: {token}'
assert 'patch-provider-physx-interface-acquire.py' not in build
assert 'tryAcquireInterfaceWithClient' not in build

cmake=(root/'extensions/isaac.radeon.primdata.cpu/CMakeLists.txt').read_text()
for token in (
    'ISAAC_SIM_MANAGER_INCLUDE_DIR',
    'ISAAC_FABRIC_INCLUDE_DIR',
    '${ISAAC_ROOT}/kit/dev/fabric/include',
    'omni/fabric/RationalTime.h',
    'omni/fabric/FabricTime.h',
    'omni/fabric/core/RationalTime.h',
    'omni/fabric/stage/interface/IStageReaderWriter.h',
    'PHYSX_SDK_ROOT',
    'ISAAC_PHYSX_INCLUDE_DIR',
    '${PHYSX_SDK_ROOT}/omni/ovruntime/include',
    'omni/physx/IPhysxSimulation.h',
    'omni/physx/ContactEvent.h',
    '"-Wl,--no-as-needed"',
    '"-Wl,--as-needed"',
    'set_target_properties(',
    'OUTPUT_NAME "isaac.radeon.primdata.cpu.plugin"',
    'LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin"',
    'BUILD_RPATH',
):
    assert token in cmake, f'CMake contract missing: {token}'
assert '--as-neded' not in cmake
assert '${PHYSX_SDK_ROOT}/ovphysx/ovruntime/include' not in cmake

ray=(root/'scripts/probe-cpu-provider-raycast.py').read_text()
for token in (
    'IsaacRaycastSensor.Define', 'CreateRayTimeOffsetsAttr(Vt.FloatArray([]))',
    'acquire_raycast_sensor_interface', 'get_sensor_reading',
    'depth_about_4m',
):
    assert token in ray, token

imu=(root/'scripts/probe-cpu-provider-imu.py').read_text()
for token in (
    'IsaacImuSensor.Define', 'acquire_imu_sensor_interface',
    'get_sensor_reading(SENSOR_PATH, True)',
    'get_sensor_reading(SENSOR_PATH, False)',
    'gravity_z_ok', 'official_imu_static_ready',
    'CPU_PROVIDER_IMU_PROBE=',
):
    assert token in imu, token

live=(root/'scripts/probe-cpu-provider-imu-live.py').read_text()
for token in (
    'IsaacImuSensor.Define', 'CreateKinematicEnabledAttr(True)',
    'AddRotateZOp', 'max_abs_angular_velocity_z',
    'orientation_changed', 'official_imu_live_ready',
    'CPU_PROVIDER_IMU_LIVE_PROBE=',
):
    assert token in live, token

contact=(root/'scripts/probe-cpu-provider-contact.py').read_text()
for token in (
    'IsaacContactSensor.Define', 'acquire_contact_sensor_interface',
    'get_sensor_reading(SENSOR_PATH)', 'get_raw_contacts(SENSOR_PATH)',
    'unique_pair_count', 'max_impulse_norm', 'max_force',
    'official_contact_static_ready', 'CPU_PROVIDER_CONTACT_PROBE=',
):
    assert token in contact, token

joint=(root/'scripts/probe-cpu-provider-joint-state.py').read_text()
for token in (
    'ArticulationRootAPI.Apply', 'RevoluteJoint.Define', 'DriveAPI.Apply',
    'acquire_joint_state_sensor_interface', 'get_sensor_reading(ROOT_PATH)',
    'dof_count_one', 'dof_name_ok', 'dof_type_revolute',
    'position_nonzero', 'official_joint_state_ready',
    'CPU_PROVIDER_JOINT_STATE_PROBE=',
):
    assert token in joint, token

joint_classifier=(root/'scripts/classify-joint-state-probe.py').read_text()
for token in (
    'PASS_CPU_PROVIDER_OFFICIAL_JOINT_STATE',
    'BLOCK_JOINT_STATE_DOF_COUNT',
    'BLOCK_JOINT_STATE_DOF_TYPE',
    'CPU_PROVIDER_JOINT_STATE_PROBE=',
):
    assert token in joint_classifier, token

effort=(root/'scripts/probe-cpu-provider-effort.py').read_text()
for token in (
    'acquire_effort_sensor_interface',
    'EXPECTED_TORQUE = 2.0 * 9.81 * 1.0',
    'FixedJoint.Define', 'RevoluteJoint.Define',
    'get_sensor_reading(JOINT_PATH)',
    'median_effort_abs', 'effort_about_expected',
    'CPU_PROVIDER_EFFORT_PROBE=',
):
    assert token in effort, token

effort_classifier=(root/'scripts/classify-effort-probe.py').read_text()
for token in (
    'PASS_CPU_PROVIDER_OFFICIAL_EFFORT',
    'BLOCK_EFFORT_ZERO',
    'BLOCK_EFFORT_PHYSICS_VALUE',
    'CPU_PROVIDER_EFFORT_PROBE=',
):
    assert token in effort_classifier, token

print('PROVIDER_QUICK_AUDIT=PASS')
PY
