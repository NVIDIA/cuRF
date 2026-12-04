// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Defines the out-of-line virtual destructors of the contract interfaces.
 *
 * Anchoring each vtable in the contracts library gives every plug-in the same
 * type identity for these interfaces.
 */
#include <curf/simulation/interfaces.hpp>

namespace curf {
  ITruthControl::~ITruthControl() = default;
  IModel::~IModel() = default;
  ITimeline::~ITimeline() = default;
  Status ITimeline::transmit_count(std::int64_t,
                                   std::int32_t count,
                                   std::int32_t& out) const noexcept {
    TimelineDescription description{};
    const Status status = describe(description);
    if (!is_ok(status)) return status;
    if (count < 0) return failure(StatusCode::invalid_argument, "invalid timeline count span");
    if (description.lookback_s != 0)
      return failure(StatusCode::not_supported,
                     "a timeline with a look-back must report its transmit counts "
                     "(ITimeline::transmit_count)");
    out = count;
    return success();
  }
  ICollectionStart::~ICollectionStart() = default;
  ICollectionTimeline::~ICollectionTimeline() = default;
  IDdmTimeline::~IDdmTimeline() = default;
  ICollectionRestage::~ICollectionRestage() = default;
  IKinematics::~IKinematics() = default;
  IKnotMotion::~IKnotMotion() = default;
  IParamUpdate::~IParamUpdate() = default;
  IParamUpdateModel::~IParamUpdateModel() = default;
  IAntennaTable::~IAntennaTable() = default;
  IRotationCenter::~IRotationCenter() = default;
  IBaseKinematics::~IBaseKinematics() = default;
  IEnvironmentSource::~IEnvironmentSource() = default;
  ISeaCurrent::~ISeaCurrent() = default;
  IEnvironmentLayer::~IEnvironmentLayer() = default;
  IRigidMesh::~IRigidMesh() = default;
  ISurfaceReflectivity::~ISurfaceReflectivity() = default;
  IAntennaPattern::~IAntennaPattern() = default;
  IArrayGeometry::~IArrayGeometry() = default;
  IWaveform::~IWaveform() = default;
  IEnvironmentModel::~IEnvironmentModel() = default;
  IWaveComponents::~IWaveComponents() = default;
  IPointScene::~IPointScene() = default;
  ITrajectoryScene::~ITrajectoryScene() = default;
  IRcsModel::~IRcsModel() = default;
  ICarrierSink::~ICarrierSink() = default;
  IScatteringMechanism::~IScatteringMechanism() = default;
  IPropagation::~IPropagation() = default;
  IReceiverEffect::~IReceiverEffect() = default;
}  // namespace curf
