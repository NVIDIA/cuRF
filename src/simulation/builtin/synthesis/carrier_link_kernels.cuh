// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "radio/device_math.cuh"
#include "synthesis/receive_rows.hpp"
namespace curf::scene::detail {
  namespace {
    using radio::scalar::polarization_basis;

    // A complex field vector in scene coordinates.
    struct FieldVector {
      c128 x, y, z;
    };

    __device__ inline c128 dot(const FieldVector& a, const FieldVector& b) {
      return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    __device__ inline c128 dot(const FieldVector& a, DVec b) {
      return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    // Body-to-scene rotation of row `row` of an f32 [N, 4] attitude cache,
    // normalized in binary64.
    __device__ inline DQuat attitude(const TensorView& attitudes, std::size_t row) {
      const float* value = device_pointer<float>(attitudes) + 4 * row;
      return compose({value[0], value[1], value[2], value[3]}, {1, 0, 0, 0});
    }

    // Unit direction of `outward` in the body frame of `body`.
    __device__ inline DVec body_direction(DQuat body, DVec outward) {
      const double inverse_length = 1 / sqrt(dot(outward, outward));
      outward = {outward.x * inverse_length,
                 outward.y * inverse_length,
                 outward.z * inverse_length};
      return rotate({body.w, -body.x, -body.y, -body.z}, outward);
    }

    // Scene-frame field of a body-frame direction and its H/V components.
    __device__ inline FieldVector scene_field(DQuat body, const double* direction, const c64* hv) {
      const radio::scalar::Polarization axes =
          polarization_basis({direction[0], direction[1], direction[2]});
      const DVec h = rotate(body, axes.h), v = rotate(body, axes.v);
      const c128 field_h{hv[0].real(), hv[0].imag()}, field_v{hv[1].real(), hv[1].imag()};
      return {field_h * h.x + field_v * v.x,
              field_h * h.y + field_v * v.y,
              field_h * h.z + field_v * v.z};
    }

    // Scene position of carrier `index`, in the block anchor frame.
    __device__ inline DVec carrier_point(const PulseBlockDevice& pulse,
                                         const CarrierArrays& carriers,
                                         std::size_t tx,
                                         std::size_t index) {
      const DVec anchor_delta =
          subtract(vector(carriers.anchor, carriers.anchor.rank == 1 ? 0 : tx),
                   vector(pulse.anchor, 0));
      const DVec local = vector(carriers.entry_pos, index);
      return {local.x + anchor_delta.x, local.y + anchor_delta.y, local.z + anchor_delta.z};
    }

    // One thread per [TX row, carrier]: both legs' body-frame directions. The
    // first carrier of a row also writes the row's carrier and beam IDs.
    __global__ void direction_kernel(const __grid_constant__ PulseBlockDevice pulse,
                                     const __grid_constant__ CarrierArrays carriers,
                                     std::size_t carrier_count,
                                     std::size_t count,
                                     const __grid_constant__ ReceiveRows rows,
                                     double* tx_directions,
                                     double* rx_directions,
                                     double* frequency_hz,
                                     std::uint32_t* tx_beam,
                                     std::uint32_t* rx_beam) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::size_t tx = index / carrier_count;
      const std::int32_t window = rows.window[tx];
      const DVec point = carrier_point(pulse, carriers, tx, index);
      const DVec transmitter = vector(pulse.tx_pos, tx);
      const DVec receiver = window >= 0 ? vector(pulse.rcv_pos, window) : transmitter;
      const DQuat tx_body = attitude(pulse.tx_att, tx);
      const DQuat rx_body = window >= 0 ? attitude(pulse.rcv_att, window) : tx_body;

      const DVec tx_direction = body_direction(tx_body, subtract(point, transmitter));
      const DVec rx_direction = body_direction(rx_body, subtract(point, receiver));
      double* tx_out = tx_directions + 3 * index;
      double* rx_out = rx_directions + 3 * index;
      tx_out[0] = tx_direction.x;
      tx_out[1] = tx_direction.y;
      tx_out[2] = tx_direction.z;
      rx_out[0] = rx_direction.x;
      rx_out[1] = rx_direction.y;
      rx_out[2] = rx_direction.z;
      if (index % carrier_count == 0) {
        frequency_hz[tx] = device_pointer<double>(pulse.carrier_hz)[tx];
        tx_beam[tx] = device_pointer<std::uint32_t>(pulse.beam_cmd_id)[tx];
        rx_beam[tx] = rows.beam[tx];
      }
    }

    // One thread per [TX row, carrier]: the projected coefficient times the
    // receive aperture lambda/sqrt(4 pi). When neither antenna is polarized
    // the coefficient is scalar and the projection is a H_tx H_rx, with no
    // geometric polarization factor. With a polarized antenna it is r^T S t
    // with complex TX field t and RX field r (no conjugation, reciprocal
    // convention): a (r . t) for a scalar coefficient, and the sensorward BSA
    // basis of the TX look (H horizontal, V = look x H) for matrix forms.
    __global__ void projection_kernel(const __grid_constant__ PulseBlockDevice pulse,
                                      const __grid_constant__ CarrierArrays carriers,
                                      AmpForm form,
                                      bool polarized,
                                      std::size_t carrier_count,
                                      std::size_t count,
                                      const __grid_constant__ ReceiveRows rows,
                                      const double* tx_directions,
                                      const double* rx_directions,
                                      const c64* tx_field,
                                      const c64* rx_field,
                                      const c64* source,
                                      c64* projected) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::size_t tx = index / carrier_count;
      const auto coefficient = [&](std::size_t component, std::size_t components) {
        const c64 value = source[index * components + component];
        return c128{value.real(), value.imag()};
      };
      const double carrier_hz = device_pointer<double>(pulse.carrier_hz)[tx];
      if (!polarized) {
        const c64 tx_h = tx_field[2 * index], rx_h = rx_field[2 * index];
        const c128 value = coefficient(0, 1) * c128{tx_h.real(), tx_h.imag()} *
                           c128{rx_h.real(), rx_h.imag()} * with_aperture(1, carrier_hz);
        projected[index] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
        return;
      }

      const std::int32_t window = rows.window[tx];
      const DQuat tx_body = attitude(pulse.tx_att, tx);
      const DQuat rx_body = window >= 0 ? attitude(pulse.rcv_att, window) : tx_body;
      const FieldVector transmit =
          scene_field(tx_body, tx_directions + 3 * index, tx_field + 2 * index);
      const FieldVector receive =
          scene_field(rx_body, rx_directions + 3 * index, rx_field + 2 * index);
      c128 value{};
      if (form == AmpForm::scalar_identity) {
        value = coefficient(0, 1) * dot(receive, transmit);
      } else {
        c128 hh{}, hv{}, vh{}, vv{};
        if (form == AmpForm::diagonal) {
          hh = coefficient(0, 2);
          vv = coefficient(1, 2);
        } else if (form == AmpForm::symmetric) {
          hh = coefficient(0, 3);
          hv = vh = coefficient(1, 3);
          vv = coefficient(2, 3);
        } else {
          hh = coefficient(0, 4);
          hv = coefficient(1, 4);
          vh = coefficient(2, 4);
          vv = coefficient(3, 4);
        }
        DVec look = subtract(vector(pulse.tx_pos, tx), carrier_point(pulse, carriers, tx, index));
        const double inverse_length = 1 / sqrt(dot(look, look));
        look = {look.x * inverse_length, look.y * inverse_length, look.z * inverse_length};
        // H = normalize(z x look) and V = look x H; at a vertical look H is +y,
        // the pole convention of the antenna-side basis.
        const radio::scalar::Polarization axes = polarization_basis(look);
        const DVec horizontal = axes.h, vertical = axes.v;
        const c128 t_h = dot(transmit, horizontal), t_v = dot(transmit, vertical);
        const c128 r_h = dot(receive, horizontal), r_v = dot(receive, vertical);
        value = r_h * (hh * t_h + hv * t_v) + r_v * (vh * t_h + vv * t_v);
      }
      value *= with_aperture(1, carrier_hz);
      projected[index] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }

    // One thread per [TX row, receive channel]: the direct leg's TX and RX
    // body-frame directions. The channel's phase center is the receive
    // reference plus its cached scene-frame offset. With `at_transmit`
    // (intra-pulse velocity) that center is moved back to the row's transmit
    // instant, as direct_kernel moves every window hearing the row, so the
    // direction does not depend on which window `rows` paired with the row.
    __global__ void direct_direction_kernel(const __grid_constant__ PulseBlockDevice pulse,
                                            std::size_t channel_count,
                                            std::size_t count,
                                            const __grid_constant__ ReceiveRows rows,
                                            bool at_transmit,
                                            double* tx_directions,
                                            double* rx_directions,
                                            double* frequency_hz,
                                            std::uint32_t* tx_beam,
                                            std::uint32_t* rx_beam) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::size_t tx = index / channel_count, channel = index % channel_count;
      const std::int32_t window = rows.window[tx];
      const DVec transmitter = vector(pulse.tx_pos, tx);
      DVec element = window >= 0 ? vector(pulse.rcv_pos, window) : transmitter;
      if (window >= 0 && pulse.rx_phase_center.rank) {
        const float* offset = device_pointer<float>(pulse.rx_phase_center) +
                              3 * (channel * pulse.rx_phase_center.shape[1] + window);
        element = {element.x + offset[0], element.y + offset[1], element.z + offset[2]};
      }
      if (window >= 0 && at_transmit)
        element = receiver_at_transmit(pulse, element, tx, static_cast<std::size_t>(window));
      const DQuat tx_body = attitude(pulse.tx_att, tx);
      const DQuat rx_body = window >= 0 ? attitude(pulse.rcv_att, window) : tx_body;
      const DVec tx_direction = body_direction(tx_body, subtract(element, transmitter));
      const DVec rx_direction = body_direction(rx_body, subtract(transmitter, element));
      double* tx_out = tx_directions + 3 * index;
      double* rx_out = rx_directions + 3 * index;
      tx_out[0] = tx_direction.x;
      tx_out[1] = tx_direction.y;
      tx_out[2] = tx_direction.z;
      rx_out[0] = rx_direction.x;
      rx_out[1] = rx_direction.y;
      rx_out[2] = rx_direction.z;
      if (channel == 0) {
        frequency_hz[tx] = device_pointer<double>(pulse.carrier_hz)[tx];
        tx_beam[tx] = device_pointer<std::uint32_t>(pulse.beam_cmd_id)[tx];
        rx_beam[tx] = rows.beam[tx];
      }
    }

    // One thread per [TX row, receive channel]: the co-polar product H_tx H_rx.
    __global__ void direct_gain_kernel(const c64* tx_field,
                                       const c64* rx_field,
                                       c64* gain,
                                       std::size_t count) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const c128 value = c128{tx_field[2 * index].real(), tx_field[2 * index].imag()} *
                         c128{rx_field[2 * index].real(), rx_field[2 * index].imag()};
      gain[index] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }

    // Complex coefficients per carrier for each source form.
    std::int64_t component_count(AmpForm form) noexcept {
      switch (form) {
        case AmpForm::diagonal:
          return 2;
        case AmpForm::symmetric:
          return 3;
        case AmpForm::full:
          return 4;
        default:
          return 1;
      }
    }

    // True if a nominal receive Jones reference is exactly H.
    bool h_reference(const c64 (&jones)[2]) noexcept {
      return jones[0].real() == 1 && jones[0].imag() == 0 && jones[1].real() == 0 &&
             jones[1].imag() == 0;
    }

  }  // namespace
}  // namespace curf::scene::detail
