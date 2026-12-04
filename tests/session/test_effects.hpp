// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Receiver effects of the Session tests, registered beside the built-in types: all
 * leave the signal unchanged.
 *
 * - test.receiver.described_once refuses a second describe(), as an effect written to the
 *   composition-only describe() contract may; it follows collection starts
 *   (CollectionIndependent).
 * - test.receiver.faulted fails a second describe() with internal: a fault, not a refusal.
 * - test.receiver.unmarked follows collection starts but has no IParamUpdateModel.
 * - test.receiver.fixed has no ICollectionStart, so a pipeline with it cannot be re-armed or
 *   restaged.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/factory.hpp>

#include "support.hpp"

namespace simtest {
  // The identity on the receive chain's signal: in place, or copied to `out`.
  class IdentityEffect : public IReceiverEffect {
   public:
    Status prepare(const RunContext& /*run*/) noexcept override { return success(); }
    std::uint32_t domains() const noexcept override {
      return 1u << static_cast<unsigned>(Domain::fast_time);
    }
    Status describe(const SignalDescription& in, SignalDescription& out) const noexcept override {
      out = in;
      return success();
    }
    Status apply(const PulseBlock& /*pulse*/,
                 const SignalBlock& in,
                 SignalBlock& out,
                 const ExecCtx& ctx) const noexcept override {
      SignalBlock result = out;
      result.header = in.header;
      if (in.data.data != out.data.data) {
        const std::size_t bytes = static_cast<std::size_t>(in.header.n_ch) *
                                  static_cast<std::size_t>(in.header.n_win) *
                                  static_cast<std::size_t>(in.header.n_samp) * sizeof(c64);
        if (cudaMemcpyAsync(out.data.data,
                            in.data.data,
                            bytes,
                            cudaMemcpyDeviceToDevice,
                            ctx.stream) != cudaSuccess)
          return {StatusCode::cuda_error, "test effect copy failed"};
      }
      out = result;
      return success();
    }
  };

  class DescribedOnce final : public IdentityEffect,
                              public CollectionIndependent,
                              public IParamUpdateModel {
   public:
    static constexpr ModelInfo kInfo{"test.receiver.described_once",
                                     "IReceiverEffect",
                                     1,
                                     0,
                                     0,
                                     ReusePolicy::immutable_model};
    explicit DescribedOnce(const Params& /*params*/) {}
    ModelInfo info() const noexcept override { return kInfo; }
    Status describe(const SignalDescription& in, SignalDescription& out) const noexcept override {
      if (described_) return {StatusCode::invalid_argument, "described a second time"};
      described_ = true;
      return IdentityEffect::describe(in, out);
    }

   private:
    mutable bool described_ = false;
  };

  // An effect whose second describe() fails with a fault code (internal), not a refusal.
  class FaultedEffect final : public IdentityEffect,
                              public CollectionIndependent,
                              public IParamUpdateModel {
   public:
    static constexpr ModelInfo kInfo{"test.receiver.faulted",
                                     "IReceiverEffect",
                                     1,
                                     0,
                                     0,
                                     ReusePolicy::immutable_model};
    explicit FaultedEffect(const Params& /*params*/) {}
    ModelInfo info() const noexcept override { return kInfo; }
    Status describe(const SignalDescription& in, SignalDescription& out) const noexcept override {
      if (described_) return {StatusCode::internal, "the second describe() faulted"};
      described_ = true;
      return IdentityEffect::describe(in, out);
    }

   private:
    mutable bool described_ = false;
  };

  // An effect that follows a collection start but does not declare that it follows parameter
  // replacement (no IParamUpdateModel): a re-arm with parameter entries is refused.
  class UnmarkedEffect final : public IdentityEffect, public CollectionIndependent {
   public:
    static constexpr ModelInfo kInfo{"test.receiver.unmarked",
                                     "IReceiverEffect",
                                     1,
                                     0,
                                     0,
                                     ReusePolicy::immutable_model};
    explicit UnmarkedEffect(const Params& /*params*/) {}
    ModelInfo info() const noexcept override { return kInfo; }
  };

  class FixedEffect final : public IdentityEffect {
   public:
    static constexpr ModelInfo kInfo{"test.receiver.fixed",
                                     "IReceiverEffect",
                                     1,
                                     0,
                                     0,
                                     ReusePolicy::immutable_model};
    explicit FixedEffect(const Params& /*params*/) {}
    ModelInfo info() const noexcept override { return kInfo; }
  };

  inline constexpr ParamSchema kTestEffectSchema{.type = ParamType::object,
                                                 .description = param_string("No parameters.")};

  /** The built-in types (builtins) and the test effects. */
  inline int with_test_effects(curf_registry* registry, const curf_host_info* host) {
    if (builtins(registry, host) != 0) return 1;
    const ModelRegistration once{DescribedOnce::kInfo,
                                 &kTestEffectSchema,
                                 {nullptr,
                                  [](void*, const Params& params, IModel*& out) noexcept {
                                    return create_model<DescribedOnce>(out, params);
                                  },
                                  delete_model},
                                 {}};
    const ModelRegistration fixed{FixedEffect::kInfo,
                                  &kTestEffectSchema,
                                  {nullptr,
                                   [](void*, const Params& params, IModel*& out) noexcept {
                                     return create_model<FixedEffect>(out, params);
                                   },
                                   delete_model},
                                  {}};
    const ModelRegistration unmarked{UnmarkedEffect::kInfo,
                                     &kTestEffectSchema,
                                     {nullptr,
                                      [](void*, const Params& params, IModel*& out) noexcept {
                                        return create_model<UnmarkedEffect>(out, params);
                                      },
                                      delete_model},
                                     {}};
    const ModelRegistration faulted{FaultedEffect::kInfo,
                                    &kTestEffectSchema,
                                    {nullptr,
                                     [](void*, const Params& params, IModel*& out) noexcept {
                                       return create_model<FaultedEffect>(out, params);
                                     },
                                     delete_model},
                                    {}};
    return is_ok(registry->add_model(once)) && is_ok(registry->add_model(fixed)) &&
                   is_ok(registry->add_model(unmarked)) && is_ok(registry->add_model(faulted))
               ? 0
               : 1;
  }
}  // namespace simtest
