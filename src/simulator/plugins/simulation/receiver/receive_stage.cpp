// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pipeline stage that applies an ordered list of receiver effects.
 *
 * The `effects` slot binds any number of IReceiverEffect models, possibly
 * none. At composition the stage chains their describe() calls over the
 * input port's signal description and publishes the result on its output
 * port. Each block, the effects run in list order: the first from the input
 * into the runtime-owned output, the rest in place, and the output header
 * takes the described noise power, unit and dtype. At a collection start
 * (Session::rearm and Session::restage) that follows a replacement of an
 * effect's parameters (IParamUpdate, such as the gain; seen as a changed
 * params_revision()), the stage describes the chain again from the first such
 * effect, so the dwell runs with the descriptions a pipeline composed with the
 * new parameters would have. Any other collection start keeps the
 * descriptions and calls no describe().
 */
#include <algorithm>
#include <cstddef>
#include <curf/simulator/runtime/capacity.hpp>
#include <vector>

#include "common/stage_planning.hpp"

namespace curf::scene::detail {
  namespace {
    constexpr PortInfo kInputs[] = {{"pulse", kPulseBlockId, false, {}},
                                    {"signal", kSignalBlockId, false, {}}};
    constexpr PortInfo kOutputs[] = {{"signal", kSignalBlockId, false, {}}};
    constexpr ModelSlotInfo kSlots[] = {{"effects", "IReceiverEffect", 1, 0, 0, false, true}};
    constexpr StageInfo kMetadata{"curf.simulation.stage.receive",
                                  kInputs,
                                  2,
                                  kOutputs,
                                  1,
                                  kSlots,
                                  1,
                                  0,
                                  {},
                                  ReusePolicy::gpu_complete};

    // Borrows the Pipeline's effect models. Output storage belongs to the
    // runtime output leases; the stage owns no CUDA buffer.
    class Receive final : public IStage,
                          public StagePlanning,
                          public IStageCapacity,
                          public IStageDescriptionUpdate,
                          public ICollectionStart,
                          public IParamUpdateStage {
      std::vector<IReceiverEffect*> effects_;
      // The effects' replaceable-parameter interfaces (null for an effect without one).
      std::vector<const IParamUpdate*> updates_;
      // descriptions_[0] is the input; descriptions_[i + 1] follows effects_[i].
      std::vector<SignalDescription> descriptions_;
      // The params_revision() of each effect when descriptions_ were derived.
      std::vector<std::uint64_t> revisions_;
      // The descriptions and revisions check_collection_start derived for the next collection,
      // which apply_collection_start installs; sized at composition, so neither call
      // allocates.
      mutable std::vector<SignalDescription> staged_;
      mutable std::vector<std::uint64_t> staged_revisions_;
      mutable bool staged_valid_ = false;
      SignalBlock signal_{};
      FieldCapacity signal_capacity_{};
      bool described_ = false, configured_ = false, prepared_ = false;

      // The bound effects in list order; fails on a foreign binding.
      static Status bound_effects(const ModelBindings& bindings,
                                  std::vector<IReceiverEffect*>& out) {
        out.clear();
        for (std::size_t i = 0; i < bindings.size(0); ++i) {
          auto* effect = dynamic_cast<IReceiverEffect*>(bindings.at(0, i));
          if (!effect) return invalid("receive effect binding is not an IReceiverEffect");
          out.push_back(effect);
        }
        return success();
      }

     public:
      [[nodiscard]] StageInfo info() const noexcept override { return kMetadata; }

      // Chain the effects' descriptions over the input's. The output keeps
      // the input's shape; effects that change the dtype are not supported.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        try {
          const PortCapacity* input_signal = query.input(1);
          const TensorSpec* input_data =
              input_signal ? input_signal->field(offsetof(SignalBlock, data)) : nullptr;
          if (output_count != 1 || !input_data)
            return invalid("receiver signal input has no data capacity");
          if (!input_signal->signal)
            return invalid("receive needs a described input signal, e.g. from synthesize");

          Status status = bound_effects(query.models, effects_);
          if (!is_ok(status)) return status;
          descriptions_.assign(1, *input_signal->signal);
          for (const IReceiverEffect* effect : effects_) {
            const SignalDescription& in = descriptions_.back();
            if (!(effect->domains() & (1u << static_cast<unsigned>(in.domain))))
              return unsupported("receive effect does not accept the signal's domain");
            SignalDescription out{};
            status = effect->describe(in, out);
            if (!is_ok(status)) return status;
            if (out.domain != in.domain || out.dtype != in.dtype)
              return unsupported("receive effects may not change the domain or dtype");
            descriptions_.push_back(out);
          }
          updates_.clear();
          revisions_.clear();
          for (const IReceiverEffect* effect : effects_) {
            const auto* update = dynamic_cast<const IParamUpdate*>(effect);
            updates_.push_back(update);
            revisions_.push_back(update != nullptr ? update->params_revision() : 0);
          }
          staged_ = descriptions_;
          staged_revisions_ = revisions_;
          described_ = true;
          signal_capacity_ = {offsetof(SignalBlock, data), *input_data};
          // Receiver effects keep the scene: forward the input's mechanisms.
          outputs[0] = {true,
                        &signal_capacity_,
                        1,
                        &descriptions_.back(),
                        nullptr,
                        input_signal->mechanisms};
          return success();
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "receive description allocation failed");
        }
      }

      // The bindings must be the effects described at composition. Declares
      // the receive-axis scaling and model-context use for planning.
      Status configure(const Params& /*params*/, const ModelBindings& bindings) noexcept override {
        if (configured_) return invalid("receiver is already configured");
        try {
          std::vector<IReceiverEffect*> bound;
          const Status status = bound_effects(bindings, bound);
          if (!is_ok(status)) return status;
          if (!described_ || bound != effects_)
            return invalid("receive effects were not described at composition");
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "receive configuration allocation failed");
        }
        plan_model_contexts_ = true;
        plan_axis(0, 0, 1, 1);
        configured_ = true;
        return success();
      }

      // The models prepare their own state.
      Status prepare(const RunContext& run) noexcept override {
        if (prepared_ || !configured_) return invalid("receiver setup differs");
        const Status status = check_run_context(run);
        if (is_ok(status)) prepared_ = true;
        return status;
      }

      // Acquire an output of the input's shape and apply the effects once,
      // after all coherent sources. The output is published only if every
      // launch was admitted; a returned status says nothing about GPU
      // completion.
      Status execute(BlockContext& ctx, const Inputs& inputs, Outputs& outputs) noexcept override {
        const auto* pulse = input<PulseBlock>(inputs, 0, kPulseBlockId);
        const auto* input_signal = input<SignalBlock>(inputs, 1, kSignalBlockId);
        if (!prepared_ || !pulse || !input_signal) return invalid("receiver inputs are absent");
        const SignalDescription& source = descriptions_.front();
        const SignalBlockHeader& header = input_signal->header;
        if (header.domain != source.domain || header.unit != source.unit ||
            header.dtype != source.dtype || header.noise_power != source.noise_power ||
            header.cal_constant != 1 || !std::isnan(header.nesz_m2))
          return invalid("receiver input differs from its described signal");

        signal_ = {};
        Status status = output(ctx,
                               0,
                               0,
                               descriptions_.back().dtype,
                               Device::cuda,
                               {header.n_ch, header.n_win, header.n_samp},
                               signal_.data);
        if (!is_ok(status)) return status;
        TensorView extra;
        if (is_ok(ctx.output_tensor(0, 1, extra)))
          return invalid("receiver signal capacity has extra fields");

        if (effects_.empty()) {
          signal_.header = header;
          const std::size_t bytes =
              static_cast<std::size_t>(header.n_ch) * static_cast<std::size_t>(header.n_win) *
              static_cast<std::size_t>(header.n_samp) * dtype_size(header.dtype);
          if (bytes)
            status = cuda_status(cudaMemcpyAsync(signal_.data.data,
                                                 input_signal->data.data,
                                                 bytes,
                                                 cudaMemcpyDeviceToDevice,
                                                 ctx.stream()));
        }

        // The first effect reads the input; the rest work in place.
        SignalBlock current = *input_signal;
        for (std::size_t i = 0; i < effects_.size() && is_ok(status); ++i) {
          ExecCtx model_context{};
          status = point_model_context(ctx, *effects_[i], model_context);
          if (is_ok(status)) status = effects_[i]->apply(*pulse, current, signal_, model_context);
          if (!is_ok(status)) return status;
          const SignalDescription& described = descriptions_[i + 1];
          if (signal_.header.unit != described.unit || signal_.header.dtype != described.dtype)
            return invalid("receive effect output differs from its description");
          signal_.header.noise_power = described.noise_power;
          current = signal_;
        }
        return is_ok(status) ? publish(outputs, 0, kSignalBlockId, &signal_, sizeof(signal_))
                             : status;
      }

      // Runtime and model ownership cover any queued work.
      Status finish(const RunContext& /*run*/) noexcept override { return success(); }

      // A re-arm that replaced an effect's parameters has applied them before this check, and
      // the effect's params_revision() changed. From the first such effect on, describe the
      // chain again over the description before it; the earlier effects keep theirs, and
      // without such an effect nothing is described. An effect that refuses the new
      // description (an ADC whose step would move, say) refuses the re-arm with
      // not_supported, and nothing changes; an effect whose describe() faults fails the
      // re-arm with that fault's code.
      Status check_collection_start(const CollectionStart& /*start*/) const noexcept override {
        staged_valid_ = false;
        if (!described_ || staged_.size() != descriptions_.size() ||
            staged_revisions_.size() != revisions_.size())
          return invalid("receive effects were not described at composition");
        std::copy(descriptions_.begin(), descriptions_.end(), staged_.begin());
        std::copy(revisions_.begin(), revisions_.end(), staged_revisions_.begin());
        std::size_t first = effects_.size();
        for (std::size_t i = 0; i < effects_.size() && first == effects_.size(); ++i)
          if (updates_[i] != nullptr && updates_[i]->params_revision() != revisions_[i]) first = i;
        for (std::size_t i = first; i < effects_.size(); ++i) {
          if (updates_[i] != nullptr) staged_revisions_[i] = updates_[i]->params_revision();
          const SignalDescription& in = staged_[i];
          SignalDescription out{};
          const Status status = effects_[i]->describe(in, out);
          if (!is_ok(status)) {
            // A refusal of the description (the codes describe() refuses an input with) is
            // not_supported here: the chain cannot take the new parameters in place. A
            // fault (out_of_memory, cuda_error, io_error, internal) keeps its code, so no
            // caller mistakes it for a refusal it can answer with a new pipeline.
            const bool refused = status.code == StatusCode::invalid_argument ||
                                 status.code == StatusCode::not_supported ||
                                 status.code == StatusCode::work_limit;
            return {refused ? StatusCode::not_supported : status.code, status.message};
          }
          if (out.domain != in.domain || out.dtype != in.dtype)
            return unsupported("receive effects may not change the domain or dtype");
          staged_[i + 1] = out;
        }
        staged_valid_ = true;
        return success();
      }

      // Install the descriptions the check derived; the next blocks take their noise power.
      Status apply_collection_start(const CollectionStart& /*start*/) noexcept override {
        if (!staged_valid_) return invalid("receive collection start was not checked");
        std::copy(staged_.begin(), staged_.end(), descriptions_.begin());
        std::copy(staged_revisions_.begin(), staged_revisions_.end(), revisions_.begin());
        staged_valid_ = false;
        return success();
      }

      const SignalDescription* staged_description(std::size_t port) const noexcept override {
        return port == 0 && staged_valid_ ? &staged_.back() : nullptr;
      }
    };
  }  // namespace

  Status register_receive_stage(Registry& registry) noexcept {
    return registry.add_stage(
        {kMetadata,
         &empty_schema(),
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<Receive>(out); },
          delete_stage},
         {},
         true,
         // prepare refuses a run context without a scene and phases.
         true});
  }
}  // namespace curf::scene::detail
