// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Factory and setup helpers for model and stage registrations.
 *
 * Factories and setup calls are noexcept, while constructors read parameters
 * with throwing accessors (curf/simulator/config/params.hpp). These helpers map the
 * exceptions to a Status. Everything here is inline and compiled into the plug-in's own
 * library, so no exception ever crosses a library boundary.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <new>
#include <type_traits>
#include <utility>

namespace curf {
  /**
   * Run setup code, such as a factory body or a noexcept configure() that
   * reads parameters, and return its Status. A ParamError becomes
   * invalid_argument with its message, a thrown Status is returned as is,
   * std::bad_alloc becomes out_of_memory and any other exception internal.
   * `setup` returns Status or nothing (success).
   */
  template <class Setup>
  Status guarded_setup(Setup&& setup) noexcept {
    try {
      if constexpr (std::is_void_v<std::invoke_result_t<Setup&>>) {
        setup();
        return success();
      } else {
        return setup();
      }
    } catch (const ParamError& error) {
      return failure(StatusCode::invalid_argument, error.message);
    } catch (const Status& status) {
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "plugin setup allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "plugin setup failed");
    }
  }

  /**
   * Construct Model(args...) into `out`, for a ModelFactory::create body;
   * `out` stays null on failure, with the status mapping of guarded_setup.
   */
  template <class Model, class... Args>
  Status create_model(IModel*& out, Args&&... args) noexcept {
    out = nullptr;
    return guarded_setup([&] { out = new Model(std::forward<Args>(args)...); });
  }

  /** Construct Stage(args...) into `out`, as create_model does for a model. */
  template <class Stage, class... Args>
  Status create_stage(IStage*& out, Args&&... args) noexcept {
    out = nullptr;
    return guarded_setup([&] { out = new Stage(std::forward<Args>(args)...); });
  }

  /** ModelFactory::destroy for a model created with new; the factory state is unused. */
  inline void delete_model([[maybe_unused]] void* state, IModel* model) noexcept { delete model; }

  /** StageFactory::destroy for a stage created with new; the factory state is unused. */
  inline void delete_stage([[maybe_unused]] void* state, IStage* stage) noexcept { delete stage; }
}  // namespace curf
