// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Generates the JSON Schema (draft 2020-12) for schema-one pipeline YAML from
// the registered model and stage types. Each type contributes its parameter
// schema, model slots and port capacities; the execution block is fixed.
#include <utility>

#include "internal.hpp"

namespace curf {
  class CompositionText {
   public:
    std::string value;
  };

  namespace composer_detail {
    std::string quoted(std::string_view text) {
      constexpr char digits[] = "0123456789abcdef";
      std::string out = "\"";
      for (const unsigned char byte : text) {
        if (byte == '"' || byte == '\\') {
          out += '\\';
          out += static_cast<char>(byte);
        } else if (byte < 0x20) {
          out += "\\u00";
          out += digits[byte >> 4];
          out += digits[byte & 15];
        } else
          out += static_cast<char>(byte);
      }
      return out + '"';
    }
  }  // namespace composer_detail

  namespace {
    using namespace composer_detail;

    // Appends schema text and rejects output beyond the caller's byte budget.
    class Writer {
     public:
      explicit Writer(std::size_t maximum) : maximum_(maximum) {}
      void add(std::string_view text) {
        if (text.size() > maximum_ - value.size())
          reject("$", "composition schema output limit exceeded", StatusCode::work_limit);
        value.append(text);
      }
      std::string value;

     private:
      std::size_t maximum_;
    };

    constexpr const char* kNamePattern = "^[A-Za-z_][A-Za-z0-9_-]{0,126}$";
    constexpr const char* kEndpointSchema =
        R"({"type":"string","pattern":"^[A-Za-z_][A-Za-z0-9_-]{0,126}\\.[A-Za-z_][A-Za-z0-9_-]{0,126}$"})";
    constexpr const char* kNonNegative =
        R"({"type":"integer","minimum":0,"maximum":9223372036854775807})";
    constexpr const char* kTensorSchema =
        R"({"type":"object","additionalProperties":false,"required":["dtype","shape"],"properties":{"dtype":{"enum":["f32","f64","c64","c128","ci16","i8","i16","i32","i64","u8","u16","u32","u64"]},"device":{"enum":["cuda","host_pinned","host"],"default":"cuda"},"shape":{"type":"array","maxItems":5,"items":{"type":"integer","minimum":0,"maximum":9223372036854775807}}}})";
    constexpr const char* kHostTensorSchema =
        R"({"type":"object","additionalProperties":false,"required":["dtype","shape"],"properties":{"dtype":{"enum":["f32","f64","c64","c128","ci16","i8","i16","i32","i64","u8","u16","u32","u64"]},"shape":{"type":"array","maxItems":5,"items":{"type":"integer","minimum":0,"maximum":9223372036854775807}}}})";

    void parameter_schema(Writer& out, const ParamSchema& schema, const config::Limits& limits) {
      config::Error error{};
      config::Text* text = nullptr;
      checked(config::authored_json_schema(schema, text, error, limits), "$", &error);
      const std::unique_ptr<config::Text, decltype(&config::destroy_text)> owner(
          text,
          config::destroy_text);
      out.add(raw(config::text(*text)));
    }

    // True when an empty mapping normalizes, so "params" may be omitted.
    bool params_optional(const ParamSchema& schema, const config::Limits& limits) {
      constexpr Params empty{ParamKind::object, {.object = {nullptr, 0}}};
      config::Error error{};
      config::Document* document = nullptr;
      const Status status =
          config::normalize_authored_params(schema, empty, document, error, limits);
      const DocumentPtr owner(document);
      return is_ok(status);
    }

    // Named tensor fields of a contract; host copies cannot choose a device.
    void field_map(Writer& out, ContractId id, bool host) {
      out.add(R"({"type":"object","additionalProperties":false,"properties":{)");
      const Layout* description = layout(id);
      if (description)
        for (std::size_t i = 0; i < description->count; ++i) {
          if (i) out.add(",");
          out.add(quoted(description->fields[i].name));
          out.add(":");
          out.add(host ? kHostTensorSchema : kTensorSchema);
        }
      out.add("}}");
    }

    // An unknown contract has no default size, so it must state view_bytes.
    void port_capacity_schema(Writer& out, const PortInfo& port) {
      out.add(quoted(port.name));
      out.add(
          R"(:{"type":"object","additionalProperties":false,"properties":{"view_bytes":{"type":"integer","minimum":)");
      const Layout* description = layout(port.contract);
      out.add(std::to_string(description ? description->bytes : 0));
      out.add(R"(,"maximum":1048576)");
      if (description) out.add(",\"default\":" + std::to_string(description->bytes));
      out.add(R"(},"tensors":)");
      field_map(out, port.contract, false);
      out.add("}");
      if (!description) out.add(R"(,"required":["view_bytes"])");
      out.add("}");
    }

    // A stage that derives its own capacities accepts only `inputs`; any other
    // stage with outputs needs `outputs` with every non-truth port.
    void capacity_schema(Writer& out, const StageInfo& info, bool derives) {
      out.add(R"({"type":"object","additionalProperties":false,"properties":{)");
      if (!derives) {
        out.add(R"("outputs":{"type":"object","additionalProperties":false,"properties":{)");
        for (std::int32_t i = 0; i < info.output_count; ++i) {
          if (i) out.add(",");
          port_capacity_schema(out, info.outputs[i]);
        }
        out.add("}");
        if (info.output_count) {
          out.add(R"(,"required":[)");
          bool first = true;
          for (std::int32_t i = 0; i < info.output_count; ++i) {
            // Truth capacity is required only when truth is enabled, which the
            // schema cannot express; the composer checks it at configuration.
            if (info.outputs[i].contract == kTruthRecordId) continue;
            if (!std::exchange(first, false)) out.add(",");
            out.add(quoted(info.outputs[i].name));
          }
          out.add("]");
        }
        out.add("},");
      }
      out.add(R"("inputs":{"type":"object","additionalProperties":false,"properties":{)");
      for (std::int32_t i = 0; i < info.input_count; ++i) {
        if (i) out.add(",");
        port_capacity_schema(out, info.inputs[i]);
      }
      out.add("}}");
      if (!derives) {
        out.add(R"(,"host_copies":{"type":"object","additionalProperties":false,"properties":{)");
        if (info.capabilities & kHostStage)
          for (std::int32_t i = 0; i < info.input_count; ++i) {
            if (i) out.add(",");
            out.add(quoted(info.inputs[i].name));
            out.add(":");
            field_map(out, info.inputs[i].contract, true);
          }
        out.add("}}");
      }
      out.add("}");
      if (!derives && info.output_count) out.add(R"(,"required":["outputs"])");
      out.add("}");
    }

    std::int32_t required_model_count(const ModelSlotInfo* slots, std::int32_t count) {
      std::int32_t required = 0;
      for (std::int32_t i = 0; i < count; ++i)
        if (!slots[i].optional && !slots[i].repeated) ++required;
      return required;
    }

    // The `models` mapping of a stage or model with these slots.
    void slots_schema(Writer& out, const ModelSlotInfo* slots, std::int32_t count) {
      out.add(R"({"type":"object","additionalProperties":false,"properties":{)");
      for (std::int32_t i = 0; i < count; ++i) {
        if (i) out.add(",");
        out.add(quoted(slots[i].name));
        // A repeated slot takes an ordered list of model names.
        out.add(slots[i].repeated ? R"(:{"type":"array","items":{"type":"string","pattern":)"
                                  : R"(:{"type":"string","pattern":)");
        out.add(quoted(kNamePattern));
        if (slots[i].repeated) out.add("}");
        out.add(R"(,"x-curf-interface":{"id":)");
        out.add(quoted(slots[i].interface_id));
        out.add(",\"major\":" + std::to_string(slots[i].interface_major));
        out.add(",\"minor\":" + std::to_string(slots[i].interface_minor));
        out.add(",\"capabilities\":" + std::to_string(slots[i].required_capabilities));
        out.add("}}");
      }
      out.add("}");
      if (required_model_count(slots, count)) {
        out.add(R"(,"required":[)");
        bool first = true;
        for (std::int32_t i = 0; i < count; ++i) {
          if (slots[i].optional || slots[i].repeated) continue;
          if (!first) out.add(",");
          first = false;
          out.add(quoted(slots[i].name));
        }
        out.add("]");
      }
      out.add("}");
    }

    void type_schema(Writer& out, const RegisteredType& type, const config::Limits& limits) {
      const ModelSlotInfo* slots = type.stage ? type.stage->info.models : type.model->models;
      const std::int32_t slot_count =
          type.stage ? type.stage->info.model_count : type.model->model_count;
      out.add(R"({"type":"object","additionalProperties":false,"required":["type")");
      if (!params_optional(*type.schema, limits)) out.add(R"(,"params")");
      if (required_model_count(slots, slot_count)) out.add(R"(,"models")");
      if (type.stage && !type.stage->derives_capacity && type.stage->info.output_count)
        out.add(R"(,"capacity")");
      out.add(R"(],"properties":{"type":{"const":)");
      out.add(quoted(type.name));
      out.add(R"(},"params":)");
      parameter_schema(out, *type.schema, limits);
      if (type.stage || slot_count) {
        out.add(R"(,"models":)");
        slots_schema(out, slots, slot_count);
      }
      if (type.stage) {
        out.add(
            R"(,"stream":{"type":"integer","minimum":0,"maximum":255,"default":0},"capacity":)");
        capacity_schema(out, type.stage->info, type.stage->derives_capacity);
      }
      out.add("}}");
    }

    void named_types(Writer& out,
                     const Registry& registry,
                     RegisteredKind kind,
                     const config::Limits& limits) {
      out.add(R"({"type":"object","propertyNames":{"pattern":)");
      out.add(quoted(kNamePattern));
      out.add(R"(},"maxProperties":256,)");
      if (kind == RegisteredKind::stage) out.add(R"("minProperties":1,)");
      out.add(R"("additionalProperties":)");
      std::vector<RegisteredType> types;
      for (std::size_t i = 0; i < registry.size(); ++i) {
        RegisteredType type{};
        checked(registry.at(i, type), "$");
        if (type.kind == kind) types.push_back(type);
      }
      if (types.empty())
        out.add("false");
      else {
        out.add(R"({"oneOf":[)");
        for (std::size_t i = 0; i < types.size(); ++i) {
          if (i) out.add(",");
          type_schema(out, types[i], limits);
        }
        out.add("]}");
      }
      out.add("}");
    }

    void execution_schema(Writer& out) {
      out.add(
          R"({"type":"object","additionalProperties":false,"required":["run_id","blocks","device_budget_bytes","pinned_budget_bytes","host_budget_bytes"],"properties":{"pacing":{"enum":["offline","real_time"],"default":"offline"},"blocks_in_flight":{"type":"integer","minimum":1,"maximum":64,"default":1},"host_queue_depth":{"type":"integer","minimum":1,"maximum":64,"default":2},"completed_queue_depth":{"type":"integer","minimum":1,"maximum":64},"host_memory_budget":{"type":"integer","minimum":1,"maximum":9223372036854775807},"release_offsets_ns":{"type":"array","minItems":1,"maxItems":65536,"items":{"type":"integer","minimum":0,"maximum":9223372036854775807}},"replay_rate_hz":{"type":"number","exclusiveMinimum":0},"inputs":{"type":"array","maxItems":4096,"uniqueItems":true,"items":)");
      out.add(kEndpointSchema);
      out.add(R"(},"memory_plan":{"type":"object","additionalProperties":false,"properties":{)");
      bool plan_first = true;
      for (const char* name :
           {"pulses_per_block", "maximum_windows", "efficiency_windows", "natural_unit_windows"}) {
        if (!std::exchange(plan_first, false)) out.add(",");
        const bool positive_count = std::string_view(name) == "maximum_windows" ||
                                    std::string_view(name) == "efficiency_windows";
        out.add(quoted(name) + R"(:{"type":"integer","minimum":)" + (positive_count ? "1" : "0") +
                R"(,"maximum":512})");
      }
      for (const char* name : {"latency_budget_ns",
                               "maximum_window_interval_ns",
                               "memory_budget_bytes",
                               "host_memory_budget_bytes",
                               "external_device_live_bytes",
                               "external_host_live_bytes",
                               "external_device_headroom_bytes",
                               "external_host_headroom_bytes",
                               "shared_dram_host_reservation_bytes"}) {
        out.add("," + quoted(name) + ":");
        out.add(kNonNegative);
      }
      out.add(
          R"(}},"truth_enabled":{"type":"boolean","default":true,"description":"Generate derived truth labels and output. False omits truth work and storage; physical geometry remains required."},"cuda_graphs":{"type":"boolean","default":false},"graph_cache_entries":{"type":"integer","minimum":1,"maximum":256,"default":16},"graph_max_nodes":{"type":"integer","minimum":1,"maximum":16384,"default":4096},"devices":{"const":[0],"default":[0]},"stream_capacity":{"type":"integer","minimum":1,"maximum":256,"default":1},"run_id":)");
      out.add(kNonNegative);
      for (const char* name : {"device_budget_bytes", "pinned_budget_bytes", "host_budget_bytes"}) {
        out.add("," + quoted(name) + ":");
        out.add(kNonNegative);
      }
      out.add(
          R"(,"work_limits":{"type":"object","additionalProperties":false,"default":{"max_carriers":0,"max_paths":0,"max_bytes":0},"properties":{)");
      bool first = true;
      for (const char* name : {"max_carriers", "max_paths", "max_bytes"}) {
        if (!std::exchange(first, false)) out.add(",");
        out.add(quoted(name) + ":");
        out.add(kNonNegative);
      }
      out.add(R"(}},"rng":{"type":"array","minItems":2,"maxItems":2,"default":[0,0],"items":)");
      out.add(R"({"oneOf":[)");
      out.add(kNonNegative);
      out.add(
          R"(,{"type":"string","minLength":18,"maxLength":18,"pattern":"^0x[0-9a-fA-F]{16}$"}]}},"outputs":{"type":"array","maxItems":4096,"uniqueItems":true,"items":)");
      out.add(kEndpointSchema);
      out.add(
          R"(},"blocks":{"type":"array","minItems":1,"maxItems":65536,"items":{"type":"object","additionalProperties":false,"required":["block_index","window_begin","window_count","epoch_gps_ns"],"properties":{)");
      first = true;
      for (const char* name :
           {"block_index", "window_begin", "scenario_id", "scene_version", "provenance_hash"}) {
        if (!std::exchange(first, false)) out.add(",");
        out.add(quoted(name) + ":");
        out.add(kNonNegative);
      }
      out.add("," + quoted("window_count") +
              R"(:{"type":"integer","minimum":0,"maximum":2147483647})");
      for (const char* name : {"receiver_id", "presence"})
        out.add("," + quoted(name) +
                R"(:{"type":"integer","minimum":0,"maximum":4294967295,"default":0})");
      out.add(
          R"(,"epoch_gps_ns":{"type":"integer","minimum":-9223372036854775808,"maximum":9223372036854775807}}}}}})");
    }
  }  // namespace

  ParamString composition_text(const CompositionText& text) noexcept {
    return {text.value.data(), text.value.size()};
  }

  void destroy_composition_text(CompositionText* text) noexcept { delete text; }

  Status composition_json_schema(const Registry& registry,
                                 CompositionText*& output,
                                 config::Error& error,
                                 const config::Limits& limits) noexcept {
    return guarded(error, [&] {
      if (!limits.max_output_bytes) reject("$", "schema output budget must be positive");
      Writer out(limits.max_output_bytes);
      out.add(
          R"({"$schema":"https://json-schema.org/draft/2020-12/schema","title":"cuRF schema-one pipeline","description":"Authored pipeline configuration. Named references, DAG rules and converted physical ranges require the same runtime SI validation.","type":"object","additionalProperties":false,"required":["curf","stages","execution"],"properties":{"curf":{"type":"object","additionalProperties":false,"required":["schema"],"properties":{"schema":{"const":1}}},"plugins":{"type":"array","maxItems":64,"items":{"type":"object","additionalProperties":false,"required":["path"],"properties":{"path":{"type":"string"},"sha256":{"type":"string","pattern":"^[0-9a-fA-F]{64}$"},"override":{"type":"boolean","default":false}}}},"models":)");
      named_types(out, registry, RegisteredKind::model, limits);
      out.add(R"(,"stages":)");
      named_types(out, registry, RegisteredKind::stage, limits);
      out.add(
          R"(,"flows":{"type":"array","maxItems":4096,"items":{"type":"array","minItems":2,"maxItems":2,"items":)");
      out.add(kEndpointSchema);
      out.add(R"(}},"execution":)");
      execution_schema(out);
      out.add("}}");
      std::unique_ptr<CompositionText> text = std::make_unique<CompositionText>();
      text->value = std::move(out.value);
      output = text.release();
    });
  }
}  // namespace curf
