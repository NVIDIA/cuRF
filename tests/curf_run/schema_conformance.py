# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check shipped pipeline configs against the schema from curf-run --json-schema.

Usage: schema_conformance.py SDK_PREFIX REPOSITORY_ROOT EXAMPLE_PLUGIN_DIR WORK_DIR

Every pipeline config and every expanded scenario under examples/ must satisfy
the schema's requirements for each stage and model entry: the required keys
(`params`, `models`, `capacity`), the `capacity` and `models` mappings in full,
and the required keys of `params`. A stage that derives its own capacities must
accept no authored `capacity.outputs`. EXAMPLE_PLUGIN_DIR holds the custom-cfar
example plug-in that its configs need.

The validator covers the JSON Schema keywords these parts of the schema use.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

# Keywords that only annotate.
ANNOTATIONS = {"default", "description", "title", "x-curf-interface", "examples"}


def check(schema, value, path, errors):
    """Append to `errors` each violation of `schema` by `value` at `path`."""
    if schema is True:
        return
    if schema is False:
        errors.append(f"{path}: not allowed")
        return
    for key in schema:
        if key not in ANNOTATIONS and key not in VALIDATORS:
            errors.append(f"{path}: schema keyword {key} is not supported by this check")
    for key, rule in schema.items():
        if key in VALIDATORS:
            VALIDATORS[key](schema, rule, value, path, errors)


def check_type(_schema, rule, value, path, errors):
    """Check the `type` keyword."""
    kinds = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "null": value is None,
    }
    if not any(kinds[kind] for kind in ([rule] if isinstance(rule, str) else rule)):
        errors.append(f"{path}: expected {rule}")


def check_properties(schema, rule, value, path, errors):
    """Check `properties`, and `additionalProperties` for unlisted names."""
    if not isinstance(value, dict):
        return
    for name, item in value.items():
        if name in rule:
            check(rule[name], item, f"{path}.{name}", errors)
        elif "additionalProperties" in schema:
            check(schema["additionalProperties"], item, f"{path}.{name}", errors)


def check_additional(schema, rule, value, path, errors):
    """Check `additionalProperties` of a schema without `properties`."""
    if isinstance(value, dict) and "properties" not in schema:
        for name, item in value.items():
            check(rule, item, f"{path}.{name}", errors)


def check_required(_schema, rule, value, path, errors):
    """Check that each `required` name is present."""
    if isinstance(value, dict):
        for name in rule:
            if name not in value:
                errors.append(f"{path}.{name}: required")


def check_items(_schema, rule, value, path, errors):
    """Check each list item against `items`."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            check(rule, item, f"{path}[{index}]", errors)


def check_one_of(_schema, rule, value, path, errors):
    """Check that exactly one `oneOf` choice matches."""
    matches = 0
    for option in rule:
        found = []
        check(option, value, path, found)
        matches += not found
    if matches != 1:
        errors.append(f"{path}: matches {matches} of the oneOf choices")


def bound(test, text):
    """Return a validator of a numeric bound keyword."""

    def validate(_schema, rule, value, path, errors):
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not test(value, rule)
        ):
            errors.append(f"{path}: {value} {text} {rule}")

    return validate


def size(test, text):
    """Return a validator of a size bound keyword."""

    def validate(_schema, rule, value, path, errors):
        if isinstance(value, (list, dict, str)) and not test(len(value), rule):
            errors.append(f"{path}: size {len(value)} {text} {rule}")

    return validate


def check_pattern(_schema, rule, value, path, errors):
    """Check a string against `pattern`."""
    if isinstance(value, str) and not re.search(rule, value):
        errors.append(f"{path}: {value!r} does not match {rule}")


def check_const(_schema, rule, value, path, errors):
    """Check the `const` keyword."""
    if value != rule:
        errors.append(f"{path}: expected {rule!r}")


def check_enum(_schema, rule, value, path, errors):
    """Check the `enum` keyword."""
    if value not in rule:
        errors.append(f"{path}: {value!r} is not one of {rule}")


def check_unique(_schema, rule, value, path, errors):
    """Check `uniqueItems`."""
    if rule and isinstance(value, list) and len({repr(item) for item in value}) != len(value):
        errors.append(f"{path}: items are not unique")


def check_property_names(_schema, rule, value, path, errors):
    """Check each mapping key against `propertyNames`."""
    if isinstance(value, dict):
        for name in value:
            check(rule, name, f"{path}.{name}", errors)


VALIDATORS = {
    "type": check_type,
    "properties": check_properties,
    "additionalProperties": check_additional,
    "required": check_required,
    "items": check_items,
    "oneOf": check_one_of,
    "minimum": bound(lambda value, limit: value >= limit, "is below"),
    "maximum": bound(lambda value, limit: value <= limit, "is above"),
    "exclusiveMinimum": bound(lambda value, limit: value > limit, "is not above"),
    "exclusiveMaximum": bound(lambda value, limit: value < limit, "is not below"),
    "minItems": size(lambda count, limit: count >= limit, "is below"),
    "maxItems": size(lambda count, limit: count <= limit, "is above"),
    "minProperties": size(lambda count, limit: count >= limit, "is below"),
    "maxProperties": size(lambda count, limit: count <= limit, "is above"),
    "minLength": size(lambda count, limit: count >= limit, "is below"),
    "maxLength": size(lambda count, limit: count <= limit, "is above"),
    "pattern": check_pattern,
    "const": check_const,
    "enum": check_enum,
    "uniqueItems": check_unique,
    "propertyNames": check_property_names,
}


def type_schemas(schema, section):
    """Map each registered type name to its entry schema under `section`."""
    choices = schema["properties"][section]["additionalProperties"]["oneOf"]
    return {choice["properties"]["type"]["const"]: choice for choice in choices}


def entry_errors(entry_schema, entry, path):
    """Errors of one stage or model entry, limited to the checked parts."""
    errors = []
    check_required(None, entry_schema["required"], entry, path, errors)
    properties = entry_schema["properties"]
    for name in ("capacity", "models"):
        if name in entry:
            check(properties[name], entry[name], f"{path}.{name}", errors)
    params = properties["params"]
    if "required" in params:
        check_required(
            None, params["required"], entry.get("params") or {}, f"{path}.params", errors
        )
    return errors


def config_errors(schemas, config, origin):
    """Errors of every stage and model entry of one pipeline config."""
    errors = []
    for section in ("stages", "models"):
        for name, entry in (config.get(section) or {}).items():
            path = f"{origin}: $.{section}.{name}"
            entry_schema = schemas[section].get(entry.get("type"))
            if entry_schema is None:
                errors.append(f"{path}.type: {entry.get('type')} is not registered")
                continue
            errors += entry_errors(entry_schema, entry, path)
    return errors


def main(sdk, root, example_plugins, work):
    """Check every shipped config; return the exit status."""
    sdk, root, work = Path(sdk), Path(root), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    runner = str(sdk / "bin" / "curf-run")
    plugins = sorted((sdk / "lib" / "curf" / "plugins").glob("*.so"))
    plugins.append(Path(example_plugins) / "libcustom_cfar_plugin.so")
    arguments = [item for plugin in plugins for item in ("--plugin", str(plugin))]
    done = subprocess.run([runner, "--json-schema", *arguments], capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"--json-schema failed ({done.returncode}):\n{done.stderr}")
    schema = json.loads(done.stdout)
    schemas = {section: type_schemas(schema, section) for section in ("stages", "models")}

    configs = []
    for file in sorted((root / "examples").rglob("*.yaml")):
        if "data" in file.relative_to(root).parts:
            continue
        document = yaml.safe_load(file.read_text())
        header = document.get("curf") if isinstance(document, dict) else None
        if not isinstance(header, dict):
            continue
        origin = str(file.relative_to(root))
        if header.get("schema") == 1:
            configs.append((origin, document))
        elif header.get("scenario") == 1:
            expanded = work / (file.stem + ".expanded.yaml")
            done = subprocess.run(
                [runner, str(file), "--expand", str(expanded)],
                capture_output=True,
                text=True,
                cwd=root,
            )
            if done.returncode != 0:
                sys.exit(f"{origin}: --expand failed ({done.returncode}):\n{done.stderr}")
            configs.append((origin + " (expanded)", yaml.safe_load(expanded.read_text())))
    if len(configs) < 30:
        sys.exit(f"found only {len(configs)} shipped configs under {root / 'examples'}")

    errors = []
    for origin, config in configs:
        errors += config_errors(schemas, config, origin)

    # A deriving stage needs no capacity and accepts only capacity.inputs; a
    # stage that does not derive (the probe) is offered outputs and host copies.
    deriving = schemas["stages"]["curf.simulation.stage.synthesize"]

    def capacity_errors(capacity):
        found = []
        check(deriving["properties"]["capacity"], capacity, "synthesize.capacity", found)
        return found

    for capacity in ({"outputs": {"signal": {}}}, {"host_copies": {}}):
        if not capacity_errors(capacity):
            errors.append(f"the schema accepts {capacity} on curf.simulation.stage.synthesize")
    if "capacity" in deriving["required"]:
        errors.append("the schema requires capacity on curf.simulation.stage.synthesize")
    if capacity_errors({"inputs": {"pulse": {}}}):
        errors.append("the schema refuses capacity.inputs on curf.simulation.stage.synthesize")
    authoring = schemas["stages"]["curf.ocean_surface.probe"]["properties"]["capacity"]
    if set(authoring["properties"]) != {"outputs", "inputs", "host_copies"}:
        errors.append(
            "the schema does not offer outputs, inputs and host_copies on curf.ocean_surface.probe"
        )

    for error in errors:
        print(error)
    if errors:
        return 1
    print(f"{len(configs)} configs satisfy the schema")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
