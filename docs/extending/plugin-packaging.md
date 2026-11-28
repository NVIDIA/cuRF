# Packaging and loading a plug-in

A plug-in is a Linux shared library, built against one installed SDK, that exports
two C functions: `curf_plugin_manifest` (its build identity) and
`curf_plugin_register` (which adds its stage and model types to the registry).
`curf-run` loads it with `--plugin`, checks the manifest against the SDK it was
built from, and registers its types. This page covers the CMake package, the entry
macro, the loader's checks and every loading option. The C++ classes are in
[stage-author-guide.md](stage-author-guide.md) and
[model-author-guide.md](model-author-guide.md).

## The installed SDK

| Path under `<install-prefix>` | Contents |
| --- | --- |
| `bin/curf-run` | The pipeline runner ([cli-reference.md](../cli-reference.md)). |
| `include/curf/` | Public headers: `core/`, `contracts/`, `config/`, `runtime/`, `scenario/`, `validation/`, and headers of the shipped libraries. |
| `lib/libcurf_*.so` | SDK libraries (`core`, `contracts`, `config`, `runtime`, ...). |
| `lib/curf/plugins/libcurf_*_plugin.so` | The shipped plug-ins, one per directory in `plugins/` that builds a plug-in. |
| `lib/cmake/cuRF/` | The CMake package: `cuRFConfig.cmake`, `cuRFConfigVersion.cmake`, `cuRFTargets.cmake`, `cuRFTargets-<config>.cmake`, `cuRFDependencies.cmake`, `cuRFPlugin.cmake`, `cuRFToolchain.cmake`, `cuRFPluginBuild.hpp.in` and the `cccl_probe/` directory used by the dependency check. |
| `lib/acceptance/`, `lib/curf/test-plugins/`, `lib/curf/test-bin/` | Libraries and programs used by the repository's own tests. A plug-in does not use them. |
| `share/curf/` | `LICENSE` and `NOTICE`; third-party notices under `share/curf/licenses/` (`backend/`, `dlpack/`); the docs (`docs/`, `README.md`), `skills/`, `build-info.json`, `contract-manifest.txt` and `dependencies.json`. |
| `share/licenses/cuRF/dsp/` | The DSP library's license files. |

The user documentation (`README.md` and `docs/`) is installed under `share/curf/`.
Maintainer design and validation records stay in the source repository.

## Toolchain

The package refuses any other toolchain at configure time:

| Requirement | Check |
| --- | --- |
| CMake 3.30 or newer | `curf_validate_cxx_toolchain` |
| GCC 13.x as C++ compiler and as the CUDA host compiler | `curf_validate_cxx_toolchain`, `curf_validate_cuda_toolchain` |
| nvcc 13.x, CUDA Toolkit 13.x | `curf_validate_cuda_toolchain`, `cuRFConfig.cmake` |
| C++20 and CUDA C++20 or newer | both functions |
| `_GLIBCXX_USE_CXX11_ABI=1`, 64-bit MatX indices (`MATX_INDEX_32_BIT` must be undefined) | `curf_validate_cxx_toolchain` |
| CCCL and MatX at exactly the versions the SDK was built with (3.3.4 and 1.1.0 in this release) | `find_dependency(... EXACT)` in `cuRFConfig.cmake` |
| MatX exports `MATX_DISABLE_CUB_CACHE` for qualified normalization capture | dependency header probe in `cuRFDependencies.cmake` |

CCCL and MatX are found through `CMAKE_PREFIX_PATH`: pass the directory that holds
them together with the SDK prefix, the same dependency prefix the SDK was
configured with.

## The CMake package

`examples/plugins/custom-cfar/CMakeLists.txt` is a complete plug-in project. Its
first plug-in, without the warning flags the file adds:

```cmake
cmake_minimum_required(VERSION 3.30)
project(cuRFCustomCfar LANGUAGES CXX CUDA)

find_package(cuRF 0.1 CONFIG REQUIRED COMPONENTS core contracts runtime)

curf_add_plugin(custom_cfar_plugin
  VERSION 0.1.0
  PLUGIN_NAME example.custom_cfar
  SOURCES src/cell_averaging_cfar.cu src/detection_gate.cu src/plugin.cpp)
target_include_directories(custom_cfar_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
```

### `find_package(cuRF ...)`

- **Version.** The package version is the SDK version (0.1.0 in this release) with
  `SameMinorVersion` compatibility: a request for `1.0` or `1.0.x` (x at most the
  installed patch) is satisfied.
- **Components.** Each component is an imported target `cuRF::<component>`:
  `core`, `strict_math`, `config`, `scenario`, `contracts`, `validation`, `runtime`,
  and the shipped libraries `radio`, `taper` and `simulation`. The `dsp` library is
  installed as a runtime `.so` for the shipped plug-ins but is not a component. A
  listed component that the package does not export makes `find_package` fail
  under `REQUIRED`.
- `find_package` also defines `curf_add_plugin`. The custom-cfar example links
  no shipped plug-in library; it uses only `cuRF::runtime` (which brings
  `contracts`, `config` and `core`).

### `curf_add_plugin`

```cmake
curf_add_plugin(<target>
  VERSION <major.minor.patch>
  [PLUGIN_NAME <name>]
  [INSTALL_DESTINATION <relative path>]
  SOURCES <files...>
  [LINK_LIBRARIES <targets...>])
```

| Argument | Rule |
| --- | --- |
| `<target>` | A new CMake target name matching `[A-Za-z_][A-Za-z0-9_.+-]*`. |
| `VERSION` | Required, numeric `major.minor.patch`. Written into the manifest. |
| `PLUGIN_NAME` | The manifest name, characters `A-Z a-z 0-9 _ . + -`. Defaults to the target name. It names the library in messages; it is not a type-name prefix. |
| `INSTALL_DESTINATION` | Relative install path. Default `lib/curf/plugins` (the SDK's library directory plus `curf/plugins`). Absolute paths, `..` components and the characters `;`, `$` and `\` are refused. |
| `SOURCES` | Required. `.cu` files need `project(... LANGUAGES CXX CUDA)`. |
| `LINK_LIBRARIES` | Extra private link libraries. `CUDA::cudart_static` is refused: the SDK uses the shared CUDA runtime, so one process has one CUDA runtime state. |

What it does:

- Builds a `SHARED` library linked to `cuRF::runtime` and `CUDA::cudart`, with
  C++20 and CUDA C++20, position-independent code and hidden symbol visibility.
- Compiles CUDA code for exactly the SDK's CUDA architectures
  (`cuRF_SDK_CUDA_ARCHITECTURES`, the architectures the SDK was configured
  with, for example `90`). Do not set `CUDA_ARCHITECTURES` on the target
  yourself.
- Generates `curf_plugin_build.hpp` in
  `<build>/curf-plugin/<target>/` and adds that directory to the target's
  include path. The header carries the SDK version, configuration ID, source
  revision, toolchain versions and architectures, and defines
  `CURF_DEFINE_PLUGIN`.
- Sets the installed library's `RUNPATH` to the SDK's absolute library directory,
  which the loader requires for SDK dependencies.
- Installs the library to `<CMAKE_INSTALL_PREFIX>/<INSTALL_DESTINATION>`.

#### Generated build header and target properties

`<build>/curf-plugin/<target>/curf_plugin_build.hpp` is generated from
`<install-prefix>/lib/cmake/cuRF/cuRFPluginBuild.hpp.in` when the project
is configured. Besides `CURF_DEFINE_PLUGIN` it defines these string macros
(the two integer macros are noted); "SDK" values come from the installed
package, "consumer" values from the plug-in project's own toolchain:

| Macro | Value | In the manifest |
| --- | --- | --- |
| `CURF_PLUGIN_NAME` | `PLUGIN_NAME` | yes |
| `CURF_PLUGIN_VERSION` | `VERSION` | yes |
| `CURF_PLUGIN_CONFIG_ID` | Plug-in build ID: SHA-256 of the SDK configuration ID, plug-in name and version, consumer C++ compiler ID and version, consumer CUDA Toolkit version and consumer nvcc version | yes (build ID) |
| `CURF_PLUGIN_SDK_VERSION` | SDK version | yes |
| `CURF_PLUGIN_SDK_CONFIG_ID` | SDK configuration ID | yes |
| `CURF_PLUGIN_SDK_REVISION` | SDK source revision | yes |
| `CURF_PLUGIN_CUDA_VERSION` | Consumer CUDA Toolkit version | yes |
| `CURF_PLUGIN_SDK_CUDA_VERSION` | CUDA Toolkit version the SDK was built with | no |
| `CURF_PLUGIN_CUDA_COMPILER_VERSION` | Consumer nvcc version, or `none` when the project does not enable CUDA | no |
| `CURF_PLUGIN_CUDA_ARCHITECTURES` | SDK architecture list | yes |
| `CURF_PLUGIN_MATX_VERSION`, `CURF_PLUGIN_CCCL_VERSION` | SDK MatX and CCCL versions | yes |
| `CURF_PLUGIN_COMPILER_ID`, `CURF_PLUGIN_COMPILER_VERSION` | Consumer C++ compiler (`CMAKE_CXX_COMPILER_ID`, full `CMAKE_CXX_COMPILER_VERSION`), not the CUDA host compiler | yes |
| `CURF_PLUGIN_MATX_INDEX_BITS` | integer `64` | yes |
| `CURF_PLUGIN_LIBSTDCXX_ABI` | integer `1` | yes |

The manifest also records `CUDART_VERSION` from the CUDA headers the plug-in
compiles against (checked as the CUDA runtime major) and the plug-in ABI
`CURF_PLUGIN_ABI_MAJOR`.`CURF_PLUGIN_ABI_MINOR` (2.0,
`<curf/simulator/runtime/plugin.hpp>`). For the shipped simulation plug-in of this
build the header holds `CURF_PLUGIN_SDK_VERSION "0.1.0"`,
`CURF_PLUGIN_CUDA_VERSION "13.0.88"`, `CURF_PLUGIN_CUDA_ARCHITECTURES "90"`
and `CURF_PLUGIN_COMPILER_VERSION "13.3.0"`.

Target properties set by `curf_add_plugin`:

| Property | Value |
| --- | --- |
| `CURF_PLUGIN_METADATA_HEADER` | Absolute path of the generated header. |
| `CURF_PLUGIN_CONFIG_ID` | The plug-in build ID above. |
| `INSTALL_RPATH` | `$<TARGET_FILE_DIR:cuRF::runtime>`: the installed SDK's absolute library directory (for an in-tree plug-in of the SDK build, `<CMAKE_INSTALL_PREFIX>/lib`). |

The link adds `--build-id=sha1`, so the library carries a GNU build ID. Before
generating the header, `curf_add_plugin` runs the C++ toolchain checks and,
when the project enables CUDA, the CUDA checks, including a CUDA compile probe
that fails unless the host compiler nvcc actually uses is GCC 13.x
([build-reference.md](../build-reference.md#compiler-and-flag-checks)).
Without CUDA enabled, a `.cu` source is refused ("CUDA sources require
project(... LANGUAGES CXX CUDA)").

The `RUNPATH` is an absolute path fixed when the plug-in is configured. The
loader uses it only for linked libraries the process has not already loaded
([What the loader checks](#what-the-loader-checks)).

One project may define several plug-ins. The custom-cfar project builds a second
library from the same detector source under the shipped stage name, for loading
as an override:

```cmake
curf_add_plugin(custom_cfar_override_plugin
  VERSION 0.1.0
  PLUGIN_NAME example.custom_cfar_override
  SOURCES src/cell_averaging_cfar.cu src/plugin.cpp)
target_include_directories(custom_cfar_override_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(custom_cfar_override_plugin PRIVATE
  CUSTOM_CFAR_DETECTOR_ONLY=1 "CUSTOM_CFAR_STAGE_NAME=\"curf.dsp_cfar.cfar\"")
```

## The entry macro

Include the generated header in exactly one source file and pass the
registration function to `CURF_DEFINE_PLUGIN`:

```cpp
#include "curf_plugin_build.hpp"

namespace example::custom_cfar {
  curf::Status register_types(curf::Registry& registry) noexcept { ... }
}

CURF_DEFINE_PLUGIN(example::custom_cfar::register_types)
```

The registration function has the signature
`curf::Status(curf::Registry&) noexcept`. The macro defines:

- `curf_plugin_manifest()`, returning a static `curf_plugin_manifest`
  filled from the generated header (plug-in ABI 2.0, name, version, SDK version,
  SDK configuration ID, SDK source revision, plug-in build ID, CUDA toolkit and
  runtime versions, MatX and CCCL versions, compiler, libstdc++ ABI, MatX index
  width, CUDA architectures);
- `curf_plugin_register(registry, host)`, which calls the registration
  function and returns 0 on success.

`CURF_DEFINE_PLUGIN` exists only in the generated header, not in
`curf/simulator/runtime/plugin.hpp`. The target builds with hidden visibility, so the
plug-in's own functions are not exported; the two entry points are. Inline
functions from SDK and standard headers can still appear as weak dynamic symbols
(`nm -D` on the custom-cfar plug-in lists the `IStage` constructors, for example).
The loader looks up only the two entry points and requires both to be defined in
the plug-in library itself.

## Build

From `<repo>`, with `<deps-prefix>` the directory holding CCCL and MatX and
`<plugin-prefix>` an absolute path (`--plugin` accepts an absolute path, or a
bare file name searched in `--plugin-dir` and `CURF_PLUGIN_PATH`; a
relative path is refused):

```bash
cmake -S examples/plugins/custom-cfar -B <build> -G Ninja \
  -DCMAKE_PREFIX_PATH="<deps-prefix>;<install-prefix>" \
  -DCMAKE_INSTALL_PREFIX=<plugin-prefix>
cmake --build <build>
cmake --install <build>
```

This installs `<plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so` and
`<plugin-prefix>/lib/curf/plugins/libcustom_cfar_override_plugin.so`. The same
three commands with `-DCMAKE_BUILD_TYPE=Release` build
`examples/plugins/radar-effects` into
`<plugin-prefix>/lib/curf/plugins/libradar_effects_plugin.so`.

Rebuild every plug-in after the SDK is rebuilt and reinstalled: the loader
requires the exact SDK configuration ID, which includes the SDK's source revision.

## What the loader checks

```mermaid
flowchart TD
    A["--plugin PATH or plugins: entry"] --> B{"absolute path?"}
    B -- "basename" --> C["search CURF_PLUGIN_PATH (with --plugin-env-path), then --plugin-dir"]
    B -- "yes" --> D["open each path component: no symlink, no world-writable directory"]
    C --> D
    D --> E["regular file, owned by the current user, not world-writable"]
    E --> F["copy into a sealed in-memory snapshot, SHA-256 of the copy"]
    F --> G{"--plugin-sha256 given?"}
    G -- "yes" --> H["hash must match"]
    G -- "no" --> I["check private dependencies"]
    H --> I
    I --> J["dlopen the snapshot (static initializers run)"]
    J --> K["read the manifest, compare with the SDK"]
    K --> L["call curf_plugin_register as one transaction"]
```

The loader opens the snapshot, not the file, so the bytes that run are the bytes
that were hashed. A loaded plug-in is never unloaded. Plug-ins are trusted native
code: their static initializers run when the library is opened, before the
manifest check, and the checks are compatibility checks, not a sandbox. A SHA-256
pin verifies the bytes, not who published them.

Manifest checks, in order, against the SDK the running `curf-run` was built
from: structure size, reserved fields, string termination, plug-in ABI major
(equal) and minor (not newer), feature
flags (none are supported), SDK version, SDK configuration ID, SDK source
revision, plug-in build ID format, plug-in version format, CUDA toolkit major,
CUDA runtime major, MatX version, CCCL version, compiler family, compiler major,
libstdc++ ABI, MatX index width, CUDA architectures (the plug-in must contain
every SDK architecture and code kind) and plug-in name characters. The first
mismatch stops the load.

Registration runs as one transaction: if the function returns a failure or any
`add_stage` / `add_model` fails, every type of that plug-in is removed again. A
type name that is already registered is refused unless the plug-in was loaded as
an override.

Private dependencies of the plug-in (other shared libraries it links) must be
already loaded by the process, be named by an absolute path, or be found in an
absolute `RUNPATH`. `$ORIGIN` and relative `RUNPATH` entries are not supported,
because the library is opened from an in-memory copy. `LD_LIBRARY_PATH` is not
consulted for them.

Limits: 64 plug-ins per run (`LoaderOptions::maximum_libraries`), 128 per process,
256 MiB per file.

## Loading

| Option | Meaning |
| --- | --- |
| `--plugin PATH` | Load one plug-in. `PATH` is absolute, or a bare file name searched in the directories below. Repeatable; plug-ins load in the order given. |
| `--plugin-sha256 HEX` | Applies to the preceding `--plugin`: the SHA-256 of the file (64 hex digits) must match the loaded bytes. |
| `--plugin-override` | Applies to the preceding `--plugin`: its types may replace types already registered. |
| `--plugin-dir DIRECTORY` | One absolute directory in which bare `--plugin` names are searched. |
| `--plugin-env-path` | Also search the absolute directories in `CURF_PLUGIN_PATH` (colon-separated, at most 64), before `--plugin-dir`. |

A pipeline config can list plug-ins too; they load after the command-line ones:

```yaml
plugins:
  - {path: /absolute/path/libcustom_cfar_override_plugin.so, override: true}
```

Each entry takes `path` (required), `sha256` and `override` (default `false`), at
most 64 entries. The paths follow the same rules as `--plugin`, so a config
committed to a repository cannot carry a portable plug-in list; pass plug-ins on
the command line, or generate the config.

`--list` and `--describe TYPE` see only the plug-ins given on the command line.
Without any, `--list` prints `[]`.

Commands, run from `<repo>`:

```bash
# absolute path
<install-prefix>/bin/curf-run --list \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so

# pinned hash
<install-prefix>/bin/curf-run --list \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so \
  --plugin-sha256 "$(sha256sum <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so | cut -d' ' -f1)"

# basename in a directory
<install-prefix>/bin/curf-run --list \
  --plugin-dir <plugin-prefix>/lib/curf/plugins --plugin libcustom_cfar_plugin.so

# basename on CURF_PLUGIN_PATH
CURF_PLUGIN_PATH=<plugin-prefix>/lib/curf/plugins \
  <install-prefix>/bin/curf-run --list --plugin-env-path --plugin libcustom_cfar_plugin.so

# config entry given with --set, loaded as an override after the shipped CFAR plug-in
<install-prefix>/bin/curf-run examples/plugins/custom-cfar/config/baseline.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --set "plugins=[{path: <plugin-prefix>/lib/curf/plugins/libcustom_cfar_override_plugin.so, override: true}]"
```

Each of these prints the plug-in's types (or `{"valid":true}`). `<plugin-prefix>`
must be absolute in all of them.

## Errors

A load failure prints `$.plugins: <message>` for a command-line plug-in and
`$.plugins[<i>]: <message>` for a config entry, and `curf-run` exits with
status 1.

| Message | Cause and fix |
| --- | --- |
| `relative plug-in paths are unsupported; supply a basename or absolute path` | `PATH` contains a `/` but does not start with one. Pass an absolute path, or a bare name with `--plugin-dir`. |
| `explicit plug-in path must be an absolute file path without dot components` | The absolute path contains `.` or `..` components. |
| `plug-in basename was not found in an explicitly authorized search directory` | A bare name without `--plugin-dir` or `--plugin-env-path`, or not present in those directories. The current directory is never searched. |
| `installed plug-in directory must be absolute without dot components` | `--plugin-dir` is relative. |
| `CURF_PLUGIN_PATH contains an empty, relative or dot directory` | Fix the variable; every entry must be absolute. |
| `open source component; symlinks are not permitted: Too many levels of symbolic links` | A component of the path is a symbolic link. Use the real path. |
| `plug-in path does not exist: <path>` | The file or a directory on the path does not exist. |
| `source directory is world-writable` / `plug-in file is world-writable` | Remove world write permission from the file and every directory on its path. |
| `plug-in file belongs to another user` | The file must be owned by the user running `curf-run`. |
| `SHA-256 pin must have exactly 64 hexadecimal digits` | Malformed `--plugin-sha256` or `sha256:` value. |
| `SHA-256 pin differs from the sealed loaded-byte snapshot` | The file is not the one that was pinned. |
| `SDK configuration build ID differs` | The plug-in was built against a different SDK build (another commit, toolchain, architecture list or dependency versions). Rebuild it against this SDK. |
| `SDK version differs`, `SDK source revision differs` | Same: rebuild against the SDK that runs it. |
| `plug-in ABI major differs`, `plug-in needs a newer ABI minor` | The plug-in was built against an SDK with a different plug-in ABI. Rebuild. |
| `plug-in has unsupported feature flags` | The manifest sets a feature this SDK does not support. `CURF_DEFINE_PLUGIN` sets none. |
| `CUDA toolkit major differs ...`, `CUDA runtime major differs`, `MatX version differs`, `CCCL version differs`, `compiler family differs`, `compiler major differs ...`, `libstdc++ ABI differs`, `MatX index width differs` | The plug-in's toolchain differs from the SDK's. Use the toolchain listed in [Toolchain](#toolchain). |
| `plug-in lacks a required SDK CUDA architecture` | The plug-in's architecture list does not cover the SDK's; build with `curf_add_plugin`, which uses the SDK's list. |
| `plug-in manifest entry point is missing`, `plug-in registration entry point is missing` | `CURF_DEFINE_PLUGIN` is not used in the library. |
| `unresolved private dependency uses relative or $ORIGIN RUNPATH; ...`, `unresolved bare private dependency has no existing absolute RUNPATH candidate; ...` | A linked library cannot be found by the sealed loader. Give it an absolute `RUNPATH`, link it by absolute path, or load it first. |
| `dlopen sealed snapshot; private dependencies need an absolute RUNPATH or prior loading: ...` | The dynamic loader failed; the text after the colon is its own message. |
| `registration rolled back: registered type name already exists; override was not authorized` | A type of this plug-in is already registered: the plug-in was loaded twice, two plug-ins register the same name, or an override plug-in was loaded without `--plugin-override` / `override: true`, or before the plug-in it overrides. |
| `registration rolled back: registration repeats a type name` | The plug-in registers one name twice. |
| `registration rolled back: registry name has invalid characters` | A type name uses characters outside `A-Z a-z 0-9 _ . : -`. |
| `registration rolled back: plug-in registration callback returned failure` | The registration function returned a failure without a failing `add_*` call. |

Errors after loading (composition and run) are in
[stage-author-guide.md](stage-author-guide.md) and
[model-author-guide.md](model-author-guide.md). One that a plug-in author meets
first:

- `$.stages.<name>.type: registered type was not found` (exit status 2): the
  config names a type whose plug-in was not loaded.

The DSP integration upgrades MatX from 1.0.0 to 1.1.0 and changes the SDK index
width from 32 to 64 bits. Rebuild all native models and stage plug-ins against the
new SDK and dependency prefix; old binaries are not compatible. The loader build
identity includes this change. Native view admission limits remain unchanged.
