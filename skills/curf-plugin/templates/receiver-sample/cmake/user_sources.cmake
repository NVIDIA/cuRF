# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# YOUR FILE: the effect's sources, shared by the plug-in build and the check tool
# build. Write this file whole. Paths are relative to the project root, or
# absolute. Add your own source files after src/model.cpp, the directories of
# your headers, and any library your code links. A library must be given by
# its absolute path: the plug-in loader does not search LD_LIBRARY_PATH.
set(PLUGIN_MODEL_SOURCES src/model.cpp)
set(PLUGIN_MODEL_INCLUDE_DIRECTORIES)
set(PLUGIN_MODEL_LINK_LIBRARIES)
