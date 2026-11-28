// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// MechanismList: names are kept once in first-seen order; an empty, too long or 17th name, and
// a merge of an incomplete list, clear `complete` instead of being stored.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/simulation/data.hpp>
#include <string>

namespace {
  void check(bool condition, const char* message) {
    if (!condition) {
      std::fprintf(stderr, "%s\n", message);
      std::exit(1);
    }
  }
}  // namespace

int main() {
  using curf::MechanismList;
  MechanismList list;
  curf::add_mechanism(list, "curf.simulation.scattering.points");
  curf::add_mechanism(list, "curf.sea_clutter.ocean");
  curf::add_mechanism(list, "curf.simulation.scattering.points");
  check(list.count == 2 && list.complete, "a repeated name is kept once");
  check(std::strcmp(list.type_names[0], "curf.simulation.scattering.points") == 0 &&
            std::strcmp(list.type_names[1], "curf.sea_clutter.ocean") == 0,
        "names keep their first-seen order");
  // A prefix of a stored name is a different name.
  curf::add_mechanism(list, "curf.sea_clutter");
  check(list.count == 3 && list.complete, "a prefix is a name of its own");

  MechanismList empty;
  curf::add_mechanism(empty, "");
  check(empty.count == 0 && !empty.complete, "an empty name clears complete");
  MechanismList absent;
  curf::add_mechanism(absent, nullptr);
  check(absent.count == 0 && !absent.complete, "a null name clears complete");

  MechanismList long_name;
  const std::string longest(MechanismList::kMaxName - 1, 'a');
  curf::add_mechanism(long_name, longest.c_str());
  check(long_name.count == 1 && long_name.complete, "a name of kMaxName - 1 bytes fits");
  const std::string too_long(MechanismList::kMaxName, 'b');
  curf::add_mechanism(long_name, too_long.c_str());
  check(long_name.count == 1 && !long_name.complete, "a name of kMaxName bytes clears complete");

  MechanismList full;
  for (std::size_t i = 0; i < MechanismList::kMaxCount; ++i)
    curf::add_mechanism(full, ("m" + std::to_string(i)).c_str());
  check(full.count == MechanismList::kMaxCount && full.complete, "kMaxCount names fit");
  curf::add_mechanism(full, "m0");
  check(full.complete, "a repeat in a full list is not an overflow");
  curf::add_mechanism(full, "one more");
  check(full.count == MechanismList::kMaxCount && !full.complete, "a 17th name clears complete");

  MechanismList merged;
  curf::add_mechanism(merged, "curf.sea_clutter.ocean");
  curf::merge_mechanisms(merged, list);
  check(merged.count == 3 && merged.complete &&
            std::strcmp(merged.type_names[1], "curf.simulation.scattering.points") == 0,
        "a merge adds the new names after the old ones");
  curf::merge_mechanisms(merged, empty);
  check(merged.count == 3 && !merged.complete, "merging an incomplete list clears complete");
  std::printf("mechanism list: order, repeats, overflow and merge as documented\n");
  return 0;
}
