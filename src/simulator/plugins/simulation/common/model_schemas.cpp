// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Configuration schemas for the simulation models, indexed by model kind.
 *
 * The schemas check types, fields, ranges and tagged-union branches; checks
 * that span several fields (chip laws, interval ordering, domain-specific
 * receiver rules) live in the model constructors. List bounds follow the int32
 * count and index representation; runtime budgets limit actual storage.
 */
#include "common/models.hpp"
#include "radio/antenna.hpp"

namespace curf::scene::detail {
  namespace {
    // Real value with an inclusive lower bound. Cross-field rules are constructor
    // checks.
    constexpr ParamSchema real_schema(double minimum,
                                      const char* documentation,
                                      ParamDimension dimension = ParamDimension::none) {
      ParamSchema schema{};
      schema.type = ParamType::real;
      schema.dimension = dimension;
      schema.description = param_string(documentation);
      schema.has_minimum = true;
      schema.minimum = real_value(minimum);
      return schema;
    }

    constexpr ParamSchema bounded_real_schema(double minimum,
                                              double maximum,
                                              const char* documentation,
                                              ParamDimension dimension = ParamDimension::none) {
      ParamSchema schema = real_schema(minimum, documentation, dimension);
      schema.has_maximum = true;
      schema.maximum = real_value(maximum);
      return schema;
    }

    // Real value greater than zero.
    constexpr ParamSchema positive_real_schema(const char* documentation,
                                               ParamDimension dimension = ParamDimension::none) {
      ParamSchema schema = real_schema(0.0, documentation, dimension);
      schema.exclusive_minimum = true;
      return schema;
    }

    constexpr ParamSchema bounded_positive_real_schema(
        double maximum,
        const char* documentation,
        ParamDimension dimension = ParamDimension::none) {
      ParamSchema schema = bounded_real_schema(0.0, maximum, documentation, dimension);
      schema.exclusive_minimum = true;
      return schema;
    }

    // Shared scalar, vector and identifier schemas.
    constexpr ParamSchema kPositiveId = integer_schema(
        1,
        std::numeric_limits<std::int64_t>::max(),
        "Positive source, entity or collection identifier; preserve its exact integer value.");
    constexpr ParamSchema kId = integer_schema(
        0,
        std::numeric_limits<std::int64_t>::max(),
        "Nonnegative identifier or zero-based window index in the containing field's namespace.");
    constexpr ParamSchema kEpoch =
        integer_schema(std::numeric_limits<std::int64_t>::min(),
                       std::numeric_limits<std::int64_t>::max(),
                       "Absolute GPS reference epoch in signed 64-bit nanoseconds.");
    constexpr ParamSchema kU32 =
        integer_schema(0,
                       0xffffffffLL,
                       "Unsigned 32-bit transmitter, receiver or phase-reference identifier.");
    constexpr ParamSchema kScalar{
        .type = ParamType::real,
        .description =
            param_string("Dimensionless real component of a quaternion or complex coefficient.")};
    // Receiver and loss quantities, one schema per key.
    constexpr ParamSchema
        kTemperature = real_schema(0, "Physical temperature in kelvin; at least 0 (default 290)."),
        kNoiseFactor = real_schema(1,
                                   "Receiver noise factor F as a linear ratio; at least 1 "
                                   "(default 1).",
                                   ParamDimension::power_gain),
        kSystemLoss = real_schema(1,
                                  "Receiver system loss L as a linear power ratio, at least 1 "
                                  "(default 1); the signal is scaled by 1/sqrt(L).",
                                  ParamDimension::power_gain),
        kTxLoss = real_schema(1,
                              "Transmit-side linear power-loss ratio, at least 1 (default 1).",
                              ParamDimension::power_gain),
        kOneWayPowerLoss = real_schema(1,
                                       "Constant one-way atmospheric power-loss ratio, linear, at "
                                       "least 1, applied on each leg: an echo's power is divided "
                                       "by its square (amplitudes by 1/one_way_power_loss).",
                                       ParamDimension::power_gain),
        kComplexRms = real_schema(0,
                                  "RMS of the complete complex input-referred sample in sqrt(W); "
                                  "at least 0.");
    constexpr ParamSchema kTime{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string(
            "Signed time offset in seconds relative to the declared epoch or waveform origin.")};
    constexpr ParamSchema kLength{.type = ParamType::real,
                                  .dimension = ParamDimension::length,
                                  .description = param_string("Scene-frame coordinate in meters.")};
    constexpr ParamSchema kSpeed{
        .type = ParamType::real,
        .dimension = ParamDimension::speed,
        .description = param_string("Scene-frame velocity component in meters per second.")};
    constexpr ParamSchema kPeakPower =
                              bounded_real_schema(0,
                                                  std::numeric_limits<float>::max(),
                                                  "Transmitter peak power in watts, 0 to the "
                                                  "largest single-precision value.",
                                                  ParamDimension::power),
                          kGain = real_schema(0,
                                              "Linear antenna power-gain ratio, at least 0 "
                                              "(default 1).",
                                              ParamDimension::power_gain),
                          kReceiverGain = positive_real_schema(
                              "Linear voltage gain applied to signal, noise and DC; greater than 0 "
                              "and representable as a normal single-precision value."),
                          kRailGain = positive_real_schema(
                              "Linear voltage gain of one quadrature rail (default 1); greater "
                              "than 0 and representable as a normal single-precision value.");
    constexpr ParamSchema kQuadratureError{
        .type = ParamType::real,
        .description = param_string("Quadrature phase error in radians (default 0); a positive "
                                    "angle leaks I into Q.")};
    // Time and frequency quantities, one schema per key.
    constexpr ParamSchema
        kPrf = positive_real_schema("Pulse repetition frequency in hertz; greater than 0.",
                                    ParamDimension::frequency),
        kPri = positive_real_schema("One pulse repetition interval in seconds; greater than 0.",
                                    ParamDimension::time),
        kJitterBound =
            real_schema(0,
                        "Half-width in seconds of the uniform jitter added to each pulse time; at "
                        "least 0 (default 0); twice the bound must be less than every PRI.",
                        ParamDimension::time),
        kLookback = real_schema(0,
                                "Seconds before each window's start in which earlier transmissions "
                                "are still heard; at least 0 (default 0); fill pulses need a value "
                                "greater than 0.",
                                ParamDimension::time),
        kCarrier = bounded_positive_real_schema(1e12,
                                                "Carrier frequency in hertz; greater than 0 and at "
                                                "most 1e12.",
                                                ParamDimension::frequency),
        kAdcStart = real_schema(0,
                                "First ADC time after each ramp start in seconds; at least 0.",
                                ParamDimension::time),
        kSampleStep = positive_real_schema("Interval between samples in seconds; greater than 0.",
                                           ParamDimension::time),
        kFdAxis0 = positive_real_schema(
            "Frequency of the first stepped-frequency sample in hertz; "
            "greater than 0.",
            ParamDimension::frequency),
        kFdStep = positive_real_schema("Frequency step between samples in hertz; greater than 0.",
                                       ParamDimension::frequency),
        kFmcwInterval =
            real_schema(0,
                        "Sawtooth ramps only: ramp period in seconds (ramp plus idle), required "
                        "and at least the ramp duration; not used for a triangle.",
                        ParamDimension::time),
        kFmcwSweepInterval = positive_real_schema(
            "Triangle only: period in seconds of each up/down pair on the "
            "authoring grid, at least two ramp durations; refused for a "
            "sawtooth.",
            ParamDimension::time),
        kRampDuration = positive_real_schema(
            "Nominal ramp duration T in seconds; greater than 0. A triangle "
            "rounds it to a whole number of authoring samples.",
            ParamDimension::time),
        kAuthorRate = real_schema(0,
                                  "Authoring sample rate in hertz: positive for a triangle; 0 or "
                                  "absent for up and down sweeps.",
                                  ParamDimension::frequency),
        kPulseDuration = positive_real_schema("Pulse duration in seconds; greater than 0.",
                                              ParamDimension::time),
        kGaussianSigma = positive_real_schema(
            "Standard deviation of the Gaussian voltage envelope in seconds; "
            "greater than 0.",
            ParamDimension::time),
        kGaussianSupport =
            bounded_positive_real_schema(8,
                                         "Half-width of the truncated support in multiples of "
                                         "sigma; greater than 0 and at most 8."),
        kPulseEnergy = positive_real_schema(
            "Energy of the unit-power ideal pulse in seconds (the duration it "
            "stands for); greater than 0.",
            ParamDimension::time),
        kChipDuration = positive_real_schema("Duration of one chip in seconds; greater than 0.",
                                             ParamDimension::time),
        kStepDuration = positive_real_schema(
            "Requested duration of each frequency step in "
            "seconds; greater than 0.",
            ParamDimension::time),
        kSampleRate = positive_real_schema(
            "Sample rate in hertz used to resolve each step to "
            "whole samples; greater than 0.",
            ParamDimension::frequency);
    constexpr ParamSchema kDirectPathSchema{
        .type = ParamType::boolean,
        .description = param_string("Add the free-space transmit-to-receive link to the target "
                                    "echoes (default false); refused in stepped-frequency "
                                    "synthesis.")},
        string_schema{.type = ParamType::string,
                      .description = param_string("Stable 1..63 byte identifier label.")};
    constexpr ParamSchema
        kVec3 = list_schema(&kLength, 3, 3, "Three scene-frame position coordinates in meters."),
        kVel3 = list_schema(&kSpeed,
                            3,
                            3,
                            "Three scene-frame velocity components in meters per second."),
        kQuat4 = list_schema(&kScalar,
                             4,
                             4,
                             "Body-to-scene attitude quaternion; identity is [1,0,0,0]."),
        kComplex2 =
            list_schema(&kScalar, 2, 2, "Dimensionless point coefficient as [real, imaginary].");
    constexpr ParamSchema
        kTimeList =
            list_schema(&kTime,
                        1,
                        std::numeric_limits<std::int32_t>::max(),
                        "Ordered pulse or pose times in seconds relative to the declared epoch."),
        kIdList =
            list_schema(&kPositiveId,
                        1,
                        std::numeric_limits<std::int32_t>::max(),
                        "Positive unique transmission IDs, including generated fill pulses first.");
    constexpr ParamSchema
        kPoseList = list_schema(
            &kVec3,
            1,
            std::numeric_limits<std::int32_t>::max(),
            "Scene-frame position or SRP rows, with the row count checked against the timeline."),
        kVelocityList = list_schema(&kVel3,
                                    1,
                                    std::numeric_limits<std::int32_t>::max(),
                                    "Scene-frame velocity rows corresponding to the pose times."),
        kAttList = list_schema(&kQuat4,
                               1,
                               std::numeric_limits<std::int32_t>::max(),
                               "Body-to-scene attitude rows corresponding to the pose times.");
    constexpr Params kModes[] = {string_value("fast_time"),
                                 string_value("fd_stepped"),
                                 string_value("dechirped")};
    constexpr ParamSchema kFastTag =
                              enum_schema(kModes, 1, "Select the fast-time sampling branch."),
                          kFdTag = enum_schema(kModes + 1,
                                               1,
                                               "Select the stepped-frequency sampling branch."),
                          kDechirpedTag = enum_schema(kModes + 2,
                                                      1,
                                                      "Select the dechirped FMCW sampling branch.");
    constexpr ParamSchema kFastCount = integer_schema(
                              1,
                              std::numeric_limits<std::int32_t>::max(),
                              "Fast-time samples per receive window; storage follows "
                              "configured capacities and budgets."),
                          kFdCount =
                              integer_schema(1,
                                             std::numeric_limits<std::int32_t>::max(),
                                             "Stepped-frequency samples per receive window.");
    constexpr Params kResetValues[] = {string_value("reset")};
    constexpr ParamSchema kReset =
        enum_schema(kResetValues, 1, "Reset baseband waveform phase at each pulse.");
    constexpr Params kFamilies[] = {string_value("lfm"),
                                    string_value("gaussian"),
                                    string_value("rectangular"),
                                    string_value("ideal_fd"),
                                    string_value("barker13"),
                                    string_value("phase_code"),
                                    string_value("barker"),
                                    string_value("polyphase"),
                                    string_value("stepped_fm")};
    constexpr ParamSchema
        kLfmTag = enum_schema(kFamilies, 1, "Select a pulsed linear-frequency-modulated envelope."),
        kGaussianTag =
            enum_schema(kFamilies + 1, 1, "Select a Gaussian envelope with bounded support."),
        kRectTag = enum_schema(kFamilies + 2,
                               1,
                               "Select a rectangular envelope with an explicit support origin."),
        kIdealTag =
            enum_schema(kFamilies + 3, 1, "Select the ideal post-match frequency-domain waveform."),
        kBarkerTag =
            enum_schema(kFamilies + 4, 1, "Select the fixed unit-power Barker-13 phase code."),
        kCodeTag = enum_schema(kFamilies + 5,
                               1,
                               "Select a variable-length authored unit-magnitude phase code.");
    // Named codes (barker, polyphase) share the pulsed model with the fixed
    // barker13 form and the authored phase_code list, which keep their own rules.
    constexpr ParamSchema kNamedBarkerTag = enum_schema(
                              kFamilies + 6,
                              1,
                              "Select a named Barker code with an exact supported length."),
                          kPolyphaseTag =
                              enum_schema(kFamilies + 7,
                                          1,
                                          "Select setup-generated Frank, P1, P2, P3, P4 or "
                                          "Zadoff-Chu chips.");
    // Time-domain stepped FM has its own sampled frequency law; it is neither
    // the ideal FD family nor a chip list.
    constexpr ParamSchema
        kSteppedFmTag =
            enum_schema(kFamilies + 8,
                        1,
                        "Select a time-domain stepped-frequency pulse with reset phase per step."),
        kSteppedFmCount = integer_schema(
            1,
            std::numeric_limits<std::int64_t>::max(),
            "Positive frequency-step count. Setup checks sample/edge integer products, "
            "host storage and representable physical boundaries."),
        kSteppedFmSetup_bytes = integer_schema(
            0,
            std::numeric_limits<std::int64_t>::max(),
            "Host frequency-plus-edge payload budget in bytes: 16*num_steps+8. "
            "Excludes old retained storage, vector overhead and runtime pool bytes.");
    constexpr ParamSchema kSignedFrequency{
        .type = ParamType::real,
        .dimension = ParamDimension::frequency,
        .description =
            param_string("Finite signed frequency, sweep bandwidth or frequency increment in Hz.")};
    constexpr ParamSchema kChirpSlope{
        .type = ParamType::real,
        .description = param_string("Frequency slope in hertz per second: positive for an up or "
                                    "triangle sweep, negative for a down sweep.")};
    constexpr Params kPolyphaseCodes[] = {string_value("frank"),
                                          string_value("p1"),
                                          string_value("p2"),
                                          string_value("p3"),
                                          string_value("p4"),
                                          string_value("zadoff_chu")};
    // The chip count is bounded by the int32 device chip index. Square, parity
    // and coprime rules are checked by the generator. sequence_index accepts
    // any signed int64 root. Zadoff-Chu phase is reduced modulo 2N.
    constexpr ParamSchema
        kPolyphaseCode = enum_schema(kPolyphaseCodes,
                                     6,
                                     "Named unit-power phase code with exp(+i*phase) chips."),
        kPolyphaseCount =
            integer_schema(1,
                           std::numeric_limits<std::int32_t>::max(),
                           "Positive chip count representable by the int32 chip view. Frank/P1/P2 "
                           "require a square count and P2 an even square side. Setup and runtime "
                           "memory budgets also apply."),
        kSequenceIndex =
            integer_schema(std::numeric_limits<std::int64_t>::min(),
                           std::numeric_limits<std::int64_t>::max(),
                           "Signed Zadoff-Chu root with gcd(abs(root), chip_count) equal to one; "
                           "ignored for other polyphase codes."),
        kMaximumSetup_bytes =
            integer_schema(0,
                           std::numeric_limits<std::int64_t>::max(),
                           "Requested host chip-plus-edge payload budget in bytes; excludes vector "
                           "overhead and independently budgeted runtime device storage.");
    // maximum_setup_bytes bounds the N*c128 + (N+1)*f64 host chip and edge
    // payload only, not runtime GPU storage.
    constexpr ParamSchema kChipCapacity = integer_schema(
        1,
        std::numeric_limits<std::int32_t>::max(),
        "Chips the device table reserves, at least the code's chip count (default: that "
        "count); a re-arm may replace the parameters with a code of up to this many chips "
        "(DwellUpdate::params).");
    constexpr Params kBarkerLengths[] = {integer_value(2),
                                         integer_value(3),
                                         integer_value(4),
                                         integer_value(5),
                                         integer_value(7),
                                         integer_value(11),
                                         integer_value(13)};
    // Intersect the numeric bounds with the seven exact supported Barker sizes.
    constexpr ParamSchema kNamedBarkerCount = [] {
      ParamSchema value =
          integer_schema(2, 13, "Exact supported Barker chip count: 2, 3, 4, 5, 7, 11 or 13.");
      value.enum_values = kBarkerLengths;
      value.enum_count = 7;
      return value;
    }();
    // The constructor checks each authored chip's magnitude and divides by its
    // norm. Named codes do not take this path.
    constexpr ParamSchema
        kCodeChip =
            list_schema(&kScalar,
                        2,
                        2,
                        "Complex baseband chip [real, imaginary] with magnitude one to 1e-12; "
                        "accepted pairs are normalized during setup."),
        kCodeChips =
            list_schema(&kCodeChip,
                        1,
                        std::numeric_limits<std::int32_t>::max(),
                        "Nonempty ordered unit-power complex chips; storage is sized at setup. "
                        "Configuration parser limits and runtime memory budgets apply.");
    constexpr Params kDelayValues[] = {string_value("analytic_fractional"),
                                       string_value("integer_sample_hold")};
    constexpr ParamSchema kDelay =
        enum_schema(kDelayValues,
                    2,
                    "Fast time only (refused in the other domains): evaluate the analytic "
                    "fractional delay or use integer-sample envelope hold. Absent means "
                    "analytic_fractional.");
    constexpr Params kSumValues[] = {string_value("compensated_f64")};
    constexpr ParamSchema kSum =
        enum_schema(kSumValues,
                    1,
                    "Accumulate complex contributions with compensated double-precision sums.");
    constexpr Params kVelocityMotionValues[] = {string_value("stop_and_hop"),
                                                string_value("intra_pulse_velocity")};
    constexpr ParamSchema kVelocityMotion = enum_schema(
        kVelocityMotionValues,
        2,
        "Per-transmission geometry, with optional target velocity within each transmission: "
        "a Doppler phase ramp within a pulse (envelope delay fixed), or a two-way delay that "
        "grows within a dechirped ramp. Both start at the transmission time. Stepped-frequency "
        "synthesis accepts stop_and_hop only.");
    constexpr Params kIdentityValues[] = {real_value(1),
                                          real_value(0),
                                          real_value(0),
                                          real_value(0)};
    constexpr Params kIdentity{ParamKind::list, {.list = {kIdentityValues, 4}}};
    constexpr ParamSchema kSarDoppler{
        .type = ParamType::real,
        .description =
            param_string("Authored dimensionless Doppler-frequency/carrier-frequency ratio.")};
    constexpr ParamSchema kSarDelay{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string("Signed residual delay in seconds relative to the row's SRP.")};
    constexpr ParamSchema
        kSarAfdopList = list_schema(
            &kSarDoppler,
            1,
            std::numeric_limits<std::int32_t>::max(),
            "Authored FD Doppler ratios; one value broadcasts, otherwise one per pulse."),
        kSarToa1List =
            list_schema(&kSarDelay,
                        1,
                        std::numeric_limits<std::int32_t>::max(),
                        "Authored lower FD residual-delay support; one value or one per pulse."),
        kSarToa2List =
            list_schema(&kSarDelay,
                        1,
                        std::numeric_limits<std::int32_t>::max(),
                        "Authored upper FD residual-delay support; one value or one per pulse.");
    constexpr Params kTimingModes[] = {string_value("fixed_prf"), string_value("staggered_pri")};
    constexpr ParamSchema kFirstTxId = integer_schema(
        1,
        std::numeric_limits<std::int64_t>::max(),
        "Transmission ID of receive window zero; the generated IDs must fit in int64.");
    constexpr ParamSchema kJitterSeed =
        integer_schema(0,
                       std::numeric_limits<std::int64_t>::max(),
                       "Seed of the pulse-jitter stream; nonnegative (default 0).");
    constexpr ParamSchema kWaveformId = integer_schema(
        0,
        0,
        "Waveform identifier; the point timeline supports only waveform 0 (default 0).");
    constexpr ParamSchema kTimingMode = enum_schema(kTimingModes, 2, "Generated PD interval rule."),
                          kPulseCount = integer_schema(1,
                                                       std::numeric_limits<std::int32_t>::max(),
                                                       "Number of receive windows."),
                          kFillCount = integer_schema(
                              0,
                              std::numeric_limits<std::int32_t>::max(),
                              "Earlier transmissions with no recorded receive window."),
                          kPriPattern = list_schema(&kPri,
                                                    1,
                                                    64,
                                                    "Repeating PRI pattern in seconds, 1 to 64 "
                                                    "intervals.");
    constexpr ParamField kTimingFields[] = {
        required("mode", &kTimingMode),
        required("pulse_count", &kPulseCount),
        required("start_time_s", &kTime),
        optional("prf_hz", &kPrf),
        optional("pri_pattern_s", &kPriPattern),
        optional("fill_count", &kFillCount, integer_value(0)),
        optional("jitter_bound_s", &kJitterBound, real_value(0)),
        optional("jitter_seed", &kJitterSeed, integer_value(0)),
        optional("lookback_s", &kLookback, real_value(0)),
        optional("first_transmission_id", &kFirstTxId)};
    constexpr ParamSchema kTimingSchema = object_schema(
        kTimingFields,
        "Generated PD timing; fixed_prf requires only prf_hz, staggered_pri only pri_pattern_s. "
        "Independent bounded Philox jitter uses stable transmission IDs; twice the jitter bound "
        "must be less than every PRI. Times retain binary64 second precision. Exactly one of "
        "first_transmission_id F and the timeline's transmission_ids list gives the IDs: with F, "
        "receive window k is F + k and fill row r (time order) is F + pulse_count + r.");
    constexpr ParamSchema kFixedTimingMode =
        enum_schema(kTimingModes, 1, "Fixed pulse repetition rate.");
    constexpr ParamField kFixedTimingFields[] = {required("mode", &kFixedTimingMode),
                                                 required("pulse_count", &kPulseCount),
                                                 required("start_time_s", &kTime),
                                                 required("prf_hz", &kPrf),
                                                 optional("first_transmission_id", &kFirstTxId)};
    constexpr ParamSchema kFixedTimingSchema = object_schema(
        kFixedTimingFields,
        "Strict fixed-PRF FD/path timing: finite positive PRI, representable strictly increasing "
        "binary64 knots start_time_s + i*(1/prf_hz), and a finite next terminal edge. No "
        "staggered PRI, fills, look-back or jitter keys. Exactly one of first_transmission_id F "
        "(window k is F + k) and the timeline's transmission_ids list gives the IDs.");
    constexpr ParamField kCommonTimeline[] = {
        required("collection_id", &kPositiveId),
        required("first_window", &kId),
        required("epoch_gps_ns", &kEpoch),
        required("pulse_times_s", &kTimeList),
        required("transmission_ids", &kIdList),
        required("carrier_hz", &kCarrier),
        required("peak_power_w", &kPeakPower),
        required("receiver_id", &kU32),
        required("transmitter_id", &kU32),
        required("tx_phase_ref_id", &kU32),
        required("rx_phase_ref_id", &kU32),
        optional("waveform_id", &kWaveformId, integer_value(0)),
        optional("tx_loss", &kTxLoss, real_value(1))};
    constexpr Params kLinkGeometryValues[] = {string_value("monostatic"), string_value("bistatic")};
    constexpr ParamSchema kLinkGeometry = enum_schema(
        kLinkGeometryValues,
        2,
        "monostatic (absent): one platform transmits and receives. bistatic: the schedule "
        "stage's receiver_platform gives the receive poses and processing reports range sums "
        "and range-rate sums. Fast time only.");
    // Only fast time supports a bistatic link; the other domains take the
    // monostatic value alone.
    constexpr ParamSchema kMonostaticGeometry = enum_schema(
        kLinkGeometryValues,
        1,
        "monostatic (absent): one platform transmits and receives. bistatic is supported in fast "
        "time only.");
    constexpr ParamSchema kNominalJones = list_schema(
        &kComplex2,
        2,
        2,
        "Finite nonzero nominal BSA receive Jones pairs; normalized once with global phase.");
    constexpr Params kSweepValues[] = {string_value("up"),
                                       string_value("down"),
                                       string_value("triangle")};
    constexpr ParamSchema
        kSweep =
            enum_schema(kSweepValues,
                        3,
                        "Up or down sawtooth ramps with matching signed slope, or triangle up/down "
                        "pairs with positive slope."),
        kRampCount = integer_schema(1,
                                    std::numeric_limits<std::int32_t>::max(),
                                    "Number of declared ramps from first_ramp_id."),
        kHistoryRamps =
            integer_schema(0,
                           std::numeric_limits<std::int32_t>::max(),
                           "Earlier declared ramps whose echoes reach each receive window."),
        kTxAntenna = integer_schema(0,
                                    std::numeric_limits<std::int32_t>::max(),
                                    "Index of a transmit antenna of the schedule's array.");
    constexpr ParamSchema kTxSequence = list_schema(
        &kTxAntenna,
        1,
        4096,
        "Time-division transmit antennas: ramp k (counted from first_ramp_id) transmits from "
        "antenna tx_sequence[k mod length], an index into the array's tx_offsets_body_m. "
        "ramp_count must be a whole number of repetitions. Default [0].");
    constexpr ParamSchema kDdmTransmitters = integer_schema(1, 64, "Simultaneous transmitters."),
                          kDdmTxValues =
                              list_schema(&kScalar, 1, 64, "Values in TX antenna order."),
                          kDdmCodes = list_schema(
                              &kScalar,
                              1,
                              std::numeric_limits<std::int32_t>::max(),
                              "TX-major phase angles in radians, one per chirp or pair.");
    constexpr ParamField kDdmFields[] = {required("num_tx", &kDdmTransmitters),
                                         optional("doppler_offsets", &kDdmTxValues),
                                         optional("initial_phase_rad", &kDdmTxValues),
                                         optional("phase_codes_rad", &kDdmCodes)};
    constexpr ParamSchema kDdmSchema = object_schema(kDdmFields, "Simultaneous coded FMCW TX.");
    constexpr ParamField kFmcwFields[] = {
        required("first_ramp_id", &kId),
        required("ramp_count", &kRampCount),
        optional("origin_s", &kTime, real_value(0)),
        optional("interval_s", &kFmcwInterval),
        optional("sweep_interval_s", &kFmcwSweepInterval),
        optional("history_ramps", &kHistoryRamps, integer_value(0)),
        optional("tx_sequence", &kTxSequence),
        optional("ddm", &kDdmSchema)};
    constexpr ParamSchema kFmcwSchema = object_schema(
        kFmcwFields,
        "FMCW ramp schedule. The bound waveform gives each ramp's support and law. Sawtooth "
        "ramps start every interval_s (ramp plus idle); with a two-law (triangle) waveform each "
        "up/down pair spans sweep_interval_s on the authoring grid, or exactly two ramps. Every "
        "declared ramp from first_window on is one receive window. In DDM, ramp ID times "
        "num_tx plus the TX index names each transmission.");
    constexpr ParamField kFmcwWaveformFields[] = {required("sweep", &kSweep),
                                                  required("slope_hz_per_s", &kChirpSlope),
                                                  required("ramp_duration_s", &kRampDuration),
                                                  optional("author_sample_rate_hz", &kAuthorRate)};
    constexpr ParamSchema kFmcwWaveformSchema = object_schema(
        kFmcwWaveformFields,
        "FMCW ramp law: nominal ramp duration T and signed slope (bandwidth slope * T). A "
        "triangle samples each ramp on author_sample_rate_hz (required, positive) and has two "
        "waveform IDs, the up (0) and down (1) ramp; up and down sweeps take no "
        "author_sample_rate_hz.");
    // Timeline schemas. The dechirped branch derives pulse times and IDs from
    // the ramp timeline, so it omits those common fields.
    constexpr ParamField kDechirpedFields[] = {kCommonTimeline[0],
                                               kCommonTimeline[1],
                                               kCommonTimeline[2],
                                               kCommonTimeline[5],
                                               kCommonTimeline[6],
                                               kCommonTimeline[7],
                                               kCommonTimeline[8],
                                               kCommonTimeline[9],
                                               kCommonTimeline[10],
                                               kCommonTimeline[11],
                                               kCommonTimeline[12],
                                               required("domain", &kDechirpedTag),
                                               required("sample_count", &kFastCount),
                                               required("axis0", &kAdcStart),
                                               required("axis_step", &kSampleStep),
                                               required("fmcw", &kFmcwSchema),
                                               optional("nominal_rx_jones", &kNominalJones),
                                               optional("geometry", &kMonostaticGeometry)};
    constexpr ParamSchema kDechirpedObject = object_schema(
        kDechirpedFields,
        "Dechirped FMCW collection: carrier_hz is the RF start frequency, axis0 the first ADC "
        "time after each ramp start and axis_step the ADC interval in seconds. Binds its FMCW "
        "waveform: models: {waveform: <name>}.");

    constexpr ParamSchema kTransmissionIdOffset = integer_schema(
        0,
        std::numeric_limits<std::int64_t>::max(),
        "Offset O added to every transmission ID (default 0). With the authored IDs T (listed, "
        "or the first_transmission_id rule with its fill IDs), the collection uses T + O, as "
        "one configured with those IDs does, and re-arm j uses T + O + j max(T): the step is "
        "the largest authored ID, not the largest offset one (after a re-arm that replaced T, "
        "the sum of the earlier collections' max(T)). T + O must stay within the int64 range.");

    // Fast-time and FD timelines extend kCommonTimeline (with pulse_times_s
    // and transmission_ids made optional), so they are assembled at static
    // initialization.
    struct TimelineSchemas {
      std::array<ParamField, 21> fast{};
      std::array<ParamField, 24> fd{};
      ParamSchema fast_object{}, fd_object{}, tagged{};
      std::array<ParamVariant, 3> variants{};

      TimelineSchemas() {
        std::copy(std::begin(kCommonTimeline), std::end(kCommonTimeline), fast.begin());
        std::copy(std::begin(kCommonTimeline), std::end(kCommonTimeline), fd.begin());
        fast[3] = optional("pulse_times_s", &kTimeList);
        fd[3] = optional("pulse_times_s", &kTimeList);
        fast[4] = optional("transmission_ids", &kIdList);
        fd[4] = optional("transmission_ids", &kIdList);
        fast[13] = required("domain", &kFastTag);
        fast[14] = required("sample_count", &kFastCount);
        fast[15] = required("axis0", &kTime);
        fast[16] = required("axis_step", &kSampleStep);
        fast[17] = optional("timing", &kTimingSchema);
        fast[18] = optional("nominal_rx_jones", &kNominalJones);
        fast[19] = optional("geometry", &kLinkGeometry);
        fast[20] = optional("transmission_id_offset", &kTransmissionIdOffset);
        fd[13] = required("domain", &kFdTag);
        fd[14] = required("sample_count", &kFdCount);
        fd[15] = required("axis0", &kFdAxis0);
        fd[16] = required("axis_step", &kFdStep);
        fd[17] = required("srp_scene_m", &kPoseList);
        fd[18] = required("sar_afdop", &kSarAfdopList);
        fd[19] = required("sar_toa1_s", &kSarToa1List);
        fd[20] = required("sar_toa2_s", &kSarToa2List);
        fd[21] = optional("timing", &kFixedTimingSchema);
        fd[22] = optional("nominal_rx_jones", &kNominalJones);
        fd[23] = optional("geometry", &kMonostaticGeometry);
        fast_object.type = fd_object.type = ParamType::object;
        fast_object.description = param_string(
            "Fast-time collection, source identities and sampling axes in seconds. "
            "Exactly one of explicit pulse_times_s or generated timing, and exactly "
            "one of transmission_ids or timing.first_transmission_id (explicit times "
            "need the list); the factory enforces both.");
        fd_object.description = param_string(
            "Stepped-frequency collection, source identities, frequency axes and scene SRP rows. "
            "Exactly one of explicit pulse_times_s or strict fixed timing, and exactly one of "
            "transmission_ids or timing.first_transmission_id (explicit times need the list); "
            "the factory enforces both.");
        fast_object.fields = fast.data();
        fast_object.field_count = fast.size();
        fd_object.fields = fd.data();
        fd_object.field_count = fd.size();
        variants = {ParamVariant{param_string("fast_time"), &fast_object},
                    ParamVariant{param_string("fd_stepped"), &fd_object},
                    ParamVariant{param_string("dechirped"), &kDechirpedObject}};
        tagged.type = ParamType::tagged_union;
        tagged.description = param_string(
            "Immutable point-target timeline; domain selects the fast-time, stepped-frequency or "
            "dechirped branch.");
        tagged.discriminator = param_string("domain");
        tagged.variants = variants.data();
        tagged.variant_count = variants.size();
      }
    };
    const TimelineSchemas timeline_schemas;

    // Platform kinematics.
    constexpr Params kZeroVectorValues[] = {real_value(0), real_value(0), real_value(0)};
    constexpr Params kZeroVector{ParamKind::list, {.list = {kZeroVectorValues, 3}}};
    constexpr ParamField kLinearFields[] = {
        optional("entity_id", &kPositiveId, integer_value(1)),
        optional("reference_epoch_gps_ns", &kEpoch, integer_value(0)),
        required("position_m", &kVec3),
        optional("velocity_m_s", &kVel3, kZeroVector),
        optional("attitude", &kQuat4, kIdentity)};
    constexpr ParamSchema kLinearSchema = object_schema(
        kLinearFields,
        "Original double-precision constant-velocity track with an absolute reference epoch; "
        "zero velocity is a static platform.");
    constexpr ParamSchema kKnotCapacity = integer_schema(
        1,
        std::numeric_limits<std::int32_t>::max(),
        "Knots to reserve, at least the number of times_s (default: that number); a re-arm "
        "may replace the knots with up to this many (DwellUpdate::motions).");
    constexpr ParamField kSampledKinematicsFields[] = {
        optional("entity_id", &kPositiveId, integer_value(1)),
        required("epoch_gps_ns", &kEpoch),
        required("times_s", &kTimeList),
        required("positions_m", &kPoseList),
        optional("velocities_m_s", &kVelocityList),
        optional("attitudes", &kAttList),
        optional("knot_capacity", &kKnotCapacity)};
    constexpr ParamSchema kSampledKinematicsSchema = object_schema(
        kSampledKinematicsFields,
        "Bounded sampled platform: the authored row exactly at each knot, cubic Hermite "
        "positions and analytic velocities between knots, normalized shortest-arc quaternion "
        "SLERP (identity when attitudes are absent) with its constant angular velocity on each "
        "interval, and no extrapolation. Without velocities_m_s each knot takes the centered "
        "difference of its neighbors' positions (one-sided at the ends).");

    // Analytic horizontal tracks.
    constexpr Params kTrackKinds[] = {string_value("stationary"),
                                      string_value("constant_velocity"),
                                      string_value("constant_turn_rate"),
                                      string_value("serpentine")};
    constexpr ParamSchema kStationaryTag =
                              enum_schema(kTrackKinds, 1, "Fixed position and heading."),
                          kConstantVelocityTag =
                              enum_schema(kTrackKinds + 1,
                                          1,
                                          "Straight line at speed_m_s along heading_rad."),
                          kTurnTag = enum_schema(
                              kTrackKinds + 2,
                              1,
                              "Circular arc: heading turns at turn_rate_rad_s at constant speed."),
                          kSerpentineTag = enum_schema(
                              kTrackKinds + 3,
                              1,
                              "Sine weave about the heading_rad course, referenced to t = 0.");
    constexpr ParamSchema kHeading{
        .type = ParamType::real,
        .dimension = ParamDimension::angle,
        .description = param_string(
            "Course heading at the reference epoch, radians counterclockwise from scene +X.")};
    constexpr ParamSchema kTrackSpeed =
        real_schema(0, "Speed along the course in meters per second.", ParamDimension::speed);
    constexpr ParamSchema kTurnRate{
        .type = ParamType::real,
        .description = param_string(
            "Signed yaw rate in radians per second; positive turns counterclockwise.")};
    constexpr ParamSchema kPhase{.type = ParamType::real,
                                 .dimension = ParamDimension::angle,
                                 .description = param_string("Phase in radians.")};
    constexpr ParamSchema kSerpentineSpeed =
        positive_real_schema("Speed along the course in meters per second; greater than 0.",
                             ParamDimension::speed);
    constexpr ParamSchema kWavelength =
        positive_real_schema("Wavelength of the weave along the course in meters; greater than 0.",
                             ParamDimension::length);
    constexpr ParamSchema kLateral{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Signed lateral amplitude in meters; positive is to port.")};
#define CURF_TRACK_COMMON(tag)                                                                 \
  optional("entity_id", &kPositiveId, integer_value(1)),                                       \
      optional("reference_epoch_gps_ns", &kEpoch, integer_value(0)), required("kind", &(tag)), \
      required("position_m", &kVec3), optional("heading_rad", &kHeading, real_value(0))
    constexpr ParamField kStationaryFields[] = {CURF_TRACK_COMMON(kStationaryTag)};
    constexpr ParamField kConstantVelocityFields[] = {CURF_TRACK_COMMON(kConstantVelocityTag),
                                                      required("speed_m_s", &kTrackSpeed)};
    constexpr ParamField kTurnFields[] = {CURF_TRACK_COMMON(kTurnTag),
                                          required("speed_m_s", &kTrackSpeed),
                                          required("turn_rate_rad_s", &kTurnRate)};
    constexpr ParamField kSerpentineFields[] = {CURF_TRACK_COMMON(kSerpentineTag),
                                                required("speed_m_s", &kSerpentineSpeed),
                                                required("lateral_amplitude_m", &kLateral),
                                                required("wavelength_m", &kWavelength),
                                                optional("phase_rad", &kPhase, real_value(0))};
#undef CURF_TRACK_COMMON
    constexpr ParamSchema kStationarySchema = object_schema(kStationaryFields, "Stationary track."),
                          kConstantVelocitySchema =
                              object_schema(kConstantVelocityFields, "Straight track."),
                          kTurnSchema = object_schema(kTurnFields, "Constant-turn-rate track."),
                          kSerpentineSchema = object_schema(kSerpentineFields, "Serpentine track.");
    constexpr ParamVariant kTrackVariants[] = {
        {param_string("stationary"), &kStationarySchema},
        {param_string("constant_velocity"), &kConstantVelocitySchema},
        {param_string("constant_turn_rate"), &kTurnSchema},
        {param_string("serpentine"), &kSerpentineSchema}};
    constexpr ParamSchema kTrackSchema{
        .type = ParamType::tagged_union,
        .description = param_string(
            "Analytic horizontal track at any time before or after reference_epoch_gps_ns: "
            "position_m is the position at that epoch, the body yaw follows the heading, z is "
            "constant and the angular velocity is the yaw rate about scene +Z."),
        .discriminator = param_string("kind"),
        .variants = kTrackVariants,
        .variant_count = 4};

    // Six-degree-of-freedom oscillation on a bound base motion.
    constexpr ParamSchema kPeriod =
        positive_real_schema("Period of the sinusoid in seconds; greater than 0.",
                             ParamDimension::time);
    constexpr ParamSchema kTranslationAmplitude{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Signed amplitude in meters.")};
    constexpr ParamSchema kRotationAmplitude{
        .type = ParamType::real,
        .dimension = ParamDimension::angle,
        .description = param_string("Signed amplitude in radians.")};
    constexpr ParamField kTranslationTermFields[] = {
        required("amplitude_m", &kTranslationAmplitude),
        required("period_s", &kPeriod),
        optional("phase_rad", &kPhase, real_value(0))};
    constexpr ParamField kRotationTermFields[] = {required("amplitude_rad", &kRotationAmplitude),
                                                  required("period_s", &kPeriod),
                                                  optional("phase_rad", &kPhase, real_value(0))};
    constexpr ParamSchema kTranslationTerm =
                              object_schema(kTranslationTermFields,
                                            "One term a sin(2 pi t / period_s + phase_rad)."),
                          kRotationTerm =
                              object_schema(kRotationTermFields,
                                            "One term a sin(2 pi t / period_s + phase_rad).");
    constexpr ParamSchema kTranslationTerms =
        list_schema(&kTranslationTerm,
                    0,
                    64,
                    "Sum of sinusoids along a base body axis, in meters.");
    constexpr ParamSchema kRotationTerms =
        list_schema(&kRotationTerm, 0, 64, "Sum of sinusoids of a body angle, in radians.");
    constexpr ParamField kOscillationFields[] = {
        optional("entity_id", &kPositiveId, integer_value(1)),
        optional("reference_epoch_gps_ns", &kEpoch, integer_value(0)),
        optional("surge", &kTranslationTerms),
        optional("sway", &kTranslationTerms),
        optional("heave", &kTranslationTerms),
        optional("roll", &kRotationTerms),
        optional("pitch", &kRotationTerms),
        optional("yaw", &kRotationTerms)};
    constexpr ParamSchema kOscillationSchema = object_schema(
        kOscillationFields,
        "Adds sums of sinusoids to the bound base motion: surge (body x), sway (body y) and "
        "heave (body z) displace the body origin in the base body axes; yaw, pitch and roll "
        "(Z-Y-X, right-handed: positive roll raises port, positive pitch puts the bow down) "
        "turn the body after the base attitude. Time is seconds from reference_epoch_gps_ns.");

    // Waveform families.
    constexpr ParamField kLfmFields[] = {required("family", &kLfmTag),
                                         required("duration", &kPulseDuration),
                                         // Signed: a negative bandwidth selects a down-chirp.
                                         required("bandwidth", &kSignedFrequency),
                                         optional("phase_policy", &kReset, string_value("reset"))};
    constexpr ParamField kGaussianFields[] = {
        required("family", &kGaussianTag),
        required("sigma", &kGaussianSigma),
        required("support_sigma", &kGaussianSupport),
        optional("phase_policy", &kReset, string_value("reset"))};
    constexpr ParamField kRectangularFields[] = {
        required("family", &kRectTag),
        required("duration", &kPulseDuration),
        required("support_origin", &kTime),
        optional("phase_policy", &kReset, string_value("reset"))};
    constexpr ParamField kIdealFields[] = {
        required("family", &kIdealTag),
        required("pulse_energy", &kPulseEnergy),
        optional("phase_policy", &kReset, string_value("reset"))};
    constexpr ParamField kBarkerFields[] = {
        required("family", &kBarkerTag),
        required("chip_duration", &kChipDuration),
        required("support_origin", &kTime),
        optional("phase_policy", &kReset, string_value("reset")),
        optional("chip_capacity", &kChipCapacity)};
    constexpr ParamField kCodeFields[] = {required("family", &kCodeTag),
                                          required("chip_duration", &kChipDuration),
                                          required("support_origin", &kTime),
                                          required("chips", &kCodeChips),
                                          optional("phase_policy", &kReset, string_value("reset")),
                                          optional("chip_capacity", &kChipCapacity)};
    // Named pulses use one positive chip duration, a transmit-local support
    // origin and reset phase. The payload budget defaults to INT64_MAX bytes.
    constexpr ParamField kNamedBarkerFields[] = {
        required("family", &kNamedBarkerTag),
        required("chip_count", &kNamedBarkerCount),
        required("chip_duration", &kChipDuration),
        required("support_origin", &kTime),
        optional("phase_policy", &kReset, string_value("reset")),
        optional("maximum_setup_bytes",
                 &kMaximumSetup_bytes,
                 integer_value(std::numeric_limits<std::int64_t>::max())),
        optional("chip_capacity", &kChipCapacity)};
    constexpr ParamField kPolyphaseFields[] = {
        required("family", &kPolyphaseTag),
        required("code", &kPolyphaseCode),
        required("chip_count", &kPolyphaseCount),
        required("chip_duration", &kChipDuration),
        required("support_origin", &kTime),
        optional("phase_policy", &kReset, string_value("reset")),
        optional("sequence_index", &kSequenceIndex, integer_value(1)),
        optional("maximum_setup_bytes",
                 &kMaximumSetup_bytes,
                 integer_value(std::numeric_limits<std::int64_t>::max())),
        optional("chip_capacity", &kChipCapacity)};
    // sample_rate_hz only resolves the per-step sample count (ties to even); a
    // different receive rate samples the same resolved support.
    constexpr ParamField kSteppedFmFields[] = {
        required("family", &kSteppedFmTag),
        required("sample_rate_hz", &kSampleRate),
        required("num_steps", &kSteppedFmCount),
        required("step_duration_s", &kStepDuration),
        required("frequency_step_hz", &kSignedFrequency),
        optional("start_frequency_hz", &kSignedFrequency, real_value(0)),
        optional("frequency_offset_hz", &kSignedFrequency, real_value(0)),
        optional("phase_policy", &kReset, string_value("reset")),
        optional("maximum_setup_bytes",
                 &kSteppedFmSetup_bytes,
                 integer_value(std::numeric_limits<std::int64_t>::max()))};
    constexpr ParamSchema
        kLfmSchema = object_schema(
            kLfmFields,
            "Unit-power pulsed LFM waveform defined by duration and swept bandwidth."),
        kGaussianSchema = object_schema(
            kGaussianFields,
            "Unit-peak Gaussian waveform defined by sigma and support in multiples of sigma."),
        kRectSchema =
            object_schema(kRectangularFields,
                          "Unit-power rectangular waveform with an explicit local support origin."),
        kIdealSchema = object_schema(kIdealFields,
                                     "Ideal frequency-domain waveform with unit spectrum and "
                                     "declared unit-power pulse energy."),
        kBarkerSchema = object_schema(
            kBarkerFields,
            "Fixed Barker-13 signs +++++--++-+-+ with positive chip duration in seconds, "
            "explicit half-open support and duration/energy 13 times chip_duration."),
        kCodeSchema =
            object_schema(kCodeFields,
                          "Variable-length normalized unit-magnitude complex chips with positive "
                          "chip duration in "
                          "seconds; duration and pulse energy are chip count times chip_duration.");
    // Named chips are nominally unit power; binary64 rounding is not
    // renormalized. Declared energy is exactly N*Tc seconds.
    constexpr ParamSchema
        kNamedBarkerSchema =
            object_schema(kNamedBarkerFields,
                          "Exact named Barker signs with positive chip duration in seconds and "
                          "half-open support; duration/energy is chip_count times chip_duration."),
        kPolyphaseSchema = object_schema(
            kPolyphaseFields,
            "Named Frank/P1/P2/P3/P4 and Zadoff-Chu generation. Zadoff-Chu reduces phase "
            "with an integer modular recurrence before evaluating sine and cosine and rounding to "
            "binary64. "
            "Frank and P1 through P4 use their literal binary64 formulas. "
            "Duration/energy is chip_count times chip_duration in seconds.");
    constexpr ParamSchema kSteppedFmSchema = object_schema(
        kSteppedFmFields,
        "Unit-power time-domain stepped FM. Round step_duration_s*sample_rate_hz with ties to "
        "even; actual support is num_steps*samples_per_step/sample_rate_hz. Each step resets "
        "phase, and its signed baseband frequency must be within inclusive Nyquist bounds.");
    constexpr ParamVariant kWaveVariants[] = {{param_string("lfm"), &kLfmSchema},
                                              {param_string("gaussian"), &kGaussianSchema},
                                              {param_string("rectangular"), &kRectSchema},
                                              {param_string("ideal_fd"), &kIdealSchema},
                                              {param_string("barker13"), &kBarkerSchema},
                                              {param_string("phase_code"), &kCodeSchema},
                                              {param_string("barker"), &kNamedBarkerSchema},
                                              {param_string("polyphase"), &kPolyphaseSchema},
                                              {param_string("stepped_fm"), &kSteppedFmSchema}};
    constexpr ParamSchema kWaveformSchema{
        .type = ParamType::tagged_union,
        .description = param_string(
            "Pulsed waveform; family selects its physical envelope and support parameters."),
        .discriminator = param_string("family"),
        .variants = kWaveVariants,
        .variant_count = 9};

    // Antennas and polarization.
    constexpr ParamField kAntennaFields[] = {optional("power_gain", &kGain, real_value(1))};
    constexpr ParamSchema kAntennaSchema =
        object_schema(kAntennaFields, "Isotropic HH antenna with a linear power-gain ratio.");
    constexpr Params kAntennaFamilies[] = {string_value("gaussian"),
                                           string_value("sinc"),
                                           string_value("cos_n")};
    constexpr ParamSchema
        kAntennaGaussianTag = enum_schema(kAntennaFamilies, 1, "Gaussian voltage pattern."),
        kAntennaSincTag = enum_schema(kAntennaFamilies + 1, 1, "Signed sinc voltage pattern."),
        kAntennaCosTag = enum_schema(kAntennaFamilies + 2, 1, "Cos-power voltage pattern."),
        kAntennaBeamwidth =
            positive_real_schema("Full one-way half-power beamwidth in radians; greater than 0.",
                                 ParamDimension::angle),
        kAntennaNull = positive_real_schema("First-null half-angle in radians; greater than 0.",
                                            ParamDimension::angle),
        kAntennaExponent = real_schema(0, "Finite nonnegative voltage exponent."),
        kMountQuaternion =
            list_schema(&kScalar,
                        4,
                        4,
                        "Scalar-first active unit quaternion rotating pattern vectors into body.");
    constexpr ParamField kAntennaGaussianFields[] = {
        required("family", &kAntennaGaussianTag),
        required("az_beamwidth_rad", &kAntennaBeamwidth),
        required("el_beamwidth_rad", &kAntennaBeamwidth),
        optional("power_gain", &kGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamField kAntennaSincFields[] = {
        required("family", &kAntennaSincTag),
        required("az_null_rad", &kAntennaNull),
        required("el_null_rad", &kAntennaNull),
        optional("power_gain", &kGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamField kAntennaCosFields[] = {
        required("family", &kAntennaCosTag),
        required("az_exponent", &kAntennaExponent),
        required("el_exponent", &kAntennaExponent),
        optional("power_gain", &kGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamSchema
        kAntennaGaussianSchema =
            object_schema(kAntennaGaussianFields,
                          "Fixed HH Gaussian; widths are full one-way half-power beamwidths."),
        kAntennaSincSchema = object_schema(
            kAntennaSincFields,
            "Fixed HH product of signed sinc_pi cuts; angles are first-null half-angles."),
        kAntennaCosSchema =
            object_schema(kAntennaCosFields,
                          "Fixed HH product of azimuth and elevation cos-power voltage cuts.");
    constexpr ParamVariant kAntennaVariants[] = {
        {param_string("gaussian"), &kAntennaGaussianSchema},
        {param_string("sinc"), &kAntennaSincSchema},
        {param_string("cos_n"), &kAntennaCosSchema}};
    constexpr ParamSchema kAnalyticAntennaSchema{
        .type = ParamType::tagged_union,
        .description =
            param_string("Finite analytic narrowband HH pattern; front hemisphere only."),
        .discriminator = param_string("family"),
        .variants = kAntennaVariants,
        .variant_count = 3};
    constexpr Params kPolarizationKinds[] = {string_value("H"),
                                             string_value("V"),
                                             string_value("RHC"),
                                             string_value("LHC"),
                                             string_value("slant"),
                                             string_value("explicit")};
    constexpr ParamSchema
        kPolarizationHTag = enum_schema(kPolarizationKinds, 1, "Horizontal unit Jones vector."),
        kPolarizationVTag = enum_schema(kPolarizationKinds + 1, 1, "Vertical unit Jones vector."),
        kPolarizationRhcTag =
            enum_schema(kPolarizationKinds + 2, 1, "Right circular (IEEE): [H-jV]/sqrt(2)."),
        kPolarizationLhcTag =
            enum_schema(kPolarizationKinds + 3, 1, "Left circular (IEEE): [H+jV]/sqrt(2)."),
        kPolarizationSlantTag =
            enum_schema(kPolarizationKinds + 4, 1, "Linear slant: cos(angle) H + sin(angle) V."),
        kPolarizationExplicitTag =
            enum_schema(kPolarizationKinds + 5, 1, "Finite nonzero complex Jones vector."),
        kJonesVector = list_schema(&kComplex2,
                                   2,
                                   2,
                                   "Local [H,V] complex pairs [[H.real,H.imag],[V.real,V.imag]].");
    constexpr ParamSchema kSlantAngle{
        .type = ParamType::real,
        .dimension = ParamDimension::angle,
        .description = param_string("Finite signed linear polarization angle in radians.")};
    constexpr ParamField kPolarizationHFields[] = {required("kind", &kPolarizationHTag)};
    constexpr ParamField kPolarizationVFields[] = {required("kind", &kPolarizationVTag)};
    constexpr ParamField kPolarizationRhcFields[] = {required("kind", &kPolarizationRhcTag)};
    constexpr ParamField kPolarizationLhcFields[] = {required("kind", &kPolarizationLhcTag)};
    constexpr ParamField kPolarizationSlantFields[] = {required("kind", &kPolarizationSlantTag),
                                                       required("angle_rad", &kSlantAngle)};
    constexpr ParamField kPolarizationExplicitFields[] = {
        required("kind", &kPolarizationExplicitTag),
        required("jones", &kJonesVector)};
    constexpr ParamSchema
        kPolarizationHSchema = object_schema(kPolarizationHFields, "Horizontal."),
        kPolarizationVSchema = object_schema(kPolarizationVFields, "Vertical."),
        kPolarizationRhcSchema = object_schema(kPolarizationRhcFields, "Right circular."),
        kPolarizationLhcSchema = object_schema(kPolarizationLhcFields, "Left circular."),
        kPolarizationSlantSchema = object_schema(kPolarizationSlantFields, "Linear slant."),
        kPolarizationExplicitSchema =
            object_schema(kPolarizationExplicitFields,
                          "Normalize once with a scaled norm; retain the authored global phase.");
    constexpr ParamVariant kPolarizationVariants[] = {
        {param_string("H"), &kPolarizationHSchema},
        {param_string("V"), &kPolarizationVSchema},
        {param_string("RHC"), &kPolarizationRhcSchema},
        {param_string("LHC"), &kPolarizationLhcSchema},
        {param_string("slant"), &kPolarizationSlantSchema},
        {param_string("explicit"), &kPolarizationExplicitSchema}};
    constexpr ParamSchema kPolarizationSchema{
        .type = ParamType::tagged_union,
        .description =
            param_string("Local unit Jones coefficients for the exp(+j omega t) convention."),
        .discriminator = param_string("kind"),
        .variants = kPolarizationVariants,
        .variant_count = 6};
    constexpr Params kPolarizedIsotropicFamilies[] = {string_value("isotropic")};
    constexpr ParamSchema kPolarizedIsotropicTag =
        enum_schema(kPolarizedIsotropicFamilies, 1, "Isotropic voltage pattern.");
    constexpr ParamField kPolarizedIsotropicFields[] = {
        required("family", &kPolarizedIsotropicTag),
        required("polarization", &kPolarizationSchema),
        optional("power_gain", &kGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamField kPolarizedGaussianFields[] = {
        required("family", &kAntennaGaussianTag),
        required("az_beamwidth_rad", &kAntennaBeamwidth),
        required("el_beamwidth_rad", &kAntennaBeamwidth),
        required("polarization", &kPolarizationSchema),
        optional("power_gain", &kGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamField kPolarizedSincFields[] = {
        required("family", &kAntennaSincTag),
        required("az_null_rad", &kAntennaNull),
        required("el_null_rad", &kAntennaNull),
        required("polarization", &kPolarizationSchema),
        optional("power_gain", &kGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamField kPolarizedCosFields[] = {
        required("family", &kAntennaCosTag),
        required("az_exponent", &kAntennaExponent),
        required("el_exponent", &kAntennaExponent),
        required("polarization", &kPolarizationSchema),
        optional("power_gain", &kGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamSchema kPolarizedIsotropicSchema =
                              object_schema(kPolarizedIsotropicFields,
                                            "Fixed narrowband isotropic complex field."),
                          kPolarizedGaussianSchema = object_schema(
                              kPolarizedGaussianFields,
                              "Gaussian complex field; full one-way half-power widths."),
                          kPolarizedSincSchema =
                              object_schema(kPolarizedSincFields,
                                            "Signed sinc complex field; first-null half-angles."),
                          kPolarizedCosSchema = object_schema(kPolarizedCosFields,
                                                              "Cos-power complex voltage field.");
    constexpr ParamVariant kPolarizedAntennaVariants[] = {
        {param_string("isotropic"), &kPolarizedIsotropicSchema},
        {param_string("gaussian"), &kPolarizedGaussianSchema},
        {param_string("sinc"), &kPolarizedSincSchema},
        {param_string("cos_n"), &kPolarizedCosSchema}};
    constexpr ParamSchema kPolarizedAntennaSchema{
        .type = ParamType::tagged_union,
        .description = param_string(
            "Finite complex local [H,V] field; legacy signal routes reject this model."),
        .discriminator = param_string("family"),
        .variants = kPolarizedAntennaVariants,
        .variant_count = 4};
    constexpr Params kTableCoordinates[] = {string_value("az_el")},
                     table_units[] = {string_value("sqrt_gain")},
                     table_outside_modes[] = {string_value("constant")};
    constexpr ParamSchema
        kTableCoordinate = enum_schema(kTableCoordinates, 1, "Azimuth/elevation in radians."),
        kTableUnit = enum_schema(table_units, 1, "Complex voltage in square-root gain units."),
        kTableOutsideMode = enum_schema(table_outside_modes, 1, "Constant complex outside field."),
        kTableComponent = bounded_real_schema(-1e6, 1e6, "Finite complex voltage component."),
        kTableComplex = list_schema(&kTableComponent, 2, 2, "Complex [real,imag]."),
        kTableFieldRow = list_schema(&kTableComplex,
                                     2,
                                     kMaximumAntennaAxis,
                                     "One elevation row in azimuth order."),
        kTableField =
            list_schema(&kTableFieldRow,
                        2,
                        kMaximumAntennaAxis,
                        "Complex field [elevation][azimuth][real,imag]. Inline grid only."),
        kTableAzimuth = bounded_real_schema(-kPi, kPi, "Numeric azimuth node in radians."),
        kTableElevation =
            bounded_real_schema(-kPi / 2, kPi / 2, "Numeric elevation node in radians."),
        kTableAzimuthAxis = list_schema(&kTableAzimuth,
                                        2,
                                        kMaximumAntennaAxis,
                                        "Strictly increasing azimuth nodes. Inline grid only."),
        kTableElevationAxis = list_schema(&kTableElevation,
                                          2,
                                          kMaximumAntennaAxis,
                                          "Strictly increasing elevation nodes. Inline grid only."),
        kTableFrequency = bounded_real_schema(1,
                                              1e12,
                                              "Calibration frequency in hertz.",
                                              ParamDimension::frequency),
        kTableGain =
            bounded_real_schema(0, 1e12, "Linear overall power gain.", ParamDimension::power_gain),
        kTablePhaseCenterComponent =
            bounded_real_schema(0,
                                0,
                                "Coincident declared phase-center coordinate in meters.",
                                ParamDimension::length),
        kTablePhaseCenter =
            list_schema(&kTablePhaseCenterComponent, 3, 3, "Three zero phase-center coordinates.");
    constexpr ParamSchema kTablePath{
        .type = ParamType::string,
        .description = param_string(
            "Path of a curf.antenna_table JSON file holding azimuth_rad, elevation_rad, "
            "field_h and field_v. Give either this or those four fields inline.")};
    constexpr ParamSchema kTableCount = integer_schema(
        2,
        static_cast<std::int64_t>(kMaximumAntennaAxis),
        "Node count of one axis of a grid loaded as arrays (IAntennaTable::load_table). Give "
        "both counts instead of table_path and the inline grid.");
    constexpr ParamField kTableOutsideFields[] = {required("kind", &kTableOutsideMode),
                                                  required("h", &kTableComplex),
                                                  required("v", &kTableComplex)};
    constexpr ParamSchema kTableOutsideSchema =
        object_schema(kTableOutsideFields, "Constant field outside the closed angular grid.");
    constexpr ParamField kTableAntennaFields[] = {
        required("coordinate_system", &kTableCoordinate),
        required("field_unit", &kTableUnit),
        required("reference_frequency_hz", &kTableFrequency),
        optional("table_path", &kTablePath),
        optional("azimuth_count", &kTableCount),
        optional("elevation_count", &kTableCount),
        optional("azimuth_rad", &kTableAzimuthAxis),
        optional("elevation_rad", &kTableElevationAxis),
        optional("field_h", &kTableField),
        optional("field_v", &kTableField),
        required("outside", &kTableOutsideSchema),
        required("phase_center_body_m", &kTablePhaseCenter),
        optional("power_gain", &kTableGain, real_value(1)),
        optional("pattern_to_body", &kMountQuaternion, kIdentity)};
    constexpr ParamSchema kTableAntennaSchema = object_schema(
        kTableAntennaFields,
        "Finite single-frequency complex azimuth/elevation table; Cartesian bilinear fields.");

    // Propagation, synthesis and receiver.
    constexpr ParamSchema kEmpty{
        .type = ParamType::object,
        .description =
            param_string("No parameters; behavior comes from the registered type and any "
                         "required stage model bindings.")};
    constexpr ParamField kPropagationFields[] = {required("one_way_power_loss", &kOneWayPowerLoss)};
    constexpr ParamSchema kPropagationSchema =
        object_schema(kPropagationFields,
                      "Propagation with one constant one-way linear atmospheric power-loss ratio.");
    // The synthesize stage's engine settings, one schema for every domain:
    // the timeline's domain selects the engine. delay_sampling applies to
    // fast time only, so it has no default; intra-pulse velocity and the
    // opt-in direct path are refused in stepped FD.
    constexpr ParamField kSynthesisFields[] = {
        optional("delay_sampling", &kDelay),
        optional("motion", &kVelocityMotion, string_value("stop_and_hop")),
        optional("sum", &kSum, string_value("compensated_f64")),
        optional("direct_path", &kDirectPathSchema, boolean_value(false))};
    constexpr ParamSchema kSynthesisSchema = object_schema(
        kSynthesisFields,
        "Physical point synthesis in the bound timeline's domain: fast time (with a delay "
        "policy), stepped FD (stop-and-hop, SRP differential phase) or dechirped FMCW (LO * "
        "conj(RX) of each ramp). The TX loss comes from the timeline.");
    // Receiver effects, one schema each; curf.simulation.stage.receive lists them.
    constexpr Params kReceiverOffValues[] = {string_value("off")},
                     receiver_hardware_values[] = {string_value("hardware")},
                     receiver_rms_values[] = {string_value("rms")},
                     receiver_polynomial_values[] = {string_value("polynomial")},
                     receiver_table_values[] = {string_value("table")};
    constexpr ParamSchema
        kNoiseBandwidth = positive_real_schema(
            "Noise bandwidth B in hertz; greater than 0. Time domains only (default: the "
            "signal's sample rate); refused in stepped FD.",
            ParamDimension::frequency),
        phase_value = ParamSchema{.type = ParamType::real,
                                  .description = param_string("Phase angle in radians.")},
        quadratic_coefficient =
            ParamSchema{.type = ParamType::real,
                        .description = param_string("Phase in radians at u = +-1 from the u^2 "
                                                    "term (default 0).")},
        cubic_coefficient =
            ParamSchema{.type = ParamType::real,
                        .description = param_string("Phase in radians at u = 1 from the u^3 "
                                                    "term, odd in u (default 0).")},
        dc_component = ParamSchema{.type = ParamType::real,
                                   .description = param_string("Offset of one quadrature rail "
                                                               "in sqrt(W).")},
        interval_bound = ParamSchema{.type = ParamType::real,
                                     .description = param_string("Interval bound in seconds from "
                                                                 "the receive-window "
                                                                 "reference.")};
    constexpr ParamSchema
        kReceiverOffTag = enum_schema(kReceiverOffValues, 1, "No noise."),
        kReceiverHardwareTag = enum_schema(receiver_hardware_values, 1, "SI kTF noise."),
        kReceiverRmsTag = enum_schema(receiver_rms_values, 1, "Complex RMS noise."),
        kReceiverPolynomialTag =
            enum_schema(receiver_polynomial_values, 1, "Collection phase polynomial."),
        kReceiverTableTag =
            enum_schema(receiver_table_values, 1, "Imported collection phase screen."),
        kReceiverIds = list_schema(&kId,
                                   1,
                                   std::numeric_limits<std::int32_t>::max(),
                                   "Complete distinct original TX IDs in collection order; zero "
                                   "only for dechirped ramp indices."),
        kReceiverAngles = list_schema(&phase_value,
                                      1,
                                      std::numeric_limits<std::int32_t>::max(),
                                      "Complete original-ID phase angles in radians."),
        kReceiverPair = list_schema(&kScalar, 2, 2, "Finite [real,imag] components."),
        kDcPair = list_schema(&dc_component, 2, 2, "Additive [I, Q] offset in sqrt(W).");
    // Blank intervals are bounded only by their byte representation and the
    // payload and pool budgets. Adjacent half-open blanks are valid.
    constexpr ParamSchema
        kReceiverInterval = list_schema(
            &interval_bound,
            2,
            2,
            "Finite nonempty half-open [begin,end] seconds from the receive-window reference."),
        kReceiverBlanks =
            list_schema(&kReceiverInterval,
                        1,
                        static_cast<std::size_t>(INT64_MAX) / sizeof(TimeInterval),
                        "Sorted, disjoint hard blanks; adjacent intervals are valid."),
        kReceiverSetup_bytes = integer_schema(0,
                                              INT64_MAX,
                                              "Setup payload budget for the blank intervals; pool "
                                              "caps also apply.");
    constexpr ParamField kReceiverOffFields[] = {required("mode", &kReceiverOffTag)};
    constexpr ParamSchema kReceiverOff = object_schema(kReceiverOffFields, "No noise; loss only.");
    constexpr ParamField kReceiverHardwareFields[] = {
        required("mode", &kReceiverHardwareTag),
        optional("temperature_k", &kTemperature, real_value(290)),
        optional("noise_factor", &kNoiseFactor, real_value(1)),
        optional("noise_bandwidth_hz", &kNoiseBandwidth)};
    constexpr ParamField kReceiverRmsFields[] = {required("mode", &kReceiverRmsTag),
                                                 required("complex_rms_sqrt_w", &kComplexRms)};
    constexpr ParamSchema kReceiverHardware = object_schema(
                              kReceiverHardwareFields,
                              "Time domains take a positive bandwidth B (default: the signal's "
                              "sample rate); FD forbids B and takes the signal's noise bandwidth "
                              "(K / energy)."),
                          kReceiverRms = object_schema(
                              kReceiverRmsFields,
                              "RMS of the complete complex input-referred sample, sqrt(W).");
    constexpr ParamVariant kReceiverNoiseVariants[] = {
        {param_string("off"), &kReceiverOff},
        {param_string("hardware"), &kReceiverHardware},
        {param_string("rms"), &kReceiverRms}};
    constexpr ParamSchema kReceiverNoise{
        .type = ParamType::tagged_union,
        .description = param_string("Strict receiver noise selection."),
        .discriminator = param_string("mode"),
        .variants = kReceiverNoiseVariants,
        .variant_count = 3};
    constexpr ParamField kThermalNoiseFields[] = {
        optional("system_loss", &kSystemLoss, real_value(1)),
        required("noise", &kReceiverNoise)};
    constexpr ParamSchema kThermalNoiseSchema = object_schema(
        kThermalNoiseFields,
        "System loss 1/sqrt(L) on the signal, then complex Gaussian noise keyed by nominal TX "
        "ID, channel and sample under the run's RNG key.");

    constexpr ParamSchema kReceiverTxCount =
        integer_schema(1,
                       std::numeric_limits<std::int32_t>::max(),
                       "Number of consecutive original TX IDs from first_transmission_id.");
    constexpr ParamField kPhasePolynomialFields[] = {
        required("mode", &kReceiverPolynomialTag),
        optional("transmission_ids", &kReceiverIds),
        optional("first_transmission_id", &kId),
        optional("transmission_count", &kReceiverTxCount),
        optional("quadratic_rad", &quadratic_coefficient, real_value(0)),
        optional("cubic_rad", &cubic_coefficient, real_value(0))};
    constexpr ParamField kPhaseTableFields[] = {required("mode", &kReceiverTableTag),
                                                required("transmission_ids", &kReceiverIds),
                                                required("phase_rad", &kReceiverAngles),
                                                required("source_id", &string_schema)};
    constexpr ParamSchema kPhasePolynomial = object_schema(
                              kPhasePolynomialFields,
                              "quadratic u^2 + cubic u^3 with u in [-1, 1] across the collection. "
                              "The collection's TX IDs are exactly one of the transmission_ids "
                              "list or first_transmission_id F with transmission_count N (IDs F "
                              "to F + N - 1 in order)."),
                          kPhaseTable = object_schema(kPhaseTableFields,
                                                      "One literal phase per original TX ID.");
    constexpr ParamVariant kPhaseVariants[] = {{param_string("polynomial"), &kPhasePolynomial},
                                               {param_string("table"), &kPhaseTable}};
    constexpr ParamSchema kPhaseErrorSchema{
        .type = ParamType::tagged_union,
        .description = param_string("Residual phase per nominal transmission."),
        .discriminator = param_string("mode"),
        .variants = kPhaseVariants,
        .variant_count = 2};

    constexpr ParamField kGainFields[] = {required("gain", &kReceiverGain)};
    constexpr ParamSchema kGainSchema =
        object_schema(kGainFields, "Positive real voltage gain error on signal, noise and DC.");
    constexpr ParamField kIqFields[] = {
        optional("gain_i", &kRailGain, real_value(1)),
        optional("gain_q", &kRailGain, real_value(1)),
        optional("quadrature_error_rad", &kQuadratureError, real_value(0))};
    constexpr ParamSchema kIqSchema =
        object_schema(kIqFields, "TD only: positive rail gains; positive angle leaks I into Q.");
    constexpr ParamField kDcFields[] = {required("dc_sqrt_w", &kDcPair)};
    constexpr ParamSchema kDcSchema =
        object_schema(kDcFields, "TD only: additive [I, Q] offset in sqrt(W).");
    constexpr ParamField kCorrectionFields[] = {required("coefficient", &kReceiverPair),
                                                required("id", &string_schema)};
    constexpr ParamSchema kCorrectionSchema = object_schema(
        kCorrectionFields,
        "Nonzero complex correction multiplying every sample; not image calibration.");
    constexpr ParamField kGateFields[] = {required("receive_gate_s", &kReceiverInterval)};
    constexpr ParamSchema kGateSchema =
        object_schema(kGateFields,
                      "TD only: incident signal outside the gate is zeroed; noise stays.");
    constexpr ParamField kBlankFields[] = {required("blank_intervals_s", &kReceiverBlanks),
                                           optional("maximum_setup_bytes", &kReceiverSetup_bytes)};
    constexpr ParamSchema kBlankSchema =
        object_schema(kBlankFields, "TD only: samples inside the intervals become exact zero.");
  }  // namespace

  // Schema for a registration kind index; kinds 10 and 18 and unknown indices
  // use the strict empty-object schema.
  const ParamSchema& model_schema(std::size_t index) noexcept {
    if (index == 18) return kEmpty;
    const ParamSchema* schemas[] = {&timeline_schemas.tagged,
                                    &kLinearSchema,
                                    &kEmpty,
                                    &kWaveformSchema,
                                    &kEmpty,
                                    &kAntennaSchema,
                                    &kEmpty,
                                    &kPropagationSchema,
                                    &kEmpty,
                                    &kEmpty,
                                    &kEmpty,
                                    &kSampledKinematicsSchema,
                                    &kEmpty,
                                    &kTrackSchema,
                                    &kAnalyticAntennaSchema,
                                    &kPolarizedAntennaSchema,
                                    &kTableAntennaSchema,
                                    &kThermalNoiseSchema,
                                    &kEmpty,
                                    &kEmpty,
                                    &kGateSchema,
                                    &kPhaseErrorSchema,
                                    &kGainSchema,
                                    &kIqSchema,
                                    &kDcSchema,
                                    &kCorrectionSchema,
                                    &kBlankSchema,
                                    &kFmcwWaveformSchema,
                                    &kOscillationSchema};
    return index < std::size(schemas) ? *schemas[index] : kEmpty;
  }

  const ParamSchema& empty_schema() noexcept { return kEmpty; }

  const ParamSchema& synthesis_stage_schema() noexcept { return kSynthesisSchema; }
}  // namespace curf::scene::detail
