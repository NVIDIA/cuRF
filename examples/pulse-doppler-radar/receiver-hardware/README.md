# Receiver hardware

An X-band pulse-Doppler radar sees a strong near target (300 m, 100 m², 15 m/s)
and a weak far target (5 km, 1 m², −30 m/s). Three variants of the same scene
show what the optional receiver hardware effects of
`curf_receiver_hw_plugin` do:

| Variant | Receiver | What it shows |
| --- | --- | --- |
| `ideal.yaml` | thermal noise only | the reference |
| `adc.yaml` | `adc: {}` | the default ADC (14 bits, noise at 4 LSB) clips the near target, and the clipping spreads its power into spurious Doppler lines |
| `hardware.yaml` | `stc: {range_m: 1500}`, `filter: {}`, `adc: {}` | STC attenuates near ranges before the noise, so the near target stays below full scale; the far target is unchanged |

Every receiver hardware key takes an empty map for its defaults; only STC needs
a value, the range at which its attenuation ends. See the
[receiver hardware physics](../../../docs/physics/receiver-hardware.md) and the plug-in
[README](../../../src/simulator/plugins/receiver_hw/README.md).

## Run

From the repository root inside the development container:

```bash
python examples/pulse-doppler-radar/receiver-hardware/receiver_hardware.py \
    --sdk SDK_PREFIX --run RUN_NAME
```

The script runs the three variants with every plug-in installed in
`SDK_PREFIX` into `data/output/RUN_NAME/<variant>/` beneath this directory,
then writes `metrics.json` and one range-Doppler SVG per variant there and
prints a summary. `--analyze-only` analyzes an existing run again.

## Results

| Variant | Near target over noise | Worst Doppler spur at its range | Far target over noise | Clipped I / Q components |
| --- | --- | --- | --- | --- |
| ideal | 105.1 dB | −70.1 dBc | 36.1 dB | – |
| adc | 94.3 dB | −20.9 dBc | 36.0 dB | 1091 / 1094 |
| hardware | 80.9 dB | −68.3 dBc | 36.2 dB | 0 / 0 |

The ideal spur level is the 70 dB Chebyshev Doppler window. Clipping costs the
near target about 11 dB and raises its Doppler spurs to −21 dBc. With STC the
near target is 28 dB lower (the (300/1500)⁴ law at its range) and clean, and
the ADC's quantization noise costs the far target nothing measurable.
Clipped components are counted from the output: a clipped sample sits exactly
on a rail code, and the writer records the ADC step as the signal
description's `quantization_step`.
