<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Terrain

The terrain plug-in (`libcurf_terrain_plugin.so`) models a rural land scene for SAR. It
registers three models:

- `curf.terrain.surface` (`IEnvironmentModel` 1.0): a set of aligned raster layers
  (elevation, land cover, canopy, soil) on a square grid, generated procedurally on the GPU
  at prepare or imported from files, plus a table of vegetation instances.
- `curf.terrain.clutter` (`IScatteringMechanism` 1.1): turns the bound surface into
  diagonal HH/VV carriers: ground patches, canopy volume layers and tree trunk–ground double
  bounces, with terrain, crown, object and mesh shadowing, speckle and wind-driven motion.
- `curf.terrain.placement` (`IKinematics` 1.0): places a static object on the terrain
  (upright on the lowest ground under its footprint, or tilted to the fitted ground plane).

This page states the physics. Slots, ports and configuration are on
[the plug-in page](../../../reference/simulation/plugins/terrain.md). The internal-motion formulas are shared with
[land clutter](land-clutter.md) through the static library in `src/simulation/land/`.
Meshes placed on terrain and the ground bounces between meshes and terrain are on
[complex-scene scattering](complex-scene-scattering.md). How carriers become signal is on
[signal synthesis](signal-synthesis.md); SAR image formation is on
[SAR imaging](sar-imaging.md).

## What is modeled

**Frame and grid.** Layers are square cells in the local east-north-up scene frame (x east,
y north, meters from the run anchor). Cell $(i, j)$ has its center at
$\mathbf{o} + ((i + \tfrac12)L, (j + \tfrac12)L)$, with $\mathbf{o}$ = `origin_m` and $L$ =
`spacing_m` (0.25 to 1 m). The rectangle is 1 to 2000 m on a side and a whole number of
cells, at most 8000 cells per side. `georeference` is metadata only: it is written to the
layer manifest and does not change any computation.

**Layers** (`kLayerInfos`, `src/simulation/terrain/layers/layer_catalog.hpp`):

| Layer | Type | Unit | Read rule |
|---|---|---|---|
| `elevation` | f32 | m above the anchor | bilinear |
| `land_cover` | u8 | class id | nearest cell |
| `canopy_top` | f32 | m above the cell's ground, 0 = none | bilinear when the 4 stencil cells share one template, else nearest |
| `canopy_base` | f32 | m above the cell's ground | as `canopy_top` |
| `canopy_density` | f32 | fraction 0 to 1 | bilinear |
| `canopy_template` | u8 | 0 broadleaf, 1 conifer, 2 shrub, 3 hedgerow, 255 none | nearest cell |
| `soil_moisture` | f32 | m³/m³ | bilinear |
| `soil_rms_height` | f32 | m | bilinear |
| `soil_correlation_length` | f32 | m | bilinear |
| `row_direction` | f32 | rad from +x, NaN where no rows | nearest cell |
| `canopy_gain` | f32 | unit-mean factor, 1 where none | nearest cell |

Land-cover classes: 0 bare soil, 1 grass, 2 crop, 3 shrub, 4 broadleaf forest, 5 conifer
forest, 6 water, 7 road. The instance table holds one row per tree, shrub or hedgerow segment:
position, ground elevation, height, crown semi-axes and rotation, crown base, lean azimuth and
angle, trunk diameter, template and placement process.

**Import and export.** `layers_import` names a directory with a `layers.json` manifest and one
raw little-endian row-major file per layer. Any subset of layers (and the instance table) may
be imported; the rest is generated around them. The grid must equal the model's exactly.
`layers_export` writes every layer, the instance table and the manifest after prepare.

**Generator.** With nothing imported, prepare generates every layer on the GPU from `seed`
(`generate_layers`, `src/simulation/terrain/generator/generator.cu`), in this order: elevation,
water, forest stands, parcels, roads, parcel classes, crop row direction, water distance,
stand edges, vegetation placement and stamping, soil. The steps are:

- **Elevation:** a power-law Gaussian random field (equation below), scaled so its range
  is exactly `elevation_range_m`, centered on the anchor height.
- **Water:** with `river: true`, a 6 m wide river along the downstream end of the
  steepest-descent path from the highest cell, which stops at the first local minimum. The
  river takes at most 0.4 of the water area; when that budget is under 8 path steps there is
  no river (`src/simulation/terrain/generator/water.cu`). The rest of the water area is a lake
  filling the lowest cells to one level. Generated elevation is flattened under water.
- **Forest stands:** the highest cells of a smooth noise field biased toward valleys, gentle
  slopes and north-facing slopes, with the strength set by `terrain_preference`. The noise
  scale is `parcel_size_m` × (0.25 + 2.75 `forest_clumping`), at least 4 cells
  (`src/simulation/terrain/generator/stands.cu`).
- **Parcels:** a jittered Voronoi tessellation at `parcel_size_m`. Roads follow parcel
  boundaries at `road_width_m`. Parcels take bare soil, grass, crop or shrub so the class
  fractions match `land_cover.fractions`.
- **Vegetation:** instances from Poisson-disk stands, stand edges, riparian bands, hedgerows
  along parcel boundaries, and clustered isolated trees, copses and shrub clumps. Heights are
  log-normal around each template's nominal height with spatial correlation over
  `height_correlation_m`. Crowns are stamped into the canopy layers at 4 × 4 sub-points per
  cell.
- **Soil:** moisture from the mean plus noise, wetter in valleys and near water by
  `valley_wetness`; roughness per class and parcel. Values stay inside the model-validity
  prior: moisture 0.09 to 0.31 m³/m³, rms height 0.0025 to 0.029 m, correlation length 0.013
  to 0.097 m.

The output is deterministic for a given seed, GPU architecture and cuFFT version.

**Surface sampling.** Positions are FP64. Bilinear reads clamp the stencil so the edge cell's
value extends over the half-cell border band; points outside the rectangle read NaN. The
slope is the bilinear interpolation of cell-centered central differences, one-sided at the
border (`src/simulation/terrain/model/surface_sampling.cu`).

**Carriers** (`describe`, `src/simulation/terrain/mechanism/clutter_kernels.cu`). The clutter
region is a rectangle on the layer grid, sampled by a patch lattice of spacing $\Delta$, with
$L/\Delta$ a whole number:

- **Ground:** one carrier per patch at the patch center, at the bilinear elevation. Area is
  the slope-corrected patch area. $\sigma^0$ comes from the class of the nearest cell, at the
  local incidence angle measured from the slope normal, with the bilinear soil moisture and
  rms height.
- **Canopy:** `canopy_layers` carriers per patch whose center has a crown (template ≠ 255,
  top > base, density > 0). Each is placed at a keyed uniform random point inside the patch
  cell and inside its layer's height slab. Each carries a volume backscatter
  $\sigma_v V g$, with $g$ the cell's `canopy_gain`.
- **Trunk:** one carrier per broadleaf or conifer instance with a trunk, at the stem base. It
  carries the trunk–ground double bounce of a finite cylinder over the local soil.
- Carriers have velocity 0. Labels: ground carries the land class and the patch index;
  canopy carries the component, layer and template; trunks carry the template and the
  instance id, with `bounce_order = 2`.
- **Automatic patch spacing:** with `patch_spacing_m` absent, bind sets
  $\Delta = L/\lceil L/(c/2B)\rceil$ from the largest waveform bandwidth $B$ (which must be
  above 0). Prepare then computes $L/\lceil L/\min(c/2B,\ \lambda/2\Delta\theta)\rceil$, with
  $\Delta\theta$ the angle at the region center ($z = 0$) between the first and last planned
  transmitter positions and $\lambda$ at the timeline carrier; if that is finer than the bound
  $\Delta$, the run is refused and `patch_spacing_m` must be given (`bind_spacing`,
  `src/simulator/plugins/terrain/mechanism/clutter_mechanism.cpp`).

**Shadowing.** For each carrier and transmit row, a ray march from the carrier's visibility
point toward the transmitter (`march`, `clutter_kernels.cu`):

- Samples are taken every $L/2$ horizontally. The march stops at the transmitter, above the
  highest surface or object, or outside the layer rectangle.
- A sample more than 0.01 m below the bilinear elevation, or below an object top, makes the
  carrier dark (transmissivity 0).
- A sample inside a crown (strictly between ground + base and ground + top) adds that
  template's extinction to the optical depth; transmissivity is the two-way Beer–Lambert
  factor. Crowns under an object footprint add nothing.
- Visibility points: ground at the patch, canopy at its dithered point, trunk at mid-trunk
  (base + half the crown base height).
- Box objects (from `curf.terrain.placement`) are opaque prisms rasterized onto the layer
  grid. Ground, canopy and trunk carriers under a box footprint are removed; under a mesh
  object's footprint only canopy and trunks are removed.
- Bound meshes (`meshes` slot) also shadow: a carrier is dark in a row when the segment from
  its visibility point to the row's transmitter meets a posed mesh. This uses the
  complex-scene mesh occlusion and needs a build with OptiX. Meshes are static, posed at time
  0 of the collection epoch.
- The test runs at knots of absolute GPS time: each row uses the nearest knot $k\tau$ and
  its own transmitter position extrapolated linearly to it, $\mathbf{x}_{tx} + \mathbf{v}_{tx}(k\tau - t)$,
  rounded to a $2^{-20}$ m grid, so rows that share a knot share the test
  (`visibility_interval_ns`; 0 tests every pulse). With the key absent, $\tau$ is set at
  prepare so a shadow edge moves less than half a patch between knots.

**Speckle and motion.**

- Ground and canopy carriers get one complex Gaussian speckle draw each, keyed by (seed,
  component, patch, layer), fixed in time and shared by HH and VV.
- Crop and shrub ground carriers and all canopy carriers carry Billingsley wind motion at
  `wind_mps`, as a sum of 16 keyed phasors.
- Trunks have no speckle and no motion; their VV amplitude is negated (co-pol phase π).

**Water.** Water cells use empirical ocean model functions at the clutter's `wind_mps`,
averaged over wind direction, and ignore the soil layers.

**Receive culling.** On timelines other than stepped FD, for each row, carriers whose
two-way delay $2|\mathbf{x} - \mathbf{x}_{tx}|/c$ falls outside the receive window (widened by
one sample step plus 2 m/$c$ on each side) get amplitude 0; stepped-FD (SAR) timelines get no
delay culling. With
`footprint_radius_m`, only carriers within that horizontal distance of each window's SAR
scene reference point are kept; a row that is no window's nominal transmission keeps every
carrier.

**Radar materials.** The surface model also answers per-point material queries (complex
permittivity and rms height) for multi-bounce ray tracing with
`curf.complex_scene.scene_sbr`: Dobson soil on classes 0 to 5, dry asphalt on roads, fresh
water on water (`reflectivity_kernel`, `src/simulation/terrain/model/surface_reflectivity.cu`).
These queries accept 1.4 to 18 GHz.

## What is not modeled

- Only C band (4 to 8 GHz) and X band (8 to 12 GHz) clutter. Tables are built at 9.65 GHz and
  5.405 GHz; $\sigma^0$ does not change with the carrier inside a band.
- No cross-polarization: carriers are diagonal $[S_{hh}, S_{vv}]$, and a SAR run needs
  polarized antennas.
- No texture beyond speckle per carrier: spatial texture comes from the explicit geometry
  (crowns, slopes, classes, `canopy_gain`).
- No terrain motion: the surface is static in time, and water is static.
- No layover handling beyond the geometry: layover arises because carriers sit at their true
  heights.
- No ground bounce from terrain to objects in this mechanism; that is
  `curf.complex_scene.scene_sbr`'s job, with this surface bound as its `surface`.
- No Earth curvature.
- No real DEM or land-cover import tooling; any layer can still be supplied as a raw raster.
- The correlation-length layer is generated and stored but does not enter $\sigma^0$.
- `spectral_moments` of the surface model are not supported.

## Equations

**Height spectrum** (`SpectralField::synthesize_power_law`,
`src/simulation/terrain/generator/spectral_field.cu`; `scale_kernel`,
`src/simulation/terrain/generator/elevation.cu`). White Gaussian noise is filtered in the
wavenumber domain by

```math
G(k) = \left(1 + \frac{k^2}{k_c^2}\right)^{-\beta/4}, \quad 0 < k \le k_N, \qquad k_c = \frac{2\pi}{L_c}
```

then scaled to the requested range:

```math
h = R\,\frac{v - v_{min}}{v_{max} - v_{min}} - \frac{R}{2}
```

- $G$: amplitude gain, dimensionless; $k$: horizontal wavenumber, rad/m; $k_N$: Nyquist
  wavenumber, rad/m; the zero mode and modes above $k_N$ are 0.
- $\beta$: `terrain.roughness`, dimensionless (power spectrum $\propto (1 + k^2/k_c^2)^{-\beta/2}$).
- $L_c$: `terrain.rolloff_length_m`, m; $R$: `terrain.elevation_range_m`, m.
- $v$: filtered field, dimensionless; $h$: elevation, m. The field is periodic over the grid.

Style presets set ($\beta$, $L_c$, $R$): flat (4, 1000 m, 10 m), rolling (5, 1000 m, 45 m),
hilly (4.5, 500 m, 100 m).

**Ground patch area and local incidence** (`describe`, `local_incidence`,
`clutter_kernels.cu`):

```math
A = \Delta^2\sqrt{1 + s_x^2 + s_y^2}, \qquad
\cos\theta_l = \frac{\mathbf{n}\cdot(\mathbf{x}_{tx} - \mathbf{x})}{|\mathbf{n}|\,|\mathbf{x}_{tx} - \mathbf{x}|},\quad \mathbf{n} = (-s_x, -s_y, 1)
```

- $A$: patch area, m²; $\Delta$: patch spacing, m; $s_x, s_y$: surface slopes, dimensionless.
- $\theta_l$: local incidence angle, rad; $\mathbf{x}$: carrier position, m;
  $\mathbf{x}_{tx}$: transmitter position, m.

**Carrier powers** (`powers`, `clutter_kernels.cu`), per polarization $p \in \{hh, vv\}$:

```math
|S_p|^2_{ground} = \sigma^0_p(\theta_l, m_v, s)\,A\,T_p, \qquad
|S_p|^2_{canopy} = \sigma_{v,p}\,V\,g\,T_p, \qquad V = \Delta^2\,\rho\,\frac{z_{top} - z_{base}}{n}
```

- $\sigma^0_p$: ground backscatter coefficient, m²/m²; $m_v$: soil moisture, m³/m³; $s$: soil
  rms height, m.
- $T_p$: two-way transmissivity (below), dimensionless.
- $\sigma_{v,p}$: canopy volume backscatter, m²/m³; $V$: layer volume, m³; $g$:
  `canopy_gain`, dimensionless; $\rho$: `canopy_density`, dimensionless; $z_{top}, z_{base}$:
  crown top and base above ground, m; $n$: `canopy_layers`.

The carrier amplitude is $\sqrt{|S_p|^2}$ times the speckle $X$ and, when the carrier moves,
the motion factor $m(t)$. A NaN or non-positive power gives amplitude 0.

**Trunk–ground double bounce** (`powers`, `clutter_kernels.cu`):

```math
|S_p|^2_{trunk} = 4\,k\,a\,h_b^2\,\sqrt{|\mathbf{w}|^2 - (\mathbf{u}\cdot\mathbf{w})^2}\;
\operatorname{sinc}^2\!\bigl(k\,h_b\,\mathbf{u}\cdot\mathbf{w}\bigr)\;\Gamma_p(\theta_l)\;T_p,
\qquad \mathbf{w} = \hat{\mathbf{r}} - (\hat{\mathbf{r}}\cdot\hat{\mathbf{n}})\hat{\mathbf{n}}
```

- $k$: wavenumber $2\pi f/c$, rad/m; $a$: trunk radius, m; $h_b$: crown base height (the
  trunk length), m.
- $\hat{\mathbf{r}}$: unit vector from the stem base to the transmitter; $\hat{\mathbf{n}}$:
  unit ground normal at the stem; $\mathbf{u}$: unit stem axis from the instance's lean.
- $\operatorname{sinc} x = \sin x / x$; $\Gamma_p$: coherent ground reflectivity (below),
  dimensionless. The power is 0 when $\hat{\mathbf{r}}\cdot\hat{\mathbf{n}} \le 0$.
- For a vertical stem on flat ground this reduces to $4kah_b^2\sin\theta\,\Gamma_p$.

**Two-way transmissivity** (`march`, `clutter_kernels.cu`):

```math
T_p = \exp\!\Bigl(-2\,\Delta s\sqrt{1 + m^2}\sum_i \kappa_{p,i}\Bigr)
```

- $\Delta s = L/2$: horizontal step, m; $m$: rise of the ray per horizontal meter,
  dimensionless.
- $\kappa_{p,i}$: one-way power extinction of the crown template at sample $i$, Np/m (0
  outside crowns). $T_p = 0$ when the ray passes below the terrain or an object top.

**Soil permittivity** (`dobson_permittivity`, `src/simulation/terrain/physics/surface_models.cuh`).
Loam with sand $S$ = 0.40, clay $C$ = 0.20, bulk density $\rho_b$ = 1.4 g/cm³, specific density
$\rho_s$ = 2.66 g/cm³, 20 °C, $\alpha$ = 0.65:

```math
\varepsilon' = \Bigl[1 + \tfrac{\rho_b}{\rho_s}(\varepsilon_s^{\alpha} - 1) + m_v^{\beta'}\varepsilon_{fw}'^{\,\alpha} - m_v\Bigr]^{1/\alpha},
\qquad
\varepsilon'' = m_v^{\beta''/\alpha}\,\varepsilon''_{fw}
```

```math
\varepsilon_s = (1.01 + 0.44\rho_s)^2 - 0.062,\quad
\beta' = 1.2748 - 0.519S - 0.152C,\quad
\beta'' = 1.33797 - 0.603S - 0.166C
```

```math
\varepsilon'_{fw} = \varepsilon_\infty + \frac{\varepsilon_{w0} - \varepsilon_\infty}{1 + x^2},\quad
\varepsilon''_{fw} = \frac{x(\varepsilon_{w0} - \varepsilon_\infty)}{1 + x^2} + \frac{\sigma_{eff}}{2\pi\varepsilon_0 f}\,\frac{\rho_s - \rho_b}{\rho_s m_v},\quad
x = 2\pi f\tau
```

- $\varepsilon', \varepsilon''$: real part and loss term of the relative permittivity
  $\varepsilon = \varepsilon' - j\varepsilon''$, dimensionless; $\varepsilon'' \ge 0$
  ([conventions](../../../reference/simulation/conventions.md)). `dobson_permittivity` returns the pair
  $(\varepsilon', \varepsilon'')$ with the loss term positive; the surface model negates it,
  so `ISurfaceReflectivity::reflectivity` reports $\operatorname{Im}\varepsilon = -\varepsilon''$
  (`src/simulation/terrain/model/surface_reflectivity.cu`). The power reflectivities below do not
  depend on that sign.
- $\varepsilon_{w0} = 88.045 - 0.4147T + 6.295\times10^{-4}T^2 + 1.075\times10^{-5}T^3$ and
  $2\pi\tau = 1.1109\times10^{-10} - 3.824\times10^{-12}T + 6.938\times10^{-14}T^2 - 5.096\times10^{-16}T^3$ s,
  with $T$ = 20 °C; $\varepsilon_\infty$ = 4.9.
- $\sigma_{eff} = -1.645 + 1.939\rho_b - 2.25622S + 1.594C$, S/m; $\varepsilon_0$: vacuum
  permittivity, F/m; $f$: frequency, Hz.

**Fresnel and bare soil (Oh 1992)** (`fresnel`, `nadir_reflectivity`, `oh1992`,
`surface_models.cuh`):

```math
R_v = \frac{\varepsilon\cos\theta - \sqrt{\varepsilon - \sin^2\theta}}{\varepsilon\cos\theta + \sqrt{\varepsilon - \sin^2\theta}},\quad
R_h = \frac{\cos\theta - \sqrt{\varepsilon - \sin^2\theta}}{\cos\theta + \sqrt{\varepsilon - \sin^2\theta}},\quad
\Gamma_0 = \left|\frac{1 - \sqrt{\varepsilon}}{1 + \sqrt{\varepsilon}}\right|^2
```

```math
p = \Bigl[1 - \bigl(\tfrac{2\theta}{\pi}\bigr)^{1/(3\Gamma_0)} e^{-ks}\Bigr]^2,\qquad
\sigma^0_{vv} = 0.7\bigl[1 - e^{-0.65(ks)^{1.8}}\bigr]\cos^3\theta\,\frac{|R_v|^2 + |R_h|^2}{\sqrt{p}},\qquad
\sigma^0_{hh} = p\,\sigma^0_{vv}
```

- $\theta$: incidence angle, rad; $\varepsilon$: complex soil permittivity; $k$: wavenumber at
  the band's table frequency, rad/m; $s$: rms height, m. The correlation length is not used.

**Vegetated ground (water-cloud model)** (`water_cloud_sigma0`, `surface_models.cuh`), for
grass, crop and shrub:

```math
\sigma^0 = A\,V\cos\theta\,(1 - \tau^2) + \tau^2\,\sigma^0_{soil},\qquad \tau^2 = \exp\!\left(-\frac{2BV}{\cos\theta}\right)
```

- $A$, $B$: model parameters, dimensionless; $V$: vegetation descriptor (grass 0.65, crop and
  shrub 0.75), dimensionless; $\sigma^0_{soil}$: the Oh 1992 value, m²/m².
- $B$ = 0.5513 at both bands. $A$ at C band = 0.0950. $A$ at X band: grass HH 0.08774, grass
  VV 0.03030, crop and shrub HH 0.19045, crop and shrub VV 0.20083.

**Class to model** (`surface_of`, `src/simulation/terrain/physics/sigma0_tables.hpp`): bare
soil, the ground under both forests and roads use Oh 1992; grass, crop and shrub use the
water-cloud model. Roads use a fixed smooth state ($s$ = 0.0015108 m, $m_v$ = 0.1624) and
ignore the soil layers.

**X-band calibration correction** (`calibration_delta`, `delta_db`, `sigma0_tables.hpp`),
added to $\sigma^0$ in dB at lookup, X band only, for bare soil HH and VV and grass VV:

```math
\Delta(\theta) = a_0 + a_1 x + a_2 x^2\ \text{dB},\qquad x = \frac{\operatorname{clamp}(\theta, 20°, 60°) - 40°}{20°}
```

| Class, pol | $a_0$ | $a_1$ | $a_2$ |
|---|---|---|---|
| bare soil HH | −1.42950 | −1.81336 | 2.41450 |
| bare soil VV | −2.01850 | 1.20750 | 1.33564 |
| grass VV | −2.43861 | 1.23890 | 3.91038 |

The correction applies to the bare-soil class only, not to forest ground or roads, which use
the same Oh 1992 table.

**Water** (`water_empirical_sigma0` and `tsx_ratio` in
`src/simulation/terrain/physics/water_models.cuh`, with `cmod5n`, `xmod2` and `mouche_ratio` from the
SDK's internal water-model header shared with the sea-clutter plug-in). VV from XMOD2 at X band and CMOD5.N at C band
at wind speed $U_{10}$ = `wind_mps`; HH = VV / PR; averaged in linear units over 720
wind-to-look angles $\phi$:

```math
\text{X: } PR = \left(\frac{1 + 2\tan^2\theta}{1 + 1.65\tan^2\theta}\right)^2,\qquad
\text{C: } PR = C_0 + C_1\cos\phi + C_2\cos 2\phi
```

- $C_0, C_1, C_2$ come from the upwind, crosswind and downwind fits
  $P(\theta) = A e^{B\theta_{deg}} + C$: upwind $6.50704\times10^{-3}e^{0.128983\theta} + 0.992839$,
  crosswind $7.82194\times10^{-3}e^{0.121405\theta} + 0.992839$, downwind
  $5.98416\times10^{-3}e^{0.140952\theta} + 0.992885$; $C_0 = (u + d + 2c)/4$, $C_1 = (u - d)/2$,
  $C_2 = (u + d - 2c)/4$.
- Validity: X 20° to 45°; C VV 18° to 65°; C HH 18° to 43°. Up to 10° beyond, $\sigma^0$ in
  dB is extended linearly with the edge slope; beyond that it is NaN and the carrier
  amplitude is 0.

**Canopy volume terms** (`canopy_kernel`, `forest_gamma_ref_db`,
`src/simulation/terrain/physics/sigma0_tables.cu`):

```math
\text{broadleaf, conifer: } \kappa_{dB} \approx 0.45\,f_{GHz}^{0.284},\quad \sigma_v = 2\kappa\,\gamma_{ref};\qquad
\text{shrub, hedgerow: } \kappa = \frac{BV}{d},\quad \sigma_v = 2\kappa\,A\,V
```

- $\kappa_{dB}$: one-way extinction, dB/m. The code uses the fixed values X 0.857 and C 0.727
  dB/m, the law evaluated at 9.65 and 5.405 GHz to within 5e-4 dB/m; a carrier elsewhere in
  the band uses the same value. $\kappa$: the same in Np/m ($\kappa = \kappa_{dB}\ln 10/10$).
- $\gamma_{ref}$: closed-forest gamma, linear. At X: the mean over 20° to 60° of
  $\sigma^0_{dB} - 10\log_{10}\cos\theta$ for the handbook "trees" curve. At C: −6.47 dB for
  both polarizations.
- $d$ = 2 m: shrub crown depth; $A$, $B$, $V$: the crop water-cloud values.
- With these, a deep closed canopy has $\sigma^0 \to \gamma_{ref}\cos\theta$.

**Coherent ground reflectivity for trunks** (`coherent_reflectivity`,
`src/simulation/terrain/physics/sigma0_tables.hpp`):

```math
\Gamma_p = |R_p(\theta, \varepsilon(m_v))|^2 \exp\!\bigl(-4k_b^2s^2\cos^2\theta\bigr)
```

- $k_b$: wavenumber at the band's table frequency (9.65 or 5.405 GHz), rad/m, not the row's
  carrier; $\varepsilon(m_v)$ is interpolated linearly between the table's moisture nodes.
  Soil values outside the prior give NaN, so the trunk amplitude is 0.

**Table lookup.** $\sigma^0$ tables are built in FP64 at prepare and stored in FP32 dB on
axes incidence 0° to 89° in 0.5° steps, moisture 0.09 to 0.31 in 0.01 steps, and 64 steps
uniform in $\ln s$ over 0.0015 to 0.029 m; lookup is trilinear in dB. Incidence above 89° is
held at 89°; above 90° the power is 0. Soil classes outside the prior return NaN.

**Billingsley motion** (`row_state_kernel`, `carriers_kernel`, `clutter_kernels.cu`):

```math
m(t) = \sqrt{\frac{r}{1+r}} + \sqrt{\frac{1}{1+r}}\,\frac{1}{\sqrt{16}}\sum_{k=1}^{16}\exp\!\Bigl(j2\pi\bigl(\tfrac{2f}{c}v_k t + \phi_k\bigr)\Bigr)
```

- $r$, $\beta$ and the Laplace draws $v_k$ are those of [land clutter](land-clutter.md#equations),
  with $r$ rescaled to each row's carrier $f$ by $(f/f_{ref})^{-1.21}$; $t$: time from the
  motion reference epoch, s: `motion_reference_epoch_gps_ns` when it is set, otherwise the
  collection epoch.

**Visibility interval** (`derive_interval`,
`src/simulator/plugins/terrain/mechanism/clutter_mechanism.cpp`), when `visibility_interval_ns` is
absent:

```math
\tau_{bound} = \frac{\Delta\,H'}{2\,h_{max}\bigl(v_h + (\rho_{max}/H')|v_z|\bigr)}
```

- $H'$: lowest planned transmitter altitude minus the highest surface, m; $h_{max}$: highest
  surface minus lowest elevation, m; $v_h$, $v_z$: largest horizontal and vertical platform
  speed, m/s; $\rho_{max}$: largest horizontal distance from a planned transmitter to a
  region corner, m.
- $\tau$ is the largest $2^a5^b$ ns ($a, b \le 9$) not above $\tau_{bound}$; 1 s with no
  relief; 0 (every pulse tested) when $\tau_{bound}$ is below 1 ns.

**Placement** (fits in `src/simulation/terrain/placement/terrain_fit.cu`, attitude in
`src/simulator/plugins/terrain/placement/placement_model.cpp`). Upright: the base is the exact minimum
of the bilinear elevation over the closed footprint. Conform: an unweighted least-squares
plane $z = c_0 + bu + cv$ on a lattice over the footprint ($u$ along the body x axis, $v$
across) gives pitch $= -\arctan b$ and roll $= \arctan(c/\sqrt{1 + b^2})$, applied after the
heading (yaw, then pitch, then roll). The pose is static.

## Sources

The code names most of these by author and year only; no titles are given where the code
and its reference files give none.

1. Dobson et al., 1985: the semi-empirical soil permittivity (mixing) model and its
   coefficients. Used in `dobson_permittivity`.
2. Ulaby and Long, 2014, eq. 4.68: Stogryn's static permittivity and relaxation
   time of water. Used in `dobson_permittivity`.
3. Oh, Sarabandi and Ulaby, 1992: the bare-surface model ($p$ and $\sigma^0_{vv}$). Used in
   `oh1992`.
4. Attema and Ulaby, 1978: the water-cloud form. Used in `water_cloud_sigma0`.
5. Baghdadi et al., 2017: C-band water-cloud parameters $A$ = 0.0950 and $B$ = 0.5513. Used in
   `water_cloud`.
6. F. T. Ulaby and M. C. Dobson, *Handbook of Radar Scattering Statistics for Terrain*, Artech
   House, 1989, as digitized from S. Salie, "Site Specific Radar Coverage and Land Clutter
   Modelling", M.Eng. minor dissertation, University of Cape Town, 2016, Fig. 3.5: the X-band
   "trees" curve for $\gamma_{ref}$ (`forest_gamma_ref_db`) and the class means the
   calibration was fitted to (`tests/terrain/references/ulaby_dobson_x_band_salie2016.csv`).
7. R. K. Hawkins et al., "Stability of Amazon Backscatter at C-band: Spaceborne Results from
   ERS-1/2 and RADARSAT-1", 1999, Fig. 9: C-band forest $\gamma$ = −6.47 dB. Used in
   `forest_gamma_ref_db` (reference file `tests/terrain/references/forest_c_band_hawkins.csv`).
8. Weissberger, 1982: foliage attenuation $0.45 f_{GHz}^{0.284}$ dB/m for depths below 14 m.
   Used for the constants in `canopy_kernel`.
9. Hersbach, 2008, ECMWF Technical Memorandum 554, Table 1: CMOD5.N. Used in `cmod5n`.
10. Li and Lehner, 2014, *IEEE Transactions on Geoscience and Remote Sensing* 52(5), eqs. A1
    to A13 and Table A (XMOD2), and eq. 8 with Table I (the X-band polarization ratio in the
    form of Thompson et al. 1998). Used in `xmod2` and `tsx_ratio`.
11. Mouche et al., 2005, NWP SAF report NWPSAF-KN-VS-009, eqs. 4 to 6 and Table 1: the C-band
    polarization ratio. Used in `mouche_ratio`.
12. ITU-R Recommendation P.2040: dry asphalt, $\varepsilon'$ = 5.0, $\sigma$ = 0.0534 S/m.
    Used in `reflectivity_kernel`.
13. J. B. Billingsley, "Low-Angle Radar Land Clutter", 2002, as reproduced in J. J. Strydom,
    M.Eng. thesis, University of Cape Town, 2012, eqs. (25) to (28): internal motion. Used
    through `billingsley_internal_motion` and `billingsley_ac_velocity`.

## Parameters

The physics parameters of `curf.terrain.clutter` and the physics-relevant parameters of
`curf.terrain.surface`, from `curf-run --describe` and the parsing code in
`src/simulator/plugins/terrain/mechanism/clutter_schema.cpp` and
`src/simulator/plugins/terrain/model/surface_params.cpp`. Every key of all three models is on
[the plug-in page](../../../reference/simulation/plugins/terrain.md).

`curf.terrain.clutter`:

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `seed` | integer | none | 1 | ≥ 0 | Key of speckle, canopy dither and motion draws |
| `region.origin_m`, `region.extent_m` | 2 numbers each | m | required | on the layer grid, inside the terrain, extent > 0 | Clutter rectangle |
| `patch_spacing_m` | number | m | auto (see Equations) | $L$ divided by a whole number | Patch spacing $\Delta$ |
| `canopy_layers` | integer | none | 2 | 1 to 8 | Canopy carriers per canopy patch |
| `components.ground`, `.canopy`, `.trunk` | boolean | none | true | | Emit that carrier type |
| `components.shadow` | boolean | none | true | | Off: transmissivity 1 for every carrier |
| `components.motion` | boolean | none | true | | Off: every carrier static |
| `wind_mps` | number | m/s | 4 | 2 to 20 | Billingsley motion and water $\sigma^0$ |
| `visibility_interval_ns` | integer | ns | auto | ≥ 0 | Shadow knot interval $\tau$; 0 tests every pulse |
| `footprint_radius_m` | number | m | none (off) | > 0 | Keep carriers within this distance of each window's scene reference point |
| `max_tile_carriers` | integer | none | 4194304 | ≥ 1 | Largest carrier sub-batch |
| `max_trunks` | integer | none | ⌈region area / 4 m²⌉ | ≥ 0 | Trunk capacity; more trunks are refused |
| `max_block_rows` | integer | none | 16 | 1 to 2²⁰ | Largest block in transmit rows |

`curf.terrain.surface` (physics-relevant keys):

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `spacing_m` | number | m | 0.5 | 0.25 to 1 | Layer cell size $L$; march step $L/2$ |
| `origin_m`, `extent_m` | 2 numbers each | m | [−1000, −1000], [2000, 2000] | each side 1 to 2000, whole cells | Layer rectangle |
| `preset` | string | none | `rolling_mixed` | `flat_farmland`, `rolling_mixed`, `hilly_forest` | Terrain, land-cover and soil defaults |
| `terrain.elevation_range_m` | number | m | style value | (0, 2000] | $R$ |
| `terrain.roughness` | number | none | style value | 2 to 8 (warns below 4) | $\beta$ |
| `terrain.rolloff_length_m` | number | m | style value | > 0 | $L_c$ |
| `soil.moisture_mean` | number | m³/m³ | 0.2 | 0.09 to 0.31 | Mean soil moisture |
| `soil.valley_wetness` | number | none | 0.5 | 0 to 1 | Extra moisture in valleys and near water |
| `soil.rms_height_m` | [low, high] | m | [0.005, 0.02] | inside [0.0025, 0.029] | Soil rms height range |
| `soil.correlation_length_m` | [low, high] | m | [0.02, 0.08] | inside [0.013, 0.097] | Stored; not used by $\sigma^0$ |
| `templates.crown_scale` | number | none | 1 | 0.5 to 2.5 | Crown diameter factor of trees |
| `templates.foliage_variation.tree_db` | number | dB | 3.5 | 0 to 10 | Per-tree `canopy_gain` spread |
| `templates.foliage_variation.clump_db` | number | dB | 2 | 0 to 10 | Within-crown `canopy_gain` spread |
| `templates.foliage_variation.clump_scale_m` | number | m | 1 | 0.25 to 10 | Clump noise lattice |

## Validated range and results

The results below are values the named ctest tests measure or bounds they assert.

**Surface physics against references.**

- `terrain.physics_reference.class_means_reference`: bare-soil X-band class means with the
  calibration correction lie within 0.10 dB of the handbook values (HH at 20° to 60°, VV at
  20° to 50°, where the handbook VV curve ends; tolerance 1.75 to 1.9 dB). Grass X HH, which
  has no correction, lies within 1.54 dB (largest at 20°; tolerance 2.0 dB).
- `terrain.physics.class_means`: the GPU class means agree with the FP64 host means within
  0.0014 dB (tolerance about 0.006 dB).
- `terrain.physics_reference.closed_canopy_reference`: closed broadleaf canopy against the
  handbook "trees" curve at X band: HH within 0.59 dB, VV within 1.21 dB (both largest at
  20°); at C band against the Amazon reference within 0.03 dB.
- `terrain.physics_reference.canopy_terms_reference`: $\gamma_{ref}$ at X is −10.017 dB (HH)
  and −10.292 dB (VV); $\sigma_v$ for broadleaf and conifer is 0.03931 m²/m³ (X HH),
  0.03690 m²/m³ (X VV) and 0.07547 m²/m³ (C); for shrub and hedgerow 0.05906, 0.06228 and
  0.02946 m²/m³, with $\kappa$ = 0.898 dB/m.
- `terrain.physics_reference.dielectric`: Stogryn's static permittivity of water at 20 °C is
  80.089 against 80.103 (Malmberg and Maryott), tolerance 0.03. Dobson soil at X band:
  $\varepsilon$ = 5.49 − j0.72 at $m_v$ = 0.09 and 15.52 − j4.93 at $m_v$ = 0.31 (the test
  prints the loss terms $\varepsilon''$ = 0.72 and 4.93 as positive numbers).
- `terrain.physics_reference.water_reference`: the test's own copy of XMOD2
  (`tests/sea_clutter/published_references.hpp`, not the plug-in's `xmod2`) against nine
  points read from the model's published figure, within 0.07 dB (tolerance 0.15 dB); the
  plug-in's linear-in-dB extension beyond the validity edges and NaN beyond it.

**Mechanism.**

- `terrain.mechanism.ground_power`: mean $|S|^2/(\sigma^0 A)$ = 0.9955 to 1.0110 over the
  classes (flat, X HH; tolerance 0.028); speckle second moment $E[X^2]/E[X]^2$ =
  1.9996 against 2 for an exponential law (tolerance 0.0156); $|\arg(S_{hh}S_{vv}^*)| \le$
  1.4e-7 rad (tolerance 1e-5 rad).
- `terrain.mechanism.trunk_ground`: trunk power against $4kah_b^2\sin\theta\,\Gamma_p$ at X
  and C band, 30° and 50°, within 1.0e-6 relative (tolerance 0.01002).
- `terrain.mechanism.tree_shadow`: the far edge of a cylinder crown's shadow is at 19.625 m
  against $h\tan\theta + R$ = 19.825 m (tolerance 0.48 m); a spheroid crown 17.625 m against
  17.640 m (tolerance 1 m).
- `terrain.mechanism.canopy_transmissivity`: transmissivity through a crown matches
  Beer–Lambert within the march discretization bound.
- `terrain.mechanism.ridge_shadow`: of 8064 carriers clearly behind a ridge, none has power;
  of 19,456 clearly visible carriers, none changed.
- `terrain.objects.shadow_length`: a 10 × 10 × 12 m box casts a 14 m shadow against the
  expected 14.42 m (tolerance 1.25 m); carriers on the radar side and beyond the shadow are
  bitwise equal to the run without the box.
- `terrain.mechanism.closed_canopy`: a closed broadleaf canopy at X band, 25°, gives
  −9.90 dB (HH) against −9.99 dB for the handbook "trees" curve (tolerance 2.8 dB).
- `terrain.mechanism.vegetation_doppler`: at 4 m/s and 9.65 GHz ($\beta$ = 6.98323 s/m,
  $r$ = 1.05581), the crop autocorrelation matches Billingsley over lags 1 to 64 within 0.34
  of the allowed 5 standard errors + 0.002; mean power with motion over without is 1.0001.
- `terrain.mechanism_reference.billingsley`: $\beta$ = 23.009368, 6.744882 and 4.351405 s/m
  at 1, 10 and 60 mph; $r$ = 0.9415329 at 10 mph, 9.2 GHz.

**Generator.**

- `terrain.elevation.rolling` (16 seeds, 2000 × 2000 cells at 1 m): elevation range exactly
  45 m; mean rms slope 0.0768 against 0.0770; mean relief per km 35.37 m against 34.91 m
  (tolerance 2.04 m).
- `terrain.generator.land_cover`: class fractions within 0.0010 of their targets (seed 201);
  soil layers inside the prior on every soil cell.

## Limits

- Clutter bands: C [4, 8) GHz and X [8, 12) GHz; every row's carrier must stay in the band
  bound at bind. Billingsley motion also needs 30 MHz to 12 GHz.
- No $\sigma^0$ frequency dependence inside a band; tables are at 9.65 and 5.405 GHz.
- The Oh 1992 bare-soil model omits coherent reflection. For smooth soil at
  incidence angles below 20° from the surface normal, the coherent return can
  be significant. Use the diffuse prediction with this limit in mind.
- Wind 2 to 20 m/s, one value for vegetation motion and water.
- Soil inputs outside the prior (moisture 0.09 to 0.31 m³/m³, rms height 0.0025 to 0.029 m,
  correlation length 0.013 to 0.097 m), in parameters or imported layers, are refused, not
  clamped; roads are exempt.
- An `elevation_range_m` outside the style's landform band (flat 0.5 to 19 m, rolling 19.5 to
  63.5 m, hilly 43 to 187 m) is accepted with a warning (`surface_params.cpp`).
- Water $\sigma^0$ outside its allowed incidence range is NaN, so those carriers are dark.
- Grid at most 8000 cells per side; side 1 to 2000 m; spacing 0.25 to 1 m.
- Auto patch spacing and auto visibility interval need the `platform` slot and a bounded
  timeline. Auto patch spacing also needs a waveform bandwidth above 0, and is refused when
  the aperture needs a finer spacing than the range limit. Auto visibility interval needs
  every planned transmitter above the highest surface.
- Delay culling is skipped on stepped-FD timelines.
- Bistatic geometry. The mechanism models monostatic backscatter, and `curf.simulation.stage.scatter`
  refuses it on a bistatic timeline ([bistatic](bistatic.md)).
- The clutter region must lie on the layer grid inside the terrain rectangle, and the
  clutter must run on the surface's CUDA device.
- Footprint culling needs SAR blocks (the scene reference point).
- Meshes in the `meshes` slot need a build with OptiX; without it binding a mesh is refused.
  With meshes, evaluation cannot be captured in a CUDA graph.
- Objects are box footprints; a footprint that covers no cell center neither clears nor
  shadows (a warning is logged).
- Generated layers are reproducible only on the same GPU architecture and cuFFT version.
- Carrier, patch and instance counts must fit in 32-bit signed integers; trunks above
  `max_trunks` and blocks above `max_block_rows` are refused.
- `curf.land_clutter.clutter` is refused in SAR scenarios; this mechanism is the land clutter for
  SAR.

## Tests

`tests/terrain/`:

- References (host): `terrain.reference.fft_matches_dft`,
  `terrain.reference.special_functions`, `terrain.reference.layer_files`,
  `terrain.reference.sampling_reference`, `terrain.reference.point_patterns`,
  `terrain.reference.correlogram`, `terrain.reference.distance_and_cover`,
  `terrain.reference.elevation_random_phase`.
- Surface physics (host): `terrain.physics_reference.dielectric`,
  `terrain.physics_reference.fresnel_o92`, `terrain.physics_reference.water_reference`,
  `terrain.physics_reference.study_reproduction`,
  `terrain.physics_reference.canopy_terms_reference`,
  `terrain.physics_reference.grid_resolution`,
  `terrain.physics_reference.class_means_reference`,
  `terrain.physics_reference.closed_canopy_reference`.
- Surface physics (GPU): `terrain.physics.download_layout`, `terrain.physics.match_reference`,
  `terrain.physics.class_means`, `terrain.physics.closed_canopy`,
  `terrain.physics.coherent_reflectivity`, `terrain.physics.refusals`,
  `terrain.physics.determinism`, `terrain.physics.capture`.
- Mechanism references (host): `terrain.mechanism_reference.crown_chord`,
  `terrain.mechanism_reference.ridge`, `terrain.mechanism_reference.dihedral_po`,
  `terrain.mechanism_reference.billingsley`,
  `terrain.mechanism_reference.visibility_interval`,
  `terrain.mechanism_reference.patch_spacing`,
  `terrain.mechanism_reference.slab_expectation`.
- Mechanism (GPU): `terrain.mechanism.layout`, `terrain.mechanism.patch_spacing`,
  `terrain.mechanism.error_paths`, `terrain.mechanism.ground_power`,
  `terrain.mechanism.canopy_transmissivity`, `terrain.mechanism.canopy_gain`,
  `terrain.mechanism.layover`, `terrain.mechanism.tree_shadow`,
  `terrain.mechanism.ridge_shadow`, `terrain.mechanism.trunk_ground`,
  `terrain.mechanism.static_speckle`, `terrain.mechanism.culling`,
  `terrain.mechanism.tiles`, `terrain.mechanism.determinism`,
  `terrain.mechanism.graph_capture`, `terrain.mechanism.closed_canopy`,
  `terrain.mechanism.vegetation_doppler`, `terrain.mechanism.visibility_knots`.
- Model, layers and generator: `terrain.plugin.list`, `terrain.plugin.describe`,
  `terrain.model.*` (11 tests), `terrain.layers.*` (7 tests), `terrain.generator.*`
  (10 tests), `terrain.elevation.flat`, `terrain.elevation.rolling`,
  `terrain.elevation.hilly`.
- Placement and objects: `terrain.placement_reference.*` (5 tests),
  `terrain.placement.*` (12 tests), `terrain.objects.*` (5 tests).
- Meshes and materials: `terrain.mesh_occlusion.*` (14 tests).
- Scenario and benchmark: `terrain.scenario.sar`, `terrain.bench.smoke`.
