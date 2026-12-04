<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Complex-scene scattering

The complex-scene plug-in (`libcurf_complex_scene_plugin.so`) computes radar returns of
triangle meshes. It registers one model and four scattering mechanisms:

| Type | Interface | What it does |
|---|---|---|
| `curf.complex_scene.mesh` | `IComplexSceneMesh` 1.0 | A mesh (OBJ file or procedural shape) with materials and a rigid pose, or a list of point targets |
| `curf.complex_scene.points` | `IScatteringMechanism` 1.1 | The point targets of a mesh model, as fixed-RCS carriers |
| `curf.complex_scene.po` | `IScatteringMechanism` 1.1 | Single-bounce physical optics (PO) of one mesh, with shadowing and optional diffuse scattering |
| `curf.complex_scene.sbr` | `IScatteringMechanism` 1.1 | PO plus multi-bounce shooting and bouncing rays (SBR) of one mesh |
| `curf.complex_scene.scene_sbr` | `IScatteringMechanism` 1.1 | PO plus multi-bounce SBR over several meshes, optionally with a bound surface (terrain or sea) that reflects and occludes |

This page states the physics. Slots, ports and configuration are on
[the plug-in page](../../../reference/simulation/plugins/complex_scene.md). The terrain that can serve as the surface is
on [terrain](terrain.md); a sea surface on [ocean surface](ocean-surface.md); moving ships
on [ship motion and ship-sea](ship-motion-and-ship-sea.md). How carriers become signal is on
[signal synthesis](signal-synthesis.md).

## What is modeled

**Geometry input** (`load_obj`, `src/simulation/complex_scene/mesh/mesh.cpp`;
`src/simulation/complex_scene/mesh/procedural.cpp`):

- Wavefront OBJ: `v` and `f` records; polygons are fan-split from their first vertex
  (exact for convex polygons). Each `usemtl` name becomes a material label; faces before any
  `usemtl` get the label `default`. Units are meters.
- Procedural test shapes, all perfect electric conductor (PEC) with outward normals: plate,
  box, right dihedral, square trihedral, icosphere ($20\cdot4^r$ triangles, $r \le 10$).
- The outward normal follows the winding: $(\mathbf{b} - \mathbf{a})\times(\mathbf{c} - \mathbf{a})$,
  counterclockwise about the outward normal.
- Triangles are split at the midpoint of their longest edge until every edge is at most
  `max_tile_m`. Each resulting tile is one PO carrier.

**Pose.** A mesh is rigid. Its pose per transmit row comes from the bound kinematics model,
through a static mesh-to-body transform (`body.rotation_center_m`, `body.attitude`). A point
on the mesh moves with $\mathbf{v} + \boldsymbol{\omega}\times(\mathbf{x} - \mathbf{x}_{body})$.

**Materials** (`load_materials`, `evaluate_material`,
`src/simulation/complex_scene/mesh/materials.cpp`). Without a materials file every face is PEC.
With one, each OBJ label maps to a catalog entry (optionally through a material map, which
may also omit a label's faces):

- ITU-R P.2040 form (default): $\varepsilon' = a f^b$, $\sigma = c f^d$ S/m,
  $\varepsilon'' = 17.98\,\sigma/f$, with $f$ in GHz; $\varepsilon = \varepsilon' - j\varepsilon''$.
  Evaluated once at `material_frequency_hz`.
- `constant_complex`: $\varepsilon$ = `eps_real` + j `eps_imag`, with `eps_real` > 0 and
  `eps_imag` ≤ 0 (`eps_imag` is $-\varepsilon''$).
- PEC: the names `pec` or `metal`, or `permittivity_model: pec`. Other metals are lossy
  conductors through P.2040.
- Diffuse fields per material: scattering coefficient $S \in [0, 1]$, pattern (lambertian,
  directive, backscattering), lobe exponents $\alpha_r, \alpha_i$ (1 to 1000) and
  $\Lambda \in [0, 1]$.
- A material must be passive ($\operatorname{Im}\varepsilon \le 0$ under $e^{+j\omega t}$).

**Ray tracing** (`src/simulation/complex_scene/trace/`). NVIDIA OptiX 9.0 builds a triangle
acceleration structure per mesh. Candidate hits are re-evaluated in double precision
(Möller–Trumbore); a hit counts when its distance is in (0, max]. Without OptiX at build time
the plug-in is built without the ray-traced methods and runs only scatterer tables
([limits](#limits)).

**Single-bounce PO** (`po`, and the PO part of `sbr` and `scene_sbr`):

- Every tile facing the radar contributes the exact PO integral of its triangle at its
  centroid.
- With `shadowing` on, one ray per (row, tile) from the tile centroid, lifted along its
  normal, toward the radar decides whether the whole tile is lit. In `scene_sbr` every mesh
  can shadow every tile.
- Back-facing tiles contribute 0.

**Diffuse scattering** (`diffuse.enabled`): each tile of a material with $S > 0$ carries
seeded random point carriers at `density_per_m2` whose expected power is the
effective-roughness $\sigma^0$ of the material's pattern. The specular PO and SBR
amplitudes are reduced by $\sqrt{1 - S^2}$. Diffuse points are dark when their tile is
shadowed or faces away.

**Multi-bounce SBR** (`sbr`, `scene_sbr`). Two phases:

1. **Discovery**, once before the first block, at anchor transmissions chosen by
   farthest-point coverage of the look directions in the mesh frame (first and last
   transmission always included). From each anchor, rays are launched from a uniform grid
   on a plane just outside the sphere that circumscribes the mesh's axis-aligned bounding box
   (pitch at least $\lambda/10$, optionally
   refined where neighbors disagree), from facet seeds aimed at triangle centroids, and from
   the receiver. Each ray reflects specularly up to `max_bounces` times. Every face
   sequence of order 2 to `max_bounces` that a ray follows becomes a candidate. The sorted,
   unique candidate list fixes one carrier slot per candidate for the whole run.
2. **Exact evaluation**, every candidate at every pulse, on the GPU:
   - image sources for the sequence;
   - the exit triangle split into phase cells and clipped to the ray tube of the earlier
     faces;
   - a specular check through each cell;
   - leg occlusion by one OptiX query per cell, refined at blockage edges in `scene_sbr`
     with a surface;
   - vector Fresnel transport through every face;
   - an aperture integral over each lit cell of the exit face.

   An unlit or blocked candidate keeps its slot with amplitude 0, so no path appears or
   vanishes between pulses because of discovery.

For a mesh-convergence check, keep the reflector geometry, look direction,
frequency, and PO tile size fixed. Change the mesh subdivision and compare
the coherent returns, including looks away from boresight. If the returns
change, increase `discovery.grid.refinement_levels` and try four
`discovery.facet_seeds.rays`. Repeat the comparison before you use the result.
Check the candidate count against `max_paths_per_row` after each change.
More candidates increase the storage and work needed for each pulse.

**Polarization.** HH or VV per mechanism (`polarization`), co-polarized only. The scenario and
`curf::Simulator` derive it from the antennas: HH for scalar or H/H antennas, VV for V/V, and
any other pair is refused when a mesh scatters. A hand-built pipeline sets it (required) and must
match its antennas: the carriers are scalar-identity, so the carrier link does not project them
on the antennas' polarization. SBR carries
the full field vector through the bounces and projects on the receive axis at the end; the
H axis is horizontal with respect to the scene vertical.

**Surface in `scene_sbr`** (`SurfacePatches`,
`src/simulator/plugins/complex_scene/stage/surface_patches.cpp`). With the `surface` slot bound, a
patch of the surface around each cluster of meshes is triangulated at `surface_patch.spacing_m`
and joins the ray tracing:

- Surface faces reflect and occlude but carry no PO of their own. Paths made only of surface
  faces are dropped.
- A sea surface uses the Meissner–Wentz sea-water permittivity at
  `sea_temperature_c` and `salinity_psu`. Its sub-grid roughness $\sigma_h$ is the rms
  elevation of the spectrum between $k_{max} = \pi/\Delta$ and $1000k_{max}$.
- The exit face of a multi-bounce path radiates the electric current
  $\mathbf{J} = \hat n \times \mathbf{H}$ and, when its material is not a perfect conductor, the
  magnetic current $\mathbf{M} = -\hat n \times \mathbf{E}$ of the total field
  (`po_surface` in `src/simulation/complex_scene/po/triangle_po_math.hpp` sets
  `PoSurface::magnetic_current` for every non-PEC material; `transport_factor` in
  `src/simulation/complex_scene/sbr/sequence_math.hpp` adds the term). A specular path over
  dielectric faces then equals the PEC path times the product of the faces' Fresnel
  coefficients; at normal incidence a single face returns $-\Gamma$ times the PEC value, with
  $\Gamma = (1 - \sqrt{\varepsilon})/(1 + \sqrt{\varepsilon})$. A PEC face has
  $\hat n \times \mathbf{E} = 0$ and radiates $\mathbf{J}$ alone.
- A static surface such as terrain gives per-cell materials (complex permittivity and rms
  height) through its reflectivity query.
- A moving sea is re-sampled every `update_s`.
- Wake film, bubbles and foam modify each sea face's roughness and reflection (see
  [wake](wake.md)).

**Carriers** (`src/simulation/complex_scene/carriers/equivalent_points.hpp`). Every
contribution becomes one scalar point carrier per transmit row:

- A PO tile sits at its posed centroid, with the rigid-body velocity there.
- A diffuse point sits at its random position on the tile.
- A multi-bounce path sits at its equivalent point: half the total path length from the
  radar along the exit direction.
- In `scene_sbr`, a path's velocity is half the rate of change of its length along the exit
  direction. In `sbr`, it is the rigid-body velocity at the equivalent point.
- Amplitudes are $\sqrt{\text{m}^2}$ with the propagation phase removed; synthesis adds
  range, delay, Doppler, antenna gain and spreading as for a point target.
- Labels: PO tiles class 0 with bounce order 1; diffuse points class 1 with bounce order 1;
  paths carry their bounce order.

**Point targets** (`points`): each target of the mesh model becomes a carrier of amplitude
$c\sqrt{\sigma}$ at its position, with $c$ the target's complex `coefficient` (default 1) and
$\sigma$ its `rcs_sqm` (m²), moving with its velocity or its bound kinematics
(`src/simulation/complex_scene/carriers/equivalent_points.cu`).

## What is not modeled

- No cross-polarization and no full scattering matrix: HH or VV per mechanism instance, from
  H/H, V/V or scalar antennas only.
- Antenna orientation is not used to choose HH or VV: it comes from the antennas' nominal H or V,
  even when a mounting (`pattern_to_body`) or the radar platform's attitude rolls or pitches the
  antenna field away from the scene's H/V. For a non-PEC mesh at oblique incidence, a large
  roll or pitch gives the wrong mix of HH and VV, up to the material's HH/VV ratio (about 9 dB
  for a face with permittivity 4 − 0.4j at 50° incidence). PEC meshes, yaw-only rotations and faces
  near normal incidence are not affected.
- No edge diffraction (PTD, UTD) and no creeping waves.
- No frequency dependence of carrier amplitudes across the band: each carrier is evaluated at
  the row's carrier frequency, and materials at `material_frequency_hz`.
- Monostatic geometry only; the antenna gains of a multi-bounce path are both evaluated along
  its exit direction, which is exact only when entry and exit directions agree.
- Shadowing is per tile (whole tile lit or dark), not per point inside a tile.
- In `sbr` (one mesh) only that mesh blocks its paths, and the radar legs are traced only over
  the last two bounding-box diagonals next to the mesh (`src/simulation/complex_scene/sbr/sbr.hpp`).
  In `scene_sbr` all meshes and the surface block.
- No receive history (PD look-back) and at most 512 windows per block.
- Meshes are rigid: no deformation and no articulated parts.

## Equations

**PO tile amplitude** (`triangle_po_case_amplitude`,
`src/simulation/complex_scene/po/triangle_po_math.hpp`):

```math
S = \sqrt{4\pi}\,\frac{f}{c}\,\cos\theta\;\rho_p\;\int_{A} e^{\,j2k\,\hat{\mathbf{s}}\cdot(\mathbf{x} - \mathbf{c})}\,dA\;\; e^{\,j\phi_{ref}},
\qquad \phi_{ref} = 2k\bigl(|\mathbf{p} - \mathbf{r}_0| - |\mathbf{p} - \mathbf{c}|\bigr)
```

- $S$: carrier amplitude, m; $f$: carrier frequency, Hz; $c$: speed of light, m/s;
  $k = 2\pi f/c$, rad/m.
- $\theta$: angle between the triangle normal $\hat{\mathbf{n}}$ and the unit vector
  $\hat{\mathbf{s}}$ from the centroid $\mathbf{c}$ toward the radar $\mathbf{p}$; $S = 0$ for
  $\cos\theta \le 0$ or a triangle with doubled area at most 1e-14 m².
- $\rho_p$: reflection factor (below), dimensionless.
- $A$: the triangle, m²; $\mathbf{r}_0$: phase reference point, m (the centroid for tile
  carriers, so $\phi_{ref} = 0$).
- A PEC plate of area $A$ facing the radar gives $S = \sqrt{4\pi}A/\lambda$ and
  $\sigma = |S|^2 = 4\pi A^2/\lambda^2$.

**Aperture integral** (`area_quadrature`, `boundary_integral`, same file). With the in-plane
phase gradient $\mathbf{K} = 2k(\hat{\mathbf{s}} - \hat{\mathbf{n}}\cos\theta)$:

- If every vertex phase $|\mathbf{K}\cdot(\mathbf{v} - \mathbf{c})| \le 0.5$ rad: Duffy
  quadrature, 4 × 4 Gauss–Legendre points.
- Otherwise the Gordon boundary form:

```math
\int_A e^{\,j\mathbf{K}\cdot(\mathbf{x} - \mathbf{c})}\,dA = \sum_{\text{edges } \mathbf{e} = \mathbf{v}_2 - \mathbf{v}_1}
\frac{-j\,\mathbf{K}\cdot(\mathbf{e}\times\hat{\mathbf{n}})}{|\mathbf{K}|^2}\int_0^1 e^{\,j\mathbf{K}\cdot(\mathbf{v}_1 + t\mathbf{e} - \mathbf{c})}\,dt,
\qquad
\int_0^1 e^{\,j\mathbf{K}\cdot(\mathbf{v}_1 + t\mathbf{e} - \mathbf{c})}dt = \frac{e^{\,j\mathbf{K}\cdot(\mathbf{v}_2 - \mathbf{c})} - e^{\,j\mathbf{K}\cdot(\mathbf{v}_1 - \mathbf{c})}}{j\,\mathbf{K}\cdot\mathbf{e}}
```

  The closed edge form is used when $|\mathbf{K}\cdot\mathbf{e}| > 0.5$; otherwise 4-point
  Gauss–Legendre along the edge.

**Reflection factor** (`reflection_factor`, same file), normalized so PEC is +1:

```math
\rho_{hh} = \frac{\sqrt{\varepsilon - \sin^2\theta} - \cos\theta}{\sqrt{\varepsilon - \sin^2\theta} + \cos\theta} = -\Gamma_h,\qquad
\rho_{vv} = \frac{\varepsilon\cos\theta - \sqrt{\varepsilon - \sin^2\theta}}{\varepsilon\cos\theta + \sqrt{\varepsilon - \sin^2\theta}} = \Gamma_v
```

- $\varepsilon$: complex relative permittivity of the face's material. With diffuse
  scattering on, $\rho_p$ is multiplied by $\sqrt{1 - S^2}$ (`specular_scale`).
- $\rho_{hh}$ and $\rho_{vv}$ are in the face's own basis: TE along
  $\hat{\mathbf{e}} = \hat{\mathbf{n}}\times\hat{\mathbf{d}}/|\hat{\mathbf{n}}\times\hat{\mathbf{d}}|$, with
  $\hat{\mathbf{d}}$ the unit direction toward the radar. PO and diffuse rotate them into the
  radar basis, whose H axis $\hat{\mathbf{h}} = \hat{\mathbf{u}}\times\hat{\mathbf{d}}/|\hat{\mathbf{u}}\times\hat{\mathbf{d}}|$
  is horizontal with respect to the scene vertical $\hat{\mathbf{u}}$, as in SBR
  (`radar_basis_reflection`). With $\cos\psi = \hat{\mathbf{h}}\cdot\hat{\mathbf{e}}$:

```math
S_{HH} = \rho_{hh}\cos^2\psi + \rho_{vv}\sin^2\psi,\qquad
S_{VV} = \rho_{hh}\sin^2\psi + \rho_{vv}\cos^2\psi
```

  The two bases agree ($\psi = 0$) when the face normal lies in the vertical plane through the
  line of sight: ground, roofs, and walls seen broadside. A wall seen obliquely in azimuth
  has $\psi \ne 0$; at $\psi = 90^\circ$ HH and VV swap. The cross term
  $(\rho_{hh} - \rho_{vv})\cos\psi\sin\psi$ is not modeled. At normal incidence, and with the
  radar at a face's zenith (no horizontal axis), the face basis is used.

**Diffuse $\sigma^0$** uses $|\rho|^2 = |S_{pp}|^2$, the face's specular factor in the radar
basis above (`diffuse_sigma0`, `scattering_pattern`, `lobe_normalization`,
`src/simulation/complex_scene/po/diffuse_math.hpp`):

```math
\sigma^0 = 4\pi\,S^2\,|\rho|^2\cos\theta_i\,f_s(\hat{\mathbf{k}}_i, -\hat{\mathbf{k}}_i),\qquad \int f_s\,d\Omega = 1
```

```math
f_s^{lamb} = \frac{\cos\theta_s}{\pi},\quad
f_s^{dir} = \frac{\bigl(\tfrac{1 + \hat{\mathbf{k}}_r\cdot\hat{\mathbf{k}}_s}{2}\bigr)^{\alpha_r}}{F_{\alpha_r}(\theta_i)},\quad
f_s^{back} = \frac{\Lambda\bigl(\tfrac{1 + \hat{\mathbf{k}}_r\cdot\hat{\mathbf{k}}_s}{2}\bigr)^{\alpha_r} + (1 - \Lambda)\bigl(\tfrac{1 - \hat{\mathbf{k}}_i\cdot\hat{\mathbf{k}}_s}{2}\bigr)^{\alpha_i}}{\Lambda F_{\alpha_r}(\theta_i) + (1 - \Lambda)F_{\alpha_i}(\theta_i)}
```

- $S$: scattering coefficient; $\theta_i$: incidence angle from the face normal, rad;
  $\hat{\mathbf{k}}_i, \hat{\mathbf{k}}_s, \hat{\mathbf{k}}_r$: incident, scattered and
  specular directions; $\theta_s$: scattering angle from the normal, rad;
  $\alpha_r, \alpha_i$: lobe exponents; $\Lambda$: forward-lobe share.
- $F_a(\theta_i) = 2^{-a}\sum_{n=0}^{a}\binom{a}{n}I_n$ is the closed-form lobe
  normalization, with $I_n = 2\pi/(n+1)$ for even $n$ and
  $I_n = \tfrac{2\pi}{n+1}\cos\theta_i\sum_{w=0}^{(n-1)/2}\binom{2w}{w}\sin^{2w}\theta_i/2^{2w}$
  for odd $n$.
- For the lambertian pattern in backscatter, $\sigma^0 = 4S^2|\rho|^2\cos^2\theta_i$.

**Diffuse points** (`diffuse_tile_count`, `diffuse_point`, `diffuse_math.hpp`). With
$x = A\cdot$`density_per_m2`:

- If $x \ge 1$: $2^m$ stratified points (the smallest $m$ with $2^m \ge x$), each with weight
  $w = A/2^m$.
- If $x < 1$: one point kept with probability $x$, with weight $w = 1/$`density_per_m2`.
- Each point's amplitude is $\sqrt{\sigma^0 w}\,e^{j2\pi u}$, with $u$ a keyed uniform.

**Image sources and path length** (`make_sequence_geometry`, `path_length_m`,
`src/simulation/complex_scene/sbr/sequence_math.hpp`). The radar $\mathbf{p}$ is mirrored
successively through the planes of faces 1 to $N-1$:

```math
\mathbf{I}_{k} = \mathbf{I}_{k-1} - 2\bigl((\mathbf{I}_{k-1} - \mathbf{q}_k)\cdot\hat{\mathbf{n}}_k\bigr)\hat{\mathbf{n}}_k,\quad \mathbf{I}_0 = \mathbf{p},
\qquad L(\mathbf{x}) = |\mathbf{x} - \mathbf{I}_{N-1}| + |\mathbf{p} - \mathbf{x}|
```

- $\mathbf{q}_k$, $\hat{\mathbf{n}}_k$: a point on face $k$'s plane and its normal;
  $\mathbf{x}$: a point on the exit face $N$, m; $L$: total path length, m.

**Phase cells** (`phase_cell_level`, same file): the exit triangle is split into $4^\ell$
cells, with $\ell$ the smallest level that brings
$\tfrac12 k D^2 (1/R_{in} + 1/R_{out}) / 4^\ell$ to at most 0.1 rad ($D$: longest edge, m;
$R_{in}$, $R_{out}$: the smallest incoming and return ranges over the triangle's corners, m).
A path that needs $\ell > 8$ is refused.

**Transport** (`reflected_field`, `fresnel_coefficients`, `face_scale`, same file). At each
face, with the normal turned toward the incident ray, $\hat{\boldsymbol{\perp}}$ the unit
normal to the plane of incidence, and incoming and outgoing directions
$\hat{\mathbf{k}}_{in}, \hat{\mathbf{k}}_{out}$:

```math
\mathbf{E}_{out} = \Gamma_h\,(\mathbf{E}\cdot\hat{\boldsymbol{\perp}})\,\hat{\boldsymbol{\perp}}
+ \Gamma_v\,\bigl(\mathbf{E}\cdot(\hat{\boldsymbol{\perp}}\times\hat{\mathbf{k}}_{in})\bigr)\,(\hat{\boldsymbol{\perp}}\times\hat{\mathbf{k}}_{out}),
\qquad
\Gamma_h = \frac{\cos\theta - \sqrt{\varepsilon - \sin^2\theta}}{\cos\theta + \sqrt{\varepsilon - \sin^2\theta}},\quad
\Gamma_v = \frac{\varepsilon\cos\theta - \sqrt{\varepsilon - \sin^2\theta}}{\varepsilon\cos\theta + \sqrt{\varepsilon - \sin^2\theta}}
```

- PEC: $\Gamma_h = -1$, $\Gamma_v = +1$. Foam coverage $f$ gives
  $\Gamma = (1 - f)\Gamma(\varepsilon) + f\,\Gamma(\varepsilon_{foam})$.
- Each face's field is scaled by $\sqrt{1 - S^2}$ (diffuse on) and by the coherent roughness
  factor of a rough face, $x = k\sigma_h\cos\theta$:

```math
\rho_{MB} = e^{-2x^2} I_0(2x^2)\ \ (\text{Miller–Brown, default}),\qquad \rho_{A} = e^{-2x^2}\ \ (\text{Ament})
```

- At the exit face the radiating current is
  $\mathbf{J} = \hat{\mathbf{n}}\times(\hat{\mathbf{k}}_{in}\times\mathbf{E}_{in} + \hat{\mathbf{k}}_{out}\times\mathbf{E}_{out})$
  (plus $\mathbf{M} = -\hat{\mathbf{n}}\times(\mathbf{E}_{in} + \mathbf{E}_{out})$ on every
  face that is not PEC); its part transverse to the return direction, projected on the receive axis,
  is the factor $F$.

**Path amplitude** (`lit_cell_weighted`, `lit_polygon_integral`,
`sequence_math.hpp`; `finalize_kernel`, `src/simulation/complex_scene/sbr/evaluate.cu`):

```math
S = \frac{k}{\sqrt{4\pi}}\,\frac{L_0^2}{4}\,e^{-jk(L_{ref} - L_0)}\sum_{\text{lit cells}}\frac{F}{R_{in}R_{out}}\int_{\text{cell}} e^{-jk(L(\mathbf{x}) - L_{ref})}\,dA
```

- $L_0$: path length through the largest visible cell, m; $L_{ref}$: path length through the
  exit centroid, m; $F$: transport factor, dimensionless; $R_{in}$: distance from the exit
  image source to the exit point, m; $R_{out}$: exit point to radar, m.
- The cell integral (`linear_phase_integral`, `sequence_math.hpp`) is taken per fan triangle
  of the lit polygon, with the phase gradient from the triangle's two edges: Duffy quadrature
  when the phase spread from the first vertex is at most 0.5 rad or the triangle is a sliver,
  otherwise the Gordon edge form above.

**Equivalent point and path velocity** (`finalize_kernel`; `path_velocity`):

```math
\mathbf{e} = \mathbf{p} + \frac{L_0}{2}\,\frac{\mathbf{x}_{exit} - \mathbf{p}}{|\mathbf{x}_{exit} - \mathbf{p}|},\qquad
\mathbf{v}_{path} = \frac{1}{2}\frac{dL}{dt}\,\frac{\mathbf{x}_{exit} - \mathbf{p}}{|\mathbf{x}_{exit} - \mathbf{p}|},\quad
\frac{dL}{dt} = \sum_k \mathbf{v}_k\cdot(\hat{\mathbf{u}}_{in,k} - \hat{\mathbf{u}}_{out,k})
```

- $\mathbf{x}_{exit}$: exit point of the largest visible cell, m; $\mathbf{v}_k$: velocity of
  hit point $k$, m/s; $\hat{\mathbf{u}}_{in,k}, \hat{\mathbf{u}}_{out,k}$: incoming and
  outgoing unit directions at hit $k$. The path velocity is used in `scene_sbr`.

## Sources

1. Gordon: the reduction of the PO surface integral over a polygon to a sum over its edges
   ("Gordon boundary form"). The code names the author only, in `boundary_integral` and the
   SBR evaluation, with no year or bibliographic reference.
2. ITU-R Recommendation P.2040, eq. (9b): $\varepsilon'' = 17.98\,\sigma/f_{GHz}$, and the
   $a f^b$, $c f^d$ material form. Used in `evaluate_material`.
3. Degli-Esposti et al., 2007: the effective-roughness diffuse model, with the pattern
   definitions and normalizations of the Sionna RT documentation, "Diffuse Reflection" (as
   named in `src/simulation/complex_scene/mesh/materials.hpp` and `po/diffuse_math.hpp`). Used
   in `diffuse_math.hpp` (`diffuse_sigma0`, `scattering_pattern`, `lobe_normalization`).
4. Meissner and Wentz, 2004, Tables 3 and 6, with the 2012 Appendix A update of
   $\varepsilon_s$ and $\nu_1$: the double-Debye sea-water permittivity. Used through
   `sea_surface::sea_water_permittivity` (`include/curf/simulation/environment/sea_surface/sea_water_permittivity.hpp`)
   in `SurfacePatches`.

## Parameters

The physics parameters of the mechanisms, from `curf-run --describe` and the parsing code
in `src/simulator/plugins/complex_scene/stage/schemas.cpp` and
`src/simulator/plugins/complex_scene/stage/models.cpp`. Every key, including the mesh model's, is on
[the plug-in page](../../../reference/simulation/plugins/complex_scene.md).

| Name | Mechanisms | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|---|
| `polarization` | po, sbr, scene_sbr | string | none | required | `hh`, `vv` | Transmit and receive polarization; must match the antennas (the scenario and the Simulator derive it) |
| `max_tile_m` | po, sbr, scene_sbr | number | m | required | > 0 | Longest tile edge; one PO carrier per tile |
| `shadowing` | po, sbr, scene_sbr | boolean | none | true | | PO tile shadow rays |
| `diffuse.enabled` | po, sbr, scene_sbr | boolean | none | false | | Diffuse points and $\sqrt{1 - S^2}$ specular reduction |
| `diffuse.density_per_m2` | po, sbr, scene_sbr | number | 1/m² | 16 | > 0 | Diffuse point density |
| `diffuse.seed` | po, sbr, scene_sbr | integer | none | 1 | ≥ 0 | Key of the diffuse draws |
| `max_bounces` | sbr, scene_sbr | integer | none | 3 | 2 to 8 | Highest path order |
| `max_paths_per_row` | sbr (required), scene_sbr (required without a surface) | integer | none | scene_sbr with a surface: 2²³ | 1 to 2²⁴ | Path carrier slots per row; more candidates are refused |
| `discovery.anchors` | sbr, scene_sbr | integer | none | (coverage used) | ≥ 2 | Number of anchor transmissions |
| `discovery.coverage_rad` | sbr, scene_sbr | number | rad | 0.0130900 (0.75°) | > 0 | Largest look-direction gap between anchors |
| `discovery.grid.launch_nodes` | sbr, scene_sbr | integer | none | 2²² (2²¹ with a surface) | 0, or 64 to 2²⁶ | Launch-grid ray budget per anchor |
| `discovery.grid.refinement_levels` | sbr, scene_sbr | integer | none | 0 (2 with a surface) | 0 to 8 | Grid refinement at sequence boundaries |
| `discovery.facet_seeds.rays` | sbr, scene_sbr | integer | none | 1 | 0, 1, 4 | Seed rays per triangle |
| `discovery.from_receiver` | sbr, scene_sbr | boolean | none | true | | Receiver launches |
| `surface_patch.spacing_m` | scene_sbr | number | m | the surface's preferred spacing, else 0.5 | > 0 | Surface triangulation; $k_{max} = \pi/$spacing |
| `surface_patch.max_extent_m` | scene_sbr | number | m | 2000 | > 0 | Largest patch side |
| `surface_patch.update_s` | scene_sbr | number | s | $T_{min}/50$ | > 0 | Moving-surface resampling interval; refused for a static surface |
| `surface_patch.sample_every_pulse` | scene_sbr | boolean | none | false | | Resample a moving surface at every pulse instead of every `update_s`; refused for a static surface |
| `surface_patch.sea_temperature_c` | scene_sbr | number | °C | 15 | −2 to 29 | Sea-water permittivity; refused when the surface model supplies its own materials |
| `surface_patch.salinity_psu` | scene_sbr | number | psu | 35 | 0 to 40 | Sea-water permittivity; refused when the surface model supplies its own materials |
| `surface_patch.roughness` | scene_sbr | string | none | `miller_brown` | `miller_brown`, `ament` | Coherent roughness factor |
| `surface_patch.foam_void_fraction` | scene_sbr | number | none | none | (0, 1) | Foam permittivity; required when the surface gives foam coverage |
| `anchor_max_s` | scene_sbr | number | s | unlimited ($T_{min}/40$ with a moving surface) | > 0 | Longest time between anchors |

$T_{min} = 2\pi/\sqrt{g\,k_{top}}$ is the shortest resolved wave period of a sea surface.

## Validated range and results

Unless marked as asserted tolerances, the results below are values the named ctest tests
measure; the tolerance beside each is the bound the test asserts.

**Physical optics.**

- `complex_scene.po.plate_normal_incidence`: a PEC plate at 3, 8, 10 and 16 GHz gives
  $\sigma/(4\pi A^2/\lambda^2)$ within 7e-15 dB of 0 dB, with $\arg S$ within 9.2e-9 rad of 0
  (tolerances 0.01 dB and 1e-6 rad).
- `complex_scene.po.plate_pattern_angle`: the plate pattern at 8, 10 and 12 GHz matches the
  $\operatorname{sinc}^2$ law within 2.5e-10 dB above −20 dB of the peak (tolerance 0.1 dB);
  at 10 GHz the first null is at 1.7189° against 1.7179° (tolerance 0.5°).
- `complex_scene.po.sphere_convergence`: a PEC sphere at $ka$ = 20.96 converges with
  refinement to $\sigma/(\pi a^2)$ = 0.18189 dB at refinement 6 (81,920 triangles), against
  0.18565 dB for the smooth-sphere PO value (tolerance 0.5 dB against $\pi a^2$).
- `complex_scene.po.triangle_quadrature`: the closed-form amplitude of 66 PEC triangles
  (48 random looks from 1 km to 100 km at 2 to 16 GHz; six triangles each at broadside, 1e-4
  rad off broadside and obliquely across an edge) against the PO integral evaluated by
  composite Gauss-Legendre quadrature: largest difference 1.6e-13 of the specular amplitude
  (tolerance 1e-11).
- `complex_scene.po.fresnel_brewster`: for $\varepsilon$ = 4 the VV null falls at 63.45°
  against $\arctan 2$ = 63.435° (tolerance 0.1°), and HH and VV equal the closed-form
  reflection factor within 2.3e-16 (tolerance 1e-9).
- `complex_scene.mesh.sphere_area_convergence`: icosphere area deficit falls from 0.238 at
  refinement 0 to 7.5e-5 at refinement 6.

**Multi-bounce.** At 10 GHz with dihedral plates $a$ = 0.36 m and $b$ = 0.30 m, and a trihedral of edge $a$ = 0.30 m:

- `complex_scene.sbr.dihedral_bisector`: the order-2 return of a PEC right dihedral is
  −0.00018 dB from $8\pi(ab)^2/\lambda^2$ = 25.13 dBsm (tolerance 0.5 dB).
- `complex_scene.sbr.dihedral_rotation`: for rotations up to ±20° about the fold, within
  0.00026 dB of $16\pi(ab)^2\sin^2(45° - |\alpha|)/\lambda^2$ (tolerance 0.5 dB).
- `complex_scene.sbr.dihedral_hh_vv_sign`: $|S_{hh}/S_{vv}|$ within 0.0002 dB of 0 dB
  (tolerance 0.05 dB) and $\arg(S_{hh}/S_{vv})$ within 3e-9 rad of π (tolerance 0.01 rad);
  $\arg S_{vv}$ within 0.0007 rad of 0, the plate's sign (tolerance 0.05 rad).
- `complex_scene.sbr.trihedral_boresight`: the order-3 return of a square trihedral is
  −0.00024 dB from $12\pi a^4/\lambda^2$ = 25.31 dBsm (tolerance 0.5 dB), with $\arg S$
  within 0.0006 rad of π (tolerance 0.05 rad).
- `complex_scene.sbr.partial_occlusion`: with one plate half covered, the order-2 return is
  within 0.0006 dB of $\sigma_0/4$, and each blocked-leg group within 0.0007 dB of
  $\sigma_0/16$ (tolerance 0.05 dB).
- `complex_scene.sbr.corner_fresnel_phase`: for a dielectric corner, $\arg S$ matches the
  vector-Fresnel prediction within 3.2e-6 rad (tolerance 1e-3 rad).
- `complex_scene.sbr.dielectric_plate_exit_face`: for a flat face at normal incidence the
  exit-face factor divided by its PEC value equals
  $(\sqrt{\varepsilon} - 1)/(\sqrt{\varepsilon} + 1)$ within 1e-9, for HH and VV, at
  $\varepsilon$ = 4, 1.21 and 4 − 1j, and equals the PO reflection factor.
- `complex_scene.sbr.dielectric_dihedral`: for a right dihedral at 0° and 10° off the
  bisector, the order-2 return divided by the PEC return equals the product of the two Fresnel
  coefficients at the local incidence angles, for HH and VV, at $\varepsilon$ = 4 and 4 − 1j
  (tolerances 0.05 dB and 0.01 rad).
- `complex_scene.sbr_discovery.thin_strip_sweep`: a 0.19 m strip over a plate is found in all 64
  pulses for every strip–plate pair; the largest pulse-to-pulse step is 0.039 of the peak
  (tolerance 0.1), and the GPU amplitudes match the host reference within 2.0e-13 relative
  (tolerance 1e-9).
- `complex_scene.sbr_discovery.reference_agreement`: GPU against host reference for dihedral,
  trihedral, dielectric dihedral and thin-strip paths within 9.5e-12 relative (tolerance
  1e-9).

**Diffuse.**

- `complex_scene.diffuse.pattern_normalization`: $\int f_s\,d\Omega$ = 1 within 1.2e-15 for
  every pattern and angle checked (tolerance 1e-9).
- `complex_scene.diffuse.energy_split`: specular plus diffuse power equals $|\Gamma|^2$ within
  1.2e-16 for every pattern (tolerance 1e-9).

**Pipeline (asserted tolerances, not measurements).** The tolerances below are the ones the
two tests assert in their source. `physics.pipeline.complex_scene`
(`tests/physics_pipeline/complex_scene/`) asserts: point targets through
`curf.complex_scene.points` equal to the point-target path within 1e-6 relative; plate and
sphere SAR and PD peaks within 0.2 dB of the radar equation and FD against TD peaks within
0.1 dB; dihedral and trihedral image peaks within 0.5 dB with single-bounce PO at least 20 dB
lower; point reflectors inside a mixed mesh scene within 0.2 dB; diffuse $\sigma^0$ within
0.3 dB, speckle coefficient of variation within 0.05 of 1 and the shadowed half at most
−40 dB of the lit half; and that the example configs and diffuse-yard assets match their
generators.

Shipped configs that use this plug-in with tracked assets (validate each with
`curf-run FILE --validate`):
`examples/simulation/scenarios/sar/complex-scene/config/sar-fd-points.yaml`,
`sar-td-points.yaml`, `diffuse-yard-fd-sbr.yaml`, `diffuse-yard-fd-sbr-off.yaml` and the four
`boat-and-reflectors-{fd,td}-{po,sbr}.yaml` (the tug).

## Limits

- PO, SBR and the scene solver require OptiX 9.0 at build time and a driver that supports
  it. Without it the plug-in still reads scatterer tables (`method: table`), which need no ray
  tracing, and refuses the other methods.
- HH or VV only; no cross-polarization.
- Up to 512 windows per block, no receive history, transmit and window counts equal; device 0
  and round-to-nearest mode.
- `max_bounces` 2 to 8; at most $2^{24}$ tiles per mesh; at most $2^{20}$ diffuse points per
  tile and $2^{28}$ per row; at most $4^8$ phase cells per exit triangle; rows × candidates
  below $2^{31}$. Each is refused as a work limit, never truncated.
- The radar must lie outside each mesh's bounding sphere for SBR discovery.
- For a lit multi-bounce path, a transmit or receive direction parallel to the scene
  vertical is refused (the H axis is undefined).
- With a surface bound, every mesh must be closed (no open edges).
- Total carriers per row (tiles, diffuse points and path slots) must fit a 32-bit signed
  integer; surface patches above $2^{31}$ entries and launch-grid refinement above $2^{26}$
  rays are refused.
- A calm specular reach beyond `surface_patch.max_extent_m` is refused.
- Materials are evaluated at one frequency, `material_frequency_hz`.

## Tests

`tests/complex_scene/`:

- Mesh and materials: `complex_scene.mesh.*` (18 tests: OBJ parsing, procedural shapes,
  sphere area convergence, open edges, ITU-R P.2040 and diffuse material fields).
- Tracing: `complex_scene.trace.*` (13 tests), `complex_scene.occlusion.*` (9 tests).
- PO: `complex_scene.po.plate_normal_incidence`, `complex_scene.po.plate_pattern_angle`,
  `complex_scene.po.plate_pattern_frequency`, `complex_scene.po.phase_convention`,
  `complex_scene.po.triangle_quadrature`, `complex_scene.po.fresnel_oblique`,
  `complex_scene.po.fresnel_normal_incidence`, `complex_scene.po.fresnel_brewster`,
  `complex_scene.po.phase_off_axis`, `complex_scene.po.mesh_plate_normal_incidence`,
  `complex_scene.po.sphere_convergence`, `complex_scene.po.cuda_matches_host`,
  `complex_scene.po.mesh_occlusion`, `complex_scene.po.material_lookup`,
  `complex_scene.po.cuda_batch_edges`, `complex_scene.po.diffuse_specular_scale`.
- SBR: `complex_scene.sbr.dihedral_bisector`, `complex_scene.sbr.dihedral_rotation`,
  `complex_scene.sbr.dihedral_hh_vv_sign`, `complex_scene.sbr.trihedral_boresight`,
  `complex_scene.sbr.trihedral_max_bounces`, `complex_scene.sbr.corner_path_lengths`,
  `complex_scene.sbr.corner_fresnel_phase`,
  `complex_scene.sbr.dielectric_plate_exit_face`, `complex_scene.sbr.dielectric_dihedral`,
  `complex_scene.sbr.tessellation_invariance`, `complex_scene.sbr.rotation_invariance`,
  `complex_scene.sbr.partial_occlusion`, `complex_scene.sbr.wedge_triple_paths`,
  `complex_scene.sbr.up_direction_sign`, `complex_scene.sbr.row_up_directions`,
  `complex_scene.sbr.diffuse_specular_scale`, `complex_scene.sbr.anchor_coverage`,
  `complex_scene.sbr_discovery.thin_strip_sweep`, `complex_scene.sbr_discovery.reference_agreement`,
  `complex_scene.sbr_discovery.candidate_set`, `complex_scene.sbr_discovery.kept_cells_by_depth`,
  `complex_scene.sbr_discovery.pass_split_identity`.
- Diffuse: `complex_scene.diffuse.*` (9 tests).
- Surface and sea faces: `complex_scene.surface.*` (9 tests), `complex_scene.sea_face.*` (5 tests).
- Pipeline: `physics.pipeline.complex_scene`
  (`tests/physics_pipeline/complex_scene/`),
  `physics.pipeline.scatter_mechanisms`.
