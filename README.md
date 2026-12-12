# Directional Curvature Regularization for Localized Strain Reconstruction

**Congkai Jin and Fengpeng Yang** · Shanghai Jiao Tong University

[Solver source](solver.py) · [Dependencies](requirements.txt) · [Citation](CITATION.cff) · [MIT licence](LICENSE)

A narrow strain band can have a smooth displacement profile along its length and a steep gradient across its width. Smoothing equally in both directions can broaden the measured band. Directional curvature regularization (DC) reduces the penalty across a well-defined flank and increases it along the flank.

## Solver example

[solver.py](solver.py) implements this idea for horizontal displacement on a pixel grid. The study uses a two-component spline formulation. The example isolates the effect of direction by keeping the grid, initial displacement and total curvature weight fixed between the two fits.

1. `speckle_pair` samples a common texture before and after a prescribed curved slip. The prescribed displacement enters the error calculation only after registration.
2. `differences` and `penalty` form the discrete curvature operators. An initial fit with equal weights estimates the local direction of strongest curvature. The directional fit gives that direction less weight while the two weights still sum to 2 at every interior pixel.
3. `estimate` and `register` fit the image intensities with damped Gauss–Newton steps. Both reconstructions start from the same initial fit.
4. `shear` computes twice the Green shear strain from the fitted displacement. The scalar example reports displacement error in pixels and shear error in percentage points on the same interior region.

The implementation uses Python, NumPy and SciPy. The default case generates a 97 × 97 pixel image pair in memory and prints the error measures to the console.

![Synthetic reference and deformed speckles, shear profile and maps for two curvature penalties](figures/demo.png)

The central profile crosses the band at *x* = 48 px. The sharper flanks in the directional fit bring the half-height crossings closer to their prescribed positions. The three maps below the profile share a colour scale.

## Illustrations from the study

The remaining images summarize the study’s measurements and comparisons. The scalar example above covers the direction-weighting mechanism.

### Band width and orientation

![Half-height crossings and projected curvature weight](figures/01_mechanism.png)

The crossings define the width of the shear peak. As the estimated direction rotates away from the band normal, the effective penalty across the band changes. At 45° the two axes contribute equally.

### Curved bands

![Band profile, width deviations, core errors and timing comparisons](figures/comparisons.png)

The profile relates an error in the position of each flank to the measured band width. The core error focuses on the region of strongest shear.

![Interior shear errors for twelve curved bands](figures/02_curved_bands.png)

The full interior includes pixels outside the band core. Each comparison uses the same 65 × 65 pixel region. Uniform splits the curvature weight equally between the two axes, while DC distributes it according to local orientation.

### Photographed textures

![Shear errors at two differentiation spans on photographed textures](figures/03_texture.png)

Each panel applies the same differentiation span to the prescribed and recovered displacements. The span changes between panels. A longer span attenuates short-wavelength fluctuations and reduces the differences between estimates. The vertical scales differ.

### Loaded aluminium sheets

![Gauge extension differences from continuous and three-point tracking](figures/04_extension.png)

The measurements use a 48 px gauge on five AA5086 sheets. The two panels compare agreement with two ways of locating the correlation peak on the same exposures. Their vertical scales differ.

### Computation time and strain accuracy

![Elapsed time and interior shear error on three textures](figures/05_timing.png)

Each timing point is the median of three runs on a 193 × 193 pixel pair, from image input to output. The strain errors use a common 2 px differentiation span. The timing refers to the implementations in the study.

### Calibrated stage motion

![Horizontal displacement errors at three exposures and two prescribed stage travels](figures/06_stage.png)

Each panel compares horizontal displacement with a known stage travel at three exposure settings on the same sprayed target. Both panels use the same error scale.
