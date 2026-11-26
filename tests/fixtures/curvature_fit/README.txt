HQ3 controlled replay fixture, 26 November 2026.

hq_input.npz: original normalized points, prepared 51-point side arrays, and TE
tangents captured during the controlled HQ3 experiments using the committed
historical input loader (without the later working-tree LE pruning change).
Source: HQ 3,0-16.dat used throughout the November first-stage studies.

hq_standard_seed.bsp: legacy degree-four, eight-pole, G2, smoothing 0.0007 fit
to those prepared arrays/tangents. Expected max original-point error 423.391570
ppm. Guarded first-stage result ~374.906371 ppm is intentionally not accepted.

The fixture isolates numerical packaging regression from input preparation.
Normal API/CLI callers use their loaded core AirfoilProcessor, not a historical
loader snapshot. No runtime package dependency on these fixtures exists.
