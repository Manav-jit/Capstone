Bundled validation sample (development scene, not independent truth):
- boston_1_1_rgb.png: NAIP 0.6 m RGB over downtown Boston (USDA NAIP, public domain).
- boston_1_1_ref.tif: single-band float32 lidar above-ground height in metres for the same pixels
  (USGS 3DEP lidar, project MA_NE_CMGP_Sandy_Z19_2013, public domain; NaN = no valid reference).
  Pixel-aligned to the PNG; the grid carries a nominal 0.6 m pixel size (EPSG:26919) for scale context.
- This scene is one of the development scenes used while validating the model (Boston city MAE 7.14 m;
  this scene 5.84 m on the deployed model). It is a mid-range scene, not the best one.
