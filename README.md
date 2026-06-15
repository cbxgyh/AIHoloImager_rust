# AIHoloImager_rust

`AIHoloImager_rust` is a Rust-language recreation project for the original `AIHoloImager` repository.

This first version focuses on the same top-level CLI flow as the C++ project:

1. discover an input image or image sequence
2. run a Structure-from-Motion style stage
3. generate a mesh
4. post-process and export the result

## Current status

This is still an MVP scaffold, but it now reads real input images, extracts lightweight local features, matches neighboring and short-baseline non-neighboring frames, filters inliers with lightweight geometric consistency checks, merges multi-view tracks with conflict handling, refines a camera path with lightweight pose-graph style smoothing, optimizes a sparse point cloud, estimates lightweight per-view depth samples, builds cross-view checked depth grids, fuses them into a denser support cloud, reconstructs a lightweight surface, bakes a texture with multi-view visibility heuristics, exports textured `.glb`, and uses that geometry to drive mesh generation.

- The command-line interface mirrors the original project style.
- The internal modules follow the original pipeline naming.
- The SfM stage decodes real images and computes frame metadata, local feature descriptors, short-range multi-view matches with simple loop-closure candidates, motion-model geometric filtering, merged feature tracks with same-frame conflict splitting, refined camera poses, reprojection-error and track-quality scoring, local feature colors, visibility-aware sparse points, lightweight joint pose/point refinement with candidate reprojection gating, bundle-adjustment diagnostics, an optimized sparse point cloud, per-view dense depth samples, local depth interpolation, cross-view depth-grid consistency checks, fused dense support points, and sparse/dense outlier filtering.
- The texture stage now uses chart-aware box-projected atlas UVs with adaptive chart allocation, UV rasterization, sparse point color projection, approximate view weighting, sparse/depth-consistency weighting, dense-point occlusion heuristics, lightweight camera z-buffer/shadow-map visibility checks, robust multi-point color fusion, chart color balancing, low-confidence texel stabilization, low-visibility texture repair, and chart-aware seam feathering.
- The current reconstruction and mesh generation are still lightweight approximations of a full photogrammetry stack, but they now combine sparse points, fused dense support points, TSDF-like dense surface responses, and a dense TSDF support grid for tetrahedra-based isosurface extraction, TSDF-supported narrow component-gap bridging, vertex welding, adaptive triangle subdivision, quality-gated small boundary-loop repair, boundary-rim rounding, boundary-loop section regularization, quality-gated boundary shell pairing, boundary-to-interior shell-transition propagation, small-triangle cleanup, dense-aware adaptive connected-component filtering, density-gradient and TSDF-guided surface projection with local-normal, curvature, and thickness guidance, mesh relaxation, thin-shell normal stabilization, thin-shell midline stabilization, and feature-preserving Taubin-style post smoothing so the project stays runnable without external ML or GPU dependencies.
- Mesh export supports textured `.glb` plus `.obj` sidecar export with `.mtl` and PNG albedo texture output.
- Each run also writes lightweight reconstruction artifacts beside the mesh: `ReconstructionReport.json`, `SparsePoints.ply`, `DensePoints.ply`, `DenseDepthCandidates.csv`, `DenseDepthGrid.csv`, `DenseTsdfVoxels.csv`, `DenseTsdfSurface.ply`, `DenseTsdfMesh.ply`, `DatasetRegressionSummary.json`, and `CameraPoses.csv`. The report includes `bundle_adjustment_summary`, `pose_graph_summary`, `track_graph_summary`, `dense_depth_candidate_summary`, `dense_fusion_summary`, `dense_tsdf_summary`, `dense_tsdf_mesh_summary`, `runtime_mesh_summary`, and `dataset_regression_summary` blocks with BA before/after error, track-quality deltas, pose-graph loop/residual/cycle diagnostics, track graph length/weakness diagnostics, per-view depth-candidate consistency, dense-fusion cross-view consistency, voxel occupancy, near-surface support, mesh connectivity, runtime mesh bridge/boundary diagnostics, texture-readiness, and pass/warn/fail metrics for dense geometry regression.

## Optimization log

This section records both effective and rejected/diagnostic optimization attempts so future work does not repeat the same experiments.

### Effective and retained

- Multi-view matching now attempts bounded exhaustive image-pair matching, closer to the original openMVG + LightGlue flow. Neighboring pairs are always considered, long-baseline pairs pass appearance/match-quality gates, and geometric filtering rejects inconsistent motion models and downweights weak long edges. On the 5-frame `sample_input`, this keeps the same 10/10 image-pair coverage as before.
- Pair filtering now includes a lightweight epipolar-style consensus pass. It combines a fitted line model with median translation consensus and only uses the conservative intersection when enough inliers remain, so structured outliers are rejected without weakening the stable `sample_input` reconstruction metrics.
- Frames now carry a simple centered pinhole camera intrinsics model, and pair filtering includes an essential/fundamental-matrix-style normalized-camera RANSAC pass. This is a lightweight Rust approximation of openMVG's calibrated geometric filtering and is retained only when enough matrix-consistent inliers survive.
- Pose graph diagnostics are now exported in `ReconstructionReport.json`, `DatasetRegressionSummary.json`, and batch CSV output. They track loop-edge count, weak-loop ratio, triangle cycle count, weak-cycle ratio, mean cycle residual, mean/max constraint residual, mean confidence, and frame coverage so future loop-closure and BA changes can be judged against stable regression signals before changing geometry.
- Track graph diagnostics are now exported in `ReconstructionReport.json`, `DatasetRegressionSummary.json`, and batch CSV output. They track mean observations per track, long-track ratio, weak-track ratio, mean management score, and frame coverage so future track pruning/merging changes can be evaluated before affecting geometry.
- Feature tracks now pass through a conservative pre-triangulation filter that removes only weak short tracks, with a safety fallback if filtering would cut too aggressively. This is intended to keep bad datasets from feeding obvious two-view outliers into triangulation while preserving small or already clean datasets.
- Track management now scores track length, confidence, and same-frame conflicts. Track quality is used as a soft weighting/hint instead of aggressively deleting tracks.
- Pose refinement now includes pose-graph-like smoothing, loop-closure consistency checks, numeric camera pose refinement, BA-like sparse point/camera refinement with reprojection gates and Huber-style outlier weighting, and a retained conservative global bundle-adjustment pass. On `sample_input`, the global BA pass improved `ba_after_error` from `0.289647` to `0.235273`, raised `overall_score` from `0.774420` to `0.777279`, and improved `tsdf_mesh_largest_component_ratio` from `0.842407` to `0.938435`; it also lowered `dense_fusion_cross_view_ratio` from `0.043662` to `0.023192`, so future dense association work should be judged against this known side effect.
- Dense depth sampling now expands high-quality tracks with additional local samples and interpolated anchors, increasing dense support without requiring an external MVS model.
- Dense depth grid regularization keeps same-frame depth cells smoother while preserving edges. Low-confidence cells can be lightly pulled toward consistent local neighbors.
- Cross-view depth-grid consistency now scores spatial support, depth agreement, color agreement, baseline, and supporting views. It boosts reliable multi-view depth cells without changing the sparse SfM path.
- Per-view depth-map propagation now projects track-origin dense samples through the SfM camera path into other views as low-weight depth priors. It only fills weak target cells and preserves original observations, making it a conservative MVS-style step rather than a hard depth-map overwrite. `DenseDepthGrid.csv` exports `observed_weight` and `propagated_weight`; `DensePoints.ply` and the report JSON export `propagated_support_ratio`, so propagated-prior-heavy regions can be debugged later without changing production confidence. On `sample_input`, this improved `overall_score` (`0.777088` -> `0.780137`), `dense_geometry_score` (`0.758606` -> `0.770582`), `texture_score` (`0.716435` -> `0.729196`), `dense_depth_coverage` (`0.546094`), `dense_fusion_cross_view_ratio` (`0.023256` -> `0.059289`), and `dense_fusion_mean_consistency` (`0.360993` -> `0.383196`). It reduced `tsdf_mesh_largest_component_ratio` from `0.938682` to `0.908414`, so future mesh work should watch for over-fragmentation when depth priors expand.
- Dense depth samples now retain their originating SfM track index, and production dense fusion applies a conservative track-aware association pass after exact world-bin grouping. Only nearby groups sharing the same track, crossing views, and passing position/depth/color/group-consistency gates are merged. On `sample_input`, this slightly improved `dense_fusion_cross_view_ratio` (`0.023192` -> `0.023256`), `tsdf_mesh_faces` (`1631` -> `1638`), and `tsdf_mesh_largest_component_ratio` (`0.938435` -> `0.938682`) while causing a negligible overall-score change (`0.777279` -> `0.777088`), so it is retained as safer groundwork for view-aware MVS association.
- Conservative sparse-point projected dense-depth anchors are available behind strict observation-agreement gates and covered by unit tests. On `sample_input` the gate does not change output metrics, so this is retained as safe infrastructure rather than a proven quality improvement.
- Dense point quality scoring combines point confidence, local support, depth variance, supporting view count, and normal alignment. This improved dense support and TSDF stability on `sample_input`.
- TSDF runtime surface extraction now uses cube continuity scoring for zero-crossing candidates, reducing priority for isolated candidate cubes.
- Dense TSDF artifact generation now ranks zero-crossing mesh candidates with continuity-aware support. This increased `tsdf_mesh_largest_component_ratio` on `sample_input` and helped retain one dominant component.
- Mesh generation now has a conservative TSDF-supported component-gap bridge prior after zero-crossing surface extraction and before adaptive component filtering. It considers only close boundary-edge pairs across different components, requires compatible normals/tangents plus dense TSDF support along the gap, caps bridges per component pair, and welds the bridge into the mesh so it is a small implicit/voxel-style completion step rather than broad hole filling. On `sample_input`, it appended 46 bridge triangles across 23 accepted pairs and was metric-neutral in the current artifact regression (`overall_score=0.780137`, `surface_mesh_score=0.772910`, `tsdf_mesh_largest_component_ratio=0.908414`), so it is retained as guarded mesh-completion infrastructure. Unit tests cover supported narrow gaps, wide-gap rejection, and opposed-normal rejection.
- Runtime mesh generation now exports `runtime_mesh_summary` in `ReconstructionReport.json` and `runtime_mesh_*` metrics in `DatasetRegressionSummary.json`/batch CSV. This makes the bridge prior measurable across datasets instead of only visible in verbose logs. On `sample_input`, the current values are `runtime_mesh_triangles=1110`, `runtime_mesh_boundary_filled_loops=181`, `runtime_mesh_bridge_triangles=44`, `runtime_mesh_bridge_accepted_pairs=22`, `runtime_mesh_bridge_pair_checks=386337`, `runtime_mesh_bridge_quality_rejected=0`, `runtime_mesh_bridge_near_boundary_edges_after_bridge=428`, `runtime_mesh_bridge_near_boundary_edges_after_repair=71`, `runtime_mesh_bridge_boundary_pressure_score=0.403409`, and `runtime_mesh_final_component_count=4`.
- Mesh bridge candidate search now uses midpoint spatial bins and neighboring-bucket lookup instead of comparing every boundary edge pair. A per-component-pair Top-K candidate pool keeps only the strongest local bridge candidates before global sorting. On `sample_input`, artifact regression scores stayed unchanged, runtime connectivity improved (`runtime_mesh_final_component_count` `7 -> 4` over the pre-spatial-bin baseline), and bridge work stayed close (`46/23` bridges before Top-K, `44/22` after Top-K). Boundary repair pressure remains the next mesh target; the latest diagnostic run reports `181` filled loops and `runtime_mesh_bridge_boundary_pressure_score=0.403409`.
- Texture projection now includes a lightweight camera z-buffer/shadow-map visibility check: candidate surface texels are projected into each camera, compared against nearby sparse/dense support depths in the same projection tile, and downweighted when a closer support point occludes them. On `sample_input`, this was metric-neutral (`overall_score=0.777088`, `texture_score=0.716435`) but is retained because unit tests verify hidden projections are downweighted while near-surface projections are preserved.
- Reconstruction reports now include pose graph metrics, track graph metrics, BA metrics, dense depth-candidate metrics, dense-fusion metrics, dense TSDF support metrics, dense TSDF mesh connectivity metrics, and runtime mesh bridge/boundary metrics. Batch CSV output includes pose graph loop/cycle/residual fields, track graph length/weakness fields, dense depth-candidate consistency, dense-fusion cross-view ratio, mean consistency, weak-group ratio, TSDF mesh faces, and runtime mesh bridge counters.

### Diagnostic only / not yet used for geometry

- Dense sample group consistency is implemented and tested as a diagnostic. It compares cross-view sample world-position agreement, world-depth agreement, color agreement, and camera baseline.
- Per-view dense depth-candidate consistency is implemented and tested as a diagnostic. On `sample_input`, it reports `dense_depth_candidate_mean_consistency=0.515141`, `dense_depth_candidate_cross_view_ratio=1.000000`, and `dense_depth_candidate_weak_ratio=0.000000`. Each run also writes `DenseDepthCandidates.csv` with per-sample consistency for debugging view/region-specific failures. This is retained as a regression signal and shows the current bottleneck is downstream fusion grouping rather than simply missing per-view candidates.
- Directly feeding dense sample group consistency into dense point confidence and depth variance was tested and rejected for now: on `sample_input` it caused TSDF fragmentation and reduced the largest-component ratio. Keep it as a report/regression signal until more datasets prove a safe gating threshold.
- Widening dense fusion bins by changing `DENSE_FUSION_BIN_SCALE` from `24.0` to `22.0` was tested and rejected. It reduced `dense_fusion_cross_view_ratio` from about `0.043662` to about `0.035`, reduced dense points from `710` to `690`, and increased boundary-repair pressure on `sample_input`. Keep the stable scale at `24.0` unless a broader dataset proves otherwise.
- Adding sparse-point projected dense-depth anchors directly into `estimate_dense_depth_samples` was tested and rejected for now. It improved dense coverage (`0.506250`), dense points (`743`), and dense-fusion cross-view ratio (`0.047106`), but it fragmented the TSDF mesh, dropping `tsdf_mesh_largest_component_ratio` from `0.842407` to `0.753950` and reducing overall score to `0.770746`. Revisit only with stricter surface/visibility gating.
- Directly enabling neighboring dense-fusion-bin merging with local position/depth/color/group-consistency gates was tested and rejected for now. It reduced dense points from `710` to `667`, lowered `dense_fusion_cross_view_ratio` from `0.043662` to `0.025487`, dropped `tsdf_mesh_largest_component_ratio` from `0.842407` to `0.486455`, and reduced overall score to `0.752584` on `sample_input`. The helper and unit test are retained for future track-aware clustering experiments, but the production path keeps exact-bin fusion.
- Replacing exact dense fusion bins with a view-aware association key combining world-space bins, reference-camera projection tiles, and depth layers was tested and rejected for now. It increased dense points from `710` to `836`, but split cross-view support (`dense_fusion_cross_view_ratio` `0.043662` -> `0.020335`), lowered `tsdf_mesh_largest_component_ratio` from `0.842407` to `0.548859`, reduced `tsdf_mesh_faces` from `1470` to `1393`, and dropped overall score to `0.756223` on `sample_input`. The helper and unit test are retained as diagnostic groundwork, but production fusion keeps exact world bins until association can be track-aware instead of projection-tile-only.
- Applying the new observed-vs-propagated depth-cell weights directly as a production confidence multiplier was tested and rejected. It kept dense coverage but reduced `overall_score` from `0.780137` to `0.776201`, dropped `surface_mesh_score` from `0.772910` to `0.760365`, and lowered `tsdf_mesh_largest_component_ratio` from `0.908414` to `0.886610` on `sample_input`. The `observed_weight`/`propagated_weight` diagnostics are retained in `DenseDepthGrid.csv`, but they no longer affect production confidence until mesh/TSDF has a better policy.
- Applying the propagated support ratio directly inside runtime/artifact TSDF splatting was also tested and rejected. A mild truncation narrowing and weight reduction for propagated-heavy dense points reduced `overall_score` from `0.780137` to `0.773855`, `surface_mesh_score` from `0.772910` to `0.746401`, `tsdf_mesh_faces` from `1587` to `1396`, and `tsdf_mesh_largest_component_ratio` from `0.908414` to `0.800000`. The `propagated_support_ratio` field is retained for diagnostics/export only.
- Applying the new bridge-quad quality score directly as a production rejection gate was tested and rejected for now. On `sample_input`, it rejected no accepted bridges (`runtime_mesh_bridge_quality_rejected=0`) and the trial run worsened runtime mesh diagnostics versus the Top-K-only bridge path (`runtime_mesh_final_component_count` `4 -> 5`, `runtime_mesh_boundary_filled_loops` `170 -> 178`) while leaving artifact scores unchanged. The quality scoring helper and unit test are retained as diagnostic groundwork, and the exported `runtime_mesh_bridge_quality_rejected` counter remains available for future threshold experiments.
- Bridge-end boundary pressure diagnostics were added but are not used as a production rejection gate yet. On `sample_input`, accepted bridge endpoints have `428` nearby boundary edges immediately after bridge welding and `71` after final boundary repair, with `runtime_mesh_bridge_boundary_pressure_score=0.403409`. This confirms the Top-K bridge prior improves connectivity while still leaving local bridge-end repair work; next production changes should target local bridge-end smoothing/fill rather than broad bridge rejection.
- Directly enabling bridge-end local boundary-loop filling after the normal small-loop repair was tested and rejected. It filled `15` bridge-end loops and appended `70` triangles, but worsened runtime mesh diagnostics on `sample_input`: `runtime_mesh_final_component_count` rose from `4` to `6`, `runtime_mesh_boundary_filled_loops` rose from `181` to `208`, and `runtime_mesh_bridge_boundary_pressure_score` rose from `0.403409` to `0.971591`. The helper and unit test are retained behind test-only compilation as groundwork, but production should not fill bridge-end loops without a stricter topology/pressure improvement gate.
- Sorting bridge-edge candidates and boundary-loop traversal to force deterministic runtime mesh output was tested and rejected for now. It made two consecutive `sample_input` runs identical, but locked in a worse topology (`runtime_mesh_final_component_count=6`, `runtime_mesh_boundary_filled_loops=227`, `runtime_mesh_bridge_boundary_pressure_score=0.471591`) than the current unsorted candidate path. Do not reintroduce simple lexical sorting as a determinism fix; future determinism work needs a quality-preserving tie-breaker that ranks by bridge support/topology, not raw vertex ids.

### Current sample regression anchor

Latest validated `sample_input` run:

- `cargo test`: 98 passed
- `overall_score`: 0.780137
- `sfm_score`: 0.814083
- `dense_geometry_score`: 0.770582
- `surface_mesh_score`: 0.772910
- `texture_score`: 0.729196
- `track_graph_mean_observation_count`: 3.176471
- `track_graph_long_track_ratio`: 0.352941
- `track_graph_weak_track_ratio`: 0.000000
- `track_graph_mean_management_score`: 0.828975
- `track_graph_frame_coverage_ratio`: 1.000000
- `pose_graph_loop_edge_count`: 3
- `pose_graph_weak_loop_edge_ratio`: 0.000000
- `pose_graph_cycle_count`: 10
- `pose_graph_weak_cycle_ratio`: 0.000000
- `pose_graph_mean_cycle_residual`: 0.026422
- `pose_graph_mean_constraint_residual`: 0.045382
- `pose_graph_frame_coverage_ratio`: 1.000000
- `dense_point_count`: 759
- `dense_depth_coverage`: 0.546094
- `dense_depth_candidate_mean_consistency`: 0.514280
- `dense_depth_candidate_cross_view_ratio`: 0.962963
- `dense_depth_candidate_weak_ratio`: 0.000000
- `dense_fusion_cross_view_ratio`: 0.059289
- `dense_fusion_mean_consistency`: 0.383196
- `dense_fusion_weak_group_ratio`: 0.000000
- `ba_before_error`: 0.289647
- `ba_after_error`: 0.235273
- `ba_reprojection_improvement`: 0.054374
- `runtime_mesh_triangles`: 1110
- `runtime_mesh_boundary_filled_loops`: 181
- `runtime_mesh_bridge_triangles`: 44
- `runtime_mesh_bridge_accepted_pairs`: 22
- `runtime_mesh_bridge_pair_checks`: 386337
- `runtime_mesh_bridge_candidate_pairs`: 24771
- `runtime_mesh_bridge_support_rejected`: 5377
- `runtime_mesh_bridge_geometry_rejected`: 8089
- `runtime_mesh_bridge_quality_rejected`: 0
- `runtime_mesh_bridge_near_boundary_edges_after_bridge`: 428
- `runtime_mesh_bridge_near_boundary_edges_after_repair`: 71
- `runtime_mesh_bridge_boundary_pressure_score`: 0.403409
- `runtime_mesh_final_component_count`: 4
- `tsdf_mesh_faces`: 1587
- `tsdf_mesh_largest_component_ratio`: 0.908414

### Next optimization target

The current bottleneck is no longer just missing per-view depth coverage. The latest propagation pass raised dense coverage and cross-view fusion support, and the first guarded mesh bridge prior now gives runtime mesh generation a small TSDF-supported completion mechanism with exported runtime mesh diagnostics. Next work should use those diagnostics to tune the bridge prior across more datasets, then expand it into a stronger implicit/voxel completion prior before more aggressive MVS expansion.

## Current limitations

- The reconstruction now has a lightweight dense-support layer and BA-like diagnostics, but it is still not a true dense multi-view stereo or full nonlinear bundle-adjustment pipeline.
- Surface extraction is still heuristic and can over-smooth or inflate thin structures, though dense points now contribute a TSDF-like narrow surface band, a fused TSDF support grid, TSDF-guided vertex projection, and a conservative supported-gap bridge prior instead of only broad point density.
- Texture baking now has a lightweight z-buffer-style projection visibility check, but it is still not a full per-camera image reprojection baker with real rasterized shadow maps, seam optimization, or photometric exposure solving.

## Usage

```powershell
cargo run -- --input-path C:\path\to\images
cargo run -- --dataset-root C:\path\to\dataset_root
cargo run -- --input-path C:\Users\cbxaf\Pictures\test_object --equiv-focal-length-mm 26 --focal-length-mm 4.941 --gpu-debug
```

Optional flags:

```text
-O, --output-path   custom output mesh path
--dataset-root      batch-regression root containing one image-set directory per dataset
-D, --device        cpu | cuda
--api               auto | d3d12 | vulkan
--no-delight        disable delight metadata in the pipeline
--gpu-debug         print verbose stage logs
--equiv-focal-length-mm <mm>   35mm-equivalent focal length override for pinhole intrinsics
--focal-length-mm <mm>         physical focal length metadata fallback
```

Default output path:

```text
<input-dir>\Output\Mesh.glb
```

Additional generated artifacts:

```text
<input-dir>\Output\ReconstructionReport.json
<input-dir>\Output\SparsePoints.ply
<input-dir>\Output\DensePoints.ply
<input-dir>\Output\DenseDepthGrid.csv
<input-dir>\Output\DenseTsdfVoxels.csv
<input-dir>\Output\DenseTsdfSurface.ply
<input-dir>\Output\DenseTsdfMesh.ply
<input-dir>\Output\DatasetRegressionSummary.json
<input-dir>\Output\CameraPoses.csv
```

Batch regression mode treats each image-containing subdirectory under `--dataset-root` as one dataset. It writes each dataset's mesh and artifacts to:

```text
<dataset-root>\BatchOutput\<dataset-name>\Mesh.glb
<dataset-root>\BatchOutput\<dataset-name>\DatasetRegressionSummary.json
```

It also writes a rollup:

```text
<dataset-root>\BatchOutput\DatasetBatchSummary.json
<dataset-root>\BatchOutput\DatasetBatchSummary.csv
```

The CSV rollup includes pass/warn/fail status, overall score, SfM score, dense-geometry score, surface-mesh score, texture score, frame and point counts, dense depth-candidate diagnostics, dense-fusion diagnostics, BA before/after error and improvement metrics, TSDF mesh faces, runtime mesh bridge/boundary counters, and output paths for each dataset.

## Example runs

```powershell
cargo run --example 1_cli_sample
cargo run --example 2_export_obj
cargo run --example 3_loop_fill
cargo run --example 4_loop_regularization
cargo run --example 5_shell_transition
```

## Suggested next steps

- strengthen the current lightweight SfM front-end with real nonlinear bundle adjustment, stronger loop-closure validation, and larger-baseline multi-view matching
- replace the heuristic surface generation with true mesh reconstruction from sparse or dense geometry
- harden `.glb` export with richer materials, atlas controls, true z-buffered texture projection, and validation coverage
- introduce optional GPU acceleration crates once the core data model is stable
