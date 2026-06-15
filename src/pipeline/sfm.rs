use crate::error::Result;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

mod ba;
use ba::{
    finalize_ba_metrics, jointly_refine_geometry, run_global_bundle_adjustment,
    summarize_sparse_ba_metrics,
};
mod camera_database;
mod exif;
mod external;
mod frontend;
use frontend::{CsvExternalSfmProvider, SfmFrontendProvider};
mod geometry_filter;
use geometry_filter::filter_pair_matches;
mod features;
use features::discover_frames;
mod matching;
use matching::load_or_match_frames;
mod pose_graph;
use pose_graph::{
    estimate_camera_poses, estimate_pose_graph_metrics, estimate_pose_stability,
    refine_camera_poses,
};
mod triangulation;
use triangulation::triangulate_sparse_points;
mod tracks;
use tracks::{build_feature_tracks, filter_feature_tracks, track_management_score};

const MAX_MATCHES_PER_PAIR: usize = 48;
const MAX_MATCH_FRAME_DISTANCE: usize = 2;
const EXHAUSTIVE_MATCH_FRAME_LIMIT: usize = 64;

mod types;
pub use types::*;

#[derive(Debug, Clone)]
pub struct StructureFromMotion {
    tmp_dir: PathBuf,
    verbose: bool,
    camera_override: Option<CameraOverride>,
}

impl StructureFromMotion {
    pub fn new(tmp_dir: PathBuf, verbose: bool) -> Self {
        Self {
            tmp_dir,
            verbose,
            camera_override: None,
        }
    }

    pub fn with_camera_override(mut self, camera_override: Option<CameraOverride>) -> Self {
        self.camera_override = camera_override;
        self
    }

    pub fn process(&self, input_path: &Path, delight_enabled: bool) -> Result<SfmResult> {
        let frontend = CsvExternalSfmProvider::new(&self.tmp_dir);
        if self.verbose {
            println!("SfM frontend provider: {}", frontend.name());
        }
        let frames = discover_frames(input_path, self.camera_override, &frontend)?;
        let raw_pair_matches = load_or_match_frames(&frames, &frontend)?;
        let pair_matches = filter_pair_matches(&frames, &raw_pair_matches);
        let raw_feature_tracks = build_feature_tracks(&pair_matches);
        let feature_tracks = filter_feature_tracks(&raw_feature_tracks);
        let initial_camera_poses = estimate_camera_poses(&frames, &pair_matches);
        let camera_poses = refine_camera_poses(&initial_camera_poses, &pair_matches);
        let raw_sparse_points = triangulate_sparse_points(&frames, &feature_tracks, &camera_poses);
        let sparse_points = optimize_sparse_points(&raw_sparse_points, &pair_matches);
        let ba_before_metrics = summarize_sparse_ba_metrics(&sparse_points);
        let track_consistency = estimate_track_consistency(&feature_tracks);
        let pose_stability = estimate_pose_stability(&camera_poses);
        let (camera_poses, sparse_points) = jointly_refine_geometry(
            camera_poses,
            sparse_points,
            &frames,
            &feature_tracks,
            track_consistency,
            pose_stability,
        );
        let (camera_poses, sparse_points) =
            run_global_bundle_adjustment(camera_poses, sparse_points, &frames, &feature_tracks);
        let sparse_points = filter_sparse_points(&sparse_points, track_consistency, pose_stability);
        let ba_metrics = finalize_ba_metrics(ba_before_metrics, &sparse_points);
        let dense_estimate = super::dense::estimate_dense_geometry(
            &frames,
            &feature_tracks,
            &camera_poses,
            &sparse_points,
        );
        let pose_graph_metrics =
            estimate_pose_graph_metrics(frames.len(), &pair_matches, &camera_poses);
        let track_graph_metrics = estimate_track_graph_metrics(frames.len(), &feature_tracks);
        let sparse_bounds = dense_estimate.sparse_bounds;
        let dense_depth_coverage = dense_estimate.dense_depth_coverage;

        let frame_count = frames.len().max(1);
        let total_keypoints: usize = frames.iter().map(|frame| frame.features.len()).sum();
        let average_aspect_ratio = frames
            .iter()
            .map(|frame| frame.width as f32 / frame.height as f32)
            .sum::<f32>()
            / frame_count as f32;
        let average_brightness =
            frames.iter().map(|frame| frame.average_luma).sum::<f32>() / frame_count as f32;
        let average_contrast =
            frames.iter().map(|frame| frame.contrast).sum::<f32>() / frame_count as f32;
        let average_edge_density =
            frames.iter().map(|frame| frame.edge_density).sum::<f32>() / frame_count as f32;
        let mean_match_score = if pair_matches.is_empty() {
            0.0
        } else {
            pair_matches.iter().map(|pair| pair.mean_score).sum::<f32>() / pair_matches.len() as f32
        };
        let optimized_match_ratio = if pair_matches.is_empty() {
            0.0
        } else {
            pair_matches
                .iter()
                .map(|pair| pair.inlier_ratio)
                .sum::<f32>()
                / pair_matches.len() as f32
        };
        let mean_track_views = if sparse_points.is_empty() {
            0.0
        } else {
            sparse_points
                .iter()
                .map(|point| point.view_count as f32)
                .sum::<f32>()
                / sparse_points.len() as f32
        };
        let feature_strength =
            ((average_contrast * 0.35) + (average_edge_density * 0.35) + (mean_match_score * 0.30))
                .clamp(0.0, 1.0);
        let point_count = sparse_points.len().max(total_keypoints).min(65_536);
        let dense_point_count = dense_estimate.dense_points.len().min(262_144);
        let dense_depth_cell_count = dense_estimate.dense_depth_grid.len().min(262_144);
        let extents = sparse_bounds.size();
        let estimated_radius =
            ((extents[0].max(extents[1]).max(extents[2])) * 0.55 + 0.25).clamp(0.35, 2.5);
        let bounds_center = sparse_bounds.center();
        let center_offset = [
            -bounds_center[0],
            -bounds_center[1] - estimated_radius * 0.05,
            -bounds_center[2],
        ];
        let reconstruction_quality = ((sparse_points.len() as f32 / 512.0) * 0.28
            + (dense_estimate.dense_points.len() as f32 / 4096.0).clamp(0.0, 1.0) * 0.12
            + mean_match_score * 0.35
            + optimized_match_ratio * 0.16
            + (mean_track_views / 4.0).clamp(0.0, 1.0) * 0.05
            + dense_depth_coverage * 0.03
            + pose_stability * 0.025
            + track_consistency * 0.025)
            .clamp(0.0, 1.0);

        if self.verbose {
            if let (Some(first), Some(last)) = (frames.first(), frames.last()) {
                println!(
                    "Frame set: {} -> {}",
                    first.path.display(),
                    last.path.display()
                );
            }
            println!(
                "SfM stage: {} frame(s), features={}, pairs={}, loops={}, weak_loops={:.3}, cycles={}, cycle_residual={:.3}, weak_cycles={:.3}, pose_residual={:.3}, pose_coverage={:.3}, tracks={}, track_obs={:.2}, long_tracks={:.3}, weak_tracks={:.3}, sparse_points={}/{}, dense_samples={}, dense_cells={}, dense_points={}, dense_coverage={:.3}, depth_candidate_consistency={:.3}, depth_candidate_cross_view={:.3}, dense_fusion={:.3}, weak_groups={:.3}, cross_view_groups={:.3}, track_aware_groups={:.3}, match_score={:.3}, inliers={:.3}, track_views={:.2}, pose_stability={:.3}, track_consistency={:.3}, ba_error={:.3}->{:.3}, quality={:.3}, delight={}",
                frame_count,
                total_keypoints,
                pair_matches.len(),
                pose_graph_metrics.loop_edge_count,
                pose_graph_metrics.weak_loop_edge_ratio,
                pose_graph_metrics.cycle_count,
                pose_graph_metrics.mean_cycle_residual,
                pose_graph_metrics.weak_cycle_ratio,
                pose_graph_metrics.mean_constraint_residual,
                pose_graph_metrics.frame_coverage_ratio,
                feature_tracks.len(),
                track_graph_metrics.mean_observation_count,
                track_graph_metrics.long_track_ratio,
                track_graph_metrics.weak_track_ratio,
                sparse_points.len(),
                raw_sparse_points.len(),
                dense_estimate.dense_depth_samples.len(),
                dense_estimate.dense_depth_grid.len(),
                dense_estimate.dense_points.len(),
                dense_depth_coverage,
                dense_estimate
                    .dense_depth_candidate_metrics
                    .mean_consistency,
                dense_estimate
                    .dense_depth_candidate_metrics
                    .cross_view_candidate_ratio,
                dense_estimate.dense_fusion_metrics.mean_group_consistency,
                dense_estimate.dense_fusion_metrics.weak_group_ratio,
                dense_estimate.dense_fusion_metrics.cross_view_group_ratio,
                dense_estimate.dense_fusion_metrics.track_aware_group_ratio,
                mean_match_score,
                optimized_match_ratio,
                mean_track_views,
                pose_stability,
                track_consistency,
                ba_metrics.before_mean_reprojection_error,
                ba_metrics.after_mean_reprojection_error,
                reconstruction_quality,
                delight_enabled
            );
            println!("SfM cache dir: {}", self.tmp_dir.display());
        }

        Ok(SfmResult {
            frames,
            pair_matches,
            feature_tracks,
            camera_poses,
            sparse_points,
            dense_depth_samples: dense_estimate.dense_depth_samples,
            dense_depth_grid: dense_estimate.dense_depth_grid,
            dense_points: dense_estimate.dense_points,
            sparse_bounds,
            point_count,
            dense_point_count,
            dense_depth_cell_count,
            estimated_radius,
            center_offset,
            delight_applied: delight_enabled,
            average_aspect_ratio,
            average_brightness,
            feature_strength,
            reconstruction_quality,
            optimized_match_ratio,
            mean_track_views,
            pose_stability,
            track_consistency,
            dense_depth_coverage,
            dense_depth_candidate_metrics: dense_estimate.dense_depth_candidate_metrics,
            dense_fusion_metrics: dense_estimate.dense_fusion_metrics,
            pose_graph_metrics,
            track_graph_metrics,
            ba_metrics,
        })
    }
}

fn optimize_sparse_points(
    points: &[SparsePoint],
    pair_matches: &[FramePairMatch],
) -> Vec<SparsePoint> {
    if points.is_empty() {
        return Vec::new();
    }

    let mut optimized = points.to_vec();
    let average_inlier_ratio = if pair_matches.is_empty() {
        0.0
    } else {
        pair_matches
            .iter()
            .map(|pair| pair.inlier_ratio)
            .sum::<f32>()
            / pair_matches.len() as f32
    };

    let centroid = {
        let mut center = [0.0_f32; 3];
        for point in &optimized {
            center[0] += point.position[0];
            center[1] += point.position[1];
            center[2] += point.position[2];
        }
        let inv = 1.0 / optimized.len() as f32;
        [center[0] * inv, center[1] * inv, center[2] * inv]
    };

    for point in &mut optimized {
        let error_score = (1.0 - point.reprojection_error / 0.28).clamp(0.0, 1.0);
        let confidence = (point.confidence * 0.52
            + average_inlier_ratio * 0.22
            + point.track_quality * 0.18
            + error_score * 0.08)
            .clamp(0.05, 1.0);
        point.position[0] = point.position[0] * 0.82 + centroid[0] * 0.18;
        point.position[1] = point.position[1] * 0.82 + centroid[1] * 0.18;
        point.position[2] = point.position[2] * 0.88 + centroid[2] * 0.12;
        point.confidence = confidence;
        point.view_direction = normalize3(point.view_direction);
        point.depth_hint = point.depth_hint * 0.88 + centroid[2] * 0.12;
        point.depth_tolerance = (point.depth_tolerance
            * (1.05 - confidence * 0.08 + point.reprojection_error * 0.06))
            .clamp(0.03, 0.35);
        point.track_quality = (point.track_quality * 0.82 + error_score * 0.18).clamp(0.0, 1.0);
        point.view_count = if confidence > 0.9 {
            4
        } else if confidence > 0.8 {
            3
        } else {
            point.view_count.max(2)
        };
    }

    optimized
}

fn estimate_track_consistency(feature_tracks: &[FeatureTrack]) -> f32 {
    if feature_tracks.is_empty() {
        return 0.0;
    }

    let mut total = 0.0;
    let mut weight_sum = 0.0;
    for track in feature_tracks {
        let length_score = (track.observations.len() as f32 / 4.0).clamp(0.0, 1.0);
        let management_score = track_management_score(track);
        let weight = (0.35 + management_score * 0.65).clamp(0.35, 1.0);
        total += (track.mean_score * 0.54 + length_score * 0.30 + management_score * 0.16) * weight;
        weight_sum += weight;
    }
    (total / weight_sum.max(1e-6)).clamp(0.0, 1.0)
}

fn estimate_track_graph_metrics(
    frame_count: usize,
    feature_tracks: &[FeatureTrack],
) -> TrackGraphMetrics {
    if feature_tracks.is_empty() {
        return TrackGraphMetrics::default();
    }

    let mut covered_frames = HashSet::new();
    let mut observation_sum = 0_usize;
    let mut long_track_count = 0_usize;
    let mut weak_track_count = 0_usize;
    let mut score_sum = 0.0_f32;
    let mut management_sum = 0.0_f32;

    for track in feature_tracks {
        observation_sum += track.observations.len();
        if track.observations.len() >= 4 {
            long_track_count += 1;
        }
        let management_score = track_management_score(track);
        if track.mean_score < 0.68 || management_score < 0.55 {
            weak_track_count += 1;
        }
        score_sum += track.mean_score;
        management_sum += management_score;
        for observation in &track.observations {
            covered_frames.insert(observation.frame_index);
        }
    }

    let track_count = feature_tracks.len();
    TrackGraphMetrics {
        track_count,
        mean_observation_count: observation_sum as f32 / track_count as f32,
        long_track_ratio: long_track_count as f32 / track_count as f32,
        weak_track_ratio: weak_track_count as f32 / track_count as f32,
        mean_track_score: score_sum / track_count as f32,
        mean_management_score: management_sum / track_count as f32,
        frame_coverage_ratio: if frame_count == 0 {
            0.0
        } else {
            covered_frames.len() as f32 / frame_count as f32
        },
    }
}

fn filter_sparse_points(
    points: &[SparsePoint],
    track_consistency: f32,
    pose_stability: f32,
) -> Vec<SparsePoint> {
    if points.is_empty() {
        return Vec::new();
    }
    if points.len() <= 4 {
        return points.to_vec();
    }

    let centroid = {
        let mut center = [0.0_f32; 3];
        for point in points {
            center[0] += point.position[0];
            center[1] += point.position[1];
            center[2] += point.position[2];
        }
        let inv = 1.0 / points.len() as f32;
        [center[0] * inv, center[1] * inv, center[2] * inv]
    };
    let bounds = compute_bounds(points);
    let extents = bounds.size();
    let support_radius =
        ((extents[0] * extents[0] + extents[1] * extents[1] + extents[2] * extents[2]).sqrt()
            * 0.28)
            .clamp(0.08, 0.45);
    let support_radius_sq = support_radius * support_radius;
    let average_tolerance = points
        .iter()
        .map(|point| point.depth_tolerance)
        .sum::<f32>()
        / points.len() as f32;
    let keep_threshold =
        (0.26 - track_consistency * 0.04 - pose_stability * 0.03).clamp(0.16, 0.28);

    let mut scored = Vec::with_capacity(points.len());
    for (index, point) in points.iter().copied().enumerate() {
        let mut support_sum = 0.0_f32;
        let mut support_weight = 0.0_f32;
        let mut neighbor_center = [0.0_f32; 3];

        for (neighbor_index, neighbor) in points.iter().copied().enumerate() {
            if index == neighbor_index {
                continue;
            }

            let dx = point.position[0] - neighbor.position[0];
            let dy = point.position[1] - neighbor.position[1];
            let dz = point.position[2] - neighbor.position[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let weight = (-(dist_sq) / (support_radius_sq * 2.0)).exp() * neighbor.confidence;
            support_sum += weight;
            support_weight += neighbor.confidence.max(1e-4);
            neighbor_center[0] += neighbor.position[0] * weight;
            neighbor_center[1] += neighbor.position[1] * weight;
            neighbor_center[2] += neighbor.position[2] * weight;
        }

        let local_support = if support_weight <= 1e-6 {
            0.0
        } else {
            (support_sum / support_weight).clamp(0.0, 1.0)
        };
        let centroid_delta = [
            point.position[0] - centroid[0],
            point.position[1] - centroid[1],
            point.position[2] - centroid[2],
        ];
        let centroid_distance = (centroid_delta[0] * centroid_delta[0]
            + centroid_delta[1] * centroid_delta[1]
            + centroid_delta[2] * centroid_delta[2])
            .sqrt();
        let centroid_score = (1.0 - centroid_distance / (support_radius * 2.4)).clamp(0.0, 1.0);
        let view_score = (point.view_count as f32 / 4.0).clamp(0.25, 1.0);
        let tolerance_score =
            (1.0 - point.depth_tolerance / (average_tolerance * 1.75).max(0.06)).clamp(0.0, 1.0);
        let reprojection_score = (1.0 - point.reprojection_error / 0.30).clamp(0.0, 1.0);
        let score = (point.confidence * 0.45
            + local_support * 0.20
            + point.track_quality * 0.12
            + centroid_score * 0.08
            + view_score * 0.07
            + tolerance_score * 0.05
            + reprojection_score * 0.03)
            .clamp(0.0, 1.0);

        let mut filtered = point;
        if support_sum > 1e-6 {
            let inv = 1.0 / support_sum;
            let blended_center = [
                neighbor_center[0] * inv,
                neighbor_center[1] * inv,
                neighbor_center[2] * inv,
            ];
            let blend = (0.06 + local_support * 0.06).clamp(0.04, 0.12);
            filtered.position[0] = point.position[0] * (1.0 - blend) + blended_center[0] * blend;
            filtered.position[1] = point.position[1] * (1.0 - blend) + blended_center[1] * blend;
            filtered.position[2] = point.position[2] * (1.0 - blend) + blended_center[2] * blend;
        }
        filtered.confidence = (point.confidence * 0.70
            + score * 0.22
            + track_consistency * 0.03
            + point.track_quality * 0.05)
            .clamp(0.05, 1.0);
        filtered.depth_hint = filtered.position[2];
        filtered.depth_tolerance = (point.depth_tolerance
            * (0.96 + (1.0 - score) * 0.04 + point.reprojection_error * 0.03))
            .clamp(0.03, 0.35);
        filtered.view_direction = normalize3(filtered.view_direction);

        scored.push((filtered, score, local_support));
    }

    scored.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1));
    let min_keep = points.len().min(5).max(4);
    let mut kept = Vec::with_capacity(scored.len());
    for (index, (point, score, local_support)) in scored.into_iter().enumerate() {
        if index < min_keep
            || score >= keep_threshold
            || local_support >= 0.42
            || (point.track_quality > 0.72 && point.reprojection_error < 0.18)
        {
            kept.push(point);
        }
    }

    kept
}

fn compute_bounds(points: &[SparsePoint]) -> BoundingBox {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];

    for point in points {
        for axis in 0..3 {
            min[axis] = min[axis].min(point.position[axis]);
            max[axis] = max[axis].max(point.position[axis]);
        }
    }

    if points.is_empty() {
        min = [-0.5, -0.5, -0.5];
        max = [0.5, 0.5, 0.5];
    } else {
        for axis in 0..3 {
            if (max[axis] - min[axis]).abs() < 1e-4 {
                min[axis] -= 0.25;
                max[axis] += 0.25;
            }
        }
    }

    BoundingBox { min, max }
}

pub(super) fn track_color(track: &FeatureTrack, frames: &[FrameInfo]) -> [f32; 3] {
    let mut color = [0.0_f32; 3];
    for observation in &track.observations {
        let frame = &frames[observation.frame_index];
        let feature = &frame.features[observation.feature_index];
        color[0] += feature.color[0] * 0.8 + frame.average_color[0] * 0.2;
        color[1] += feature.color[1] * 0.8 + frame.average_color[1] * 0.2;
        color[2] += feature.color[2] * 0.8 + frame.average_color[2] * 0.2;
    }
    let inv = 1.0 / track.observations.len().max(1) as f32;
    [color[0] * inv, color[1] * inv, color[2] * inv]
}

pub(super) fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-6 {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

#[cfg(test)]
mod tests {
    use super::super::dense::{
        DENSE_DEPTH_GRID_SIZE, build_dense_depth_grid, dense_depth_cell_index,
        dense_depth_cell_to_sample, dense_depth_cross_view_consistency,
        dense_depth_sample_candidate_consistency, dense_point_quality_score,
        dense_sample_group_consistency, dense_sample_world_position,
        estimate_dense_depth_candidate_metrics, estimate_dense_depth_samples,
        filter_dense_depth_grid_consistency, fuse_dense_depth_samples,
        maybe_insert_projected_dense_anchor, merge_neighboring_dense_fusion_groups,
        merge_track_aware_dense_fusion_groups, project_sparse_point_to_dense_uv,
        propagate_track_projected_depth_cells, regularize_dense_depth_grid,
        view_aware_dense_fusion_key,
    };
    use super::ba::{
        camera_reprojection_error, huber_weight, refine_camera_pose_by_numeric_search,
        refine_point_by_numeric_gradient, track_reprojection_error,
    };
    use super::external::{
        external_feature_json_path, external_feature_path, external_match_json_path,
        external_match_path,
    };
    use super::features::{
        analyze_frame, discover_frames, estimate_default_intrinsics, estimate_intrinsics,
    };
    use super::frontend::{CsvExternalSfmProvider, SfmFrontendProvider};
    use super::geometry_filter::{
        epipolar_geometry_inliers, essential_matrix_ransac_inliers, estimate_pair_motion_model,
        pair_motion_model_residual,
    };
    use super::matching::{
        augment_spatially_consistent_matches, descriptor_similarity,
        loop_closure_consistency_score, pair_confidence,
    };
    use super::triangulation::{
        ObservationRay, camera_normalized_observation, observation_ray,
        triangulate_rays_least_squares, triangulate_sparse_points,
    };
    use super::{
        CameraPose, DenseDepthCell, DenseDepthSample, DensePoint, Descriptor, Feature,
        FeatureObservation, FeatureTrack, FrameInfo, FramePairMatch, Keypoint, Match, SfmResult,
        SparsePoint, build_feature_tracks, compute_bounds, estimate_camera_poses,
        estimate_pose_graph_metrics, estimate_pose_stability, estimate_track_consistency,
        estimate_track_graph_metrics, filter_feature_tracks, filter_pair_matches,
        filter_sparse_points, jointly_refine_geometry, normalize3, optimize_sparse_points,
        refine_camera_poses, run_global_bundle_adjustment, track_management_score,
    };
    use image::{ImageBuffer, Rgb};
    use std::collections::{HashMap, HashSet};
    use std::path::PathBuf;

    #[test]
    fn analyzes_image_dimensions_and_features() {
        let path = std::env::temp_dir().join("aiholoimager_rust_sfm_test.png");
        let image: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(16, 16, |x, y| {
            if (x / 2 + y / 2) % 2 == 0 {
                Rgb([255, 255, 255])
            } else {
                Rgb([0, 0, 0])
            }
        });
        image.save(&path).expect("test image should save");

        let tmp_dir = std::env::temp_dir().join("aiholoimager_rust_sfm_test_tmp");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let frontend = CsvExternalSfmProvider::new(&tmp_dir);
        let frame = analyze_frame(&path, 0, None, &frontend).expect("analysis should succeed");
        assert_eq!(frame.width, 16);
        assert_eq!(frame.height, 16);
        assert_eq!(frame.intrinsics.principal_x, 8.0);
        assert_eq!(frame.intrinsics.principal_y, 8.0);
        assert!(frame.intrinsics.focal_x > 16.0);
        assert!(frame.contrast > 0.0);
        assert!(!frame.features.is_empty());

        let _ = std::fs::remove_file(PathBuf::from(path));
        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    #[test]
    fn external_feature_csv_overrides_fallback_features() {
        let input_dir = std::env::temp_dir().join("aiholoimager_rust_external_feature_input");
        let tmp_dir = std::env::temp_dir().join("aiholoimager_rust_external_feature_tmp");
        let _ = std::fs::remove_dir_all(&input_dir);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&input_dir).expect("input dir should be created");
        std::fs::create_dir_all(tmp_dir.join("sfm_features"))
            .expect("feature dir should be created");
        let image_path = input_dir.join("frame.png");
        let image: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_fn(12, 12, |x, y| Rgb([(x * 12) as u8, (y * 12) as u8, 80]));
        image.save(&image_path).expect("test image should save");
        let descriptor = (0..25)
            .map(|index| format!("{:.3}", index as f32 * 0.01))
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(
            external_feature_path(&tmp_dir, 0),
            format!("x,y,response,d0,d1,d2,d3,d4,d5,d6,d7,d8,d9,d10,d11,d12,d13,d14,d15,d16,d17,d18,d19,d20,d21,d22,d23,d24,r,g,b\n3.0,4.0,0.91,{descriptor},0.2,0.3,0.4\n"),
        )
        .expect("external feature file should save");

        let frontend = CsvExternalSfmProvider::new(&tmp_dir);
        let frames = discover_frames(&input_dir, None, &frontend).expect("frames should load");

        assert_eq!(frames.len(), 1);
        assert!(frames[0].used_external_features);
        assert_eq!(frames[0].features.len(), 1);
        assert_eq!(frames[0].features[0].keypoint.x, 3.0);
        assert_eq!(frames[0].features[0].keypoint.y, 4.0);
        assert!((frames[0].features[0].color[2] - 0.4).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(input_dir);
        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    #[test]
    fn external_feature_json_accepts_variable_descriptor_length() {
        let input_dir = std::env::temp_dir().join("aiholoimager_rust_external_feature_json_input");
        let tmp_dir = std::env::temp_dir().join("aiholoimager_rust_external_feature_json_tmp");
        let _ = std::fs::remove_dir_all(&input_dir);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&input_dir).expect("input dir should be created");
        std::fs::create_dir_all(tmp_dir.join("sfm_features"))
            .expect("feature dir should be created");
        let image_path = input_dir.join("frame.png");
        let image: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_fn(12, 12, |x, y| Rgb([(x * 12) as u8, (y * 12) as u8, 80]));
        image.save(&image_path).expect("test image should save");
        let descriptor = (0..32)
            .map(|index| format!("{:.3}", index as f32 * 0.01))
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(
            external_feature_json_path(&tmp_dir, 0),
            format!(
                "{{\"features\":[{{\"x\":5.0,\"y\":6.0,\"response\":0.93,\"descriptor\":[{descriptor}],\"color\":[0.1,0.2,0.9]}}]}}"
            ),
        )
        .expect("external feature json should save");

        let frontend = CsvExternalSfmProvider::new(&tmp_dir);
        let frames = discover_frames(&input_dir, None, &frontend).expect("frames should load");

        assert_eq!(frames.len(), 1);
        assert!(frames[0].used_external_features);
        assert_eq!(frames[0].features.len(), 1);
        assert_eq!(frames[0].features[0].keypoint.x, 5.0);
        assert_eq!(frames[0].features[0].keypoint.y, 6.0);
        assert!((frames[0].features[0].color[2] - 0.9).abs() < 1e-6);
        assert!(frames[0]
            .features[0]
            .descriptor
            .values
            .iter()
            .any(|value| value.abs() > 1e-6));

        let _ = std::fs::remove_dir_all(input_dir);
        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    #[test]
    fn csv_frontend_provider_prepares_external_protocol() {
        let tmp_dir = std::env::temp_dir().join("aiholoimager_rust_frontend_provider_tmp");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let frontend = CsvExternalSfmProvider::new(&tmp_dir);

        frontend
            .prepare()
            .expect("frontend should prepare protocol");

        assert_eq!(frontend.name(), "csv_external");
        assert!(tmp_dir.join("SfMExternalProtocol.md").exists());
        assert!(tmp_dir.join("sfm_features").is_dir());
        assert!(tmp_dir.join("sfm_matches").is_dir());

        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    #[test]
    fn default_intrinsics_use_centered_pinhole_model() {
        let intrinsics = estimate_default_intrinsics(80, 40);

        assert_eq!(intrinsics.principal_x, 40.0);
        assert_eq!(intrinsics.principal_y, 20.0);
        assert_eq!(intrinsics.focal_x, intrinsics.focal_y);
        assert!(intrinsics.focal_x > 80.0);
        assert_eq!(
            intrinsics.source,
            super::CameraIntrinsicsSource::DefaultEstimate
        );
        assert!((intrinsics.confidence - 0.35).abs() < 1e-6);
    }

    #[test]
    fn equivalent_focal_length_overrides_default_intrinsics() {
        let intrinsics = estimate_intrinsics(
            4000,
            3000,
            Some(super::CameraOverride {
                focal_length_mm: Some(4.941),
                equivalent_focal_length_mm: Some(26.0),
                sensor_diagonal_mm: None,
                camera_make: None,
                camera_model: None,
                focal_length_source: Some(super::CameraIntrinsicsSource::PhysicalFocalOverride),
                equivalent_focal_length_source: Some(
                    super::CameraIntrinsicsSource::EquivalentFocalOverride,
                ),
                radial_k1: None,
                radial_k2: None,
            }),
        );

        assert_eq!(intrinsics.principal_x, 2000.0);
        assert_eq!(intrinsics.principal_y, 1500.0);
        assert!(intrinsics.focal_x > 2900.0);
        assert!(intrinsics.focal_x < 3100.0);
        assert_eq!(
            intrinsics.source,
            super::CameraIntrinsicsSource::EquivalentFocalOverride
        );
        assert!((intrinsics.confidence - 0.85).abs() < 1e-6);
    }

    #[test]
    fn physical_focal_length_records_lower_confidence_source() {
        let intrinsics = estimate_intrinsics(
            4000,
            3000,
            Some(super::CameraOverride {
                focal_length_mm: Some(4.941),
                equivalent_focal_length_mm: None,
                sensor_diagonal_mm: None,
                camera_make: None,
                camera_model: None,
                focal_length_source: Some(super::CameraIntrinsicsSource::PhysicalFocalOverride),
                equivalent_focal_length_source: None,
                radial_k1: None,
                radial_k2: None,
            }),
        );

        assert_eq!(
            intrinsics.source,
            super::CameraIntrinsicsSource::PhysicalFocalOverride
        );
        assert!((intrinsics.confidence - 0.65).abs() < 1e-6);
        assert!(intrinsics.focal_x > 4000.0);
    }

    #[test]
    fn exif_focal_length_records_exif_source() {
        let intrinsics = estimate_intrinsics(
            4000,
            3000,
            Some(super::CameraOverride {
                focal_length_mm: Some(4.941),
                equivalent_focal_length_mm: Some(26.0),
                sensor_diagonal_mm: Some(6.52),
                camera_make: Some("Xiaomi"),
                camera_model: Some("REDMI Turbo 4"),
                focal_length_source: Some(super::CameraIntrinsicsSource::ExifPhysicalFocal),
                equivalent_focal_length_source: Some(
                    super::CameraIntrinsicsSource::ExifEquivalentFocal,
                ),
                radial_k1: None,
                radial_k2: None,
            }),
        );

        assert_eq!(
            intrinsics.source,
            super::CameraIntrinsicsSource::ExifEquivalentFocal
        );
        assert!((intrinsics.confidence - 0.78).abs() < 1e-6);
        assert!(intrinsics.focal_x > 2900.0);
        assert!(intrinsics.focal_x < 3100.0);
    }

    #[test]
    fn physical_focal_length_uses_sensor_diagonal_when_available() {
        let intrinsics = estimate_intrinsics(
            4000,
            3000,
            Some(super::CameraOverride {
                focal_length_mm: Some(4.941),
                equivalent_focal_length_mm: None,
                sensor_diagonal_mm: Some(6.52),
                camera_make: Some("Xiaomi"),
                camera_model: Some("REDMI Turbo 4"),
                focal_length_source: Some(super::CameraIntrinsicsSource::ExifPhysicalFocal),
                equivalent_focal_length_source: None,
                radial_k1: None,
                radial_k2: None,
            }),
        );

        assert_eq!(
            intrinsics.source,
            super::CameraIntrinsicsSource::ExifPhysicalFocal
        );
        assert!((intrinsics.confidence - 0.64).abs() < 1e-6);
        assert!(intrinsics.focal_x > 3700.0);
        assert!(intrinsics.focal_x < 3800.0);
    }

    #[test]
    fn matches_similar_frames_and_builds_sparse_points() {
        let path_a = std::env::temp_dir().join("aiholoimager_rust_match_a.png");
        let path_b = std::env::temp_dir().join("aiholoimager_rust_match_b.png");
        let image_a: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(24, 24, |x, y| {
            if (x + y) % 5 == 0 {
                Rgb([240, 240, 240])
            } else {
                Rgb([(x * 10) as u8, (y * 10) as u8, 30])
            }
        });
        let image_b: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(24, 24, |x, y| {
            if ((x + 1) + y) % 5 == 0 {
                Rgb([240, 240, 240])
            } else {
                Rgb([((x + 1) * 10) as u8, (y * 10) as u8, 30])
            }
        });
        image_a.save(&path_a).expect("image a should save");
        image_b.save(&path_b).expect("image b should save");

        let tmp_dir = std::env::temp_dir().join("aiholoimager_rust_match_tmp");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let frontend = CsvExternalSfmProvider::new(&tmp_dir);
        let frame_a = analyze_frame(&path_a, 0, None, &frontend).expect("frame a");
        let frame_b = analyze_frame(&path_b, 1, None, &frontend).expect("frame b");
        assert!(!frame_a.features.is_empty());
        assert!(!frame_b.features.is_empty());

        let similarity = descriptor_similarity(
            &frame_a.features[0].descriptor,
            &frame_a.features[0].descriptor,
        );
        assert!(similarity > 0.9);

        let frames = vec![frame_a, frame_b];
        let raw_pairs = super::matching::match_frames(&frames);
        let pairs = filter_pair_matches(&frames, &raw_pairs);
        assert_eq!(pairs.len(), 1);
        assert!(!pairs[0].matches.is_empty());
        assert!(pairs[0].inlier_ratio > 0.0);
        let tracks = build_feature_tracks(&pairs);
        assert!(!tracks.is_empty());
        assert!(tracks[0].observations.len() >= 2);

        let poses = estimate_camera_poses(&frames, &pairs);
        let poses = refine_camera_poses(&poses, &pairs);
        assert_eq!(poses.len(), 2);
        let sparse_points = triangulate_sparse_points(&frames, &tracks, &poses);
        let sparse_points = optimize_sparse_points(&sparse_points, &pairs);
        let pose_stability = estimate_pose_stability(&poses);
        let track_consistency = estimate_track_consistency(&tracks);
        let (poses, sparse_points) = jointly_refine_geometry(
            poses,
            sparse_points,
            &frames,
            &tracks,
            track_consistency,
            pose_stability,
        );
        assert_eq!(poses.len(), 2);
        assert!(!sparse_points.is_empty());
        assert!(sparse_points[0].view_count >= 2);
        assert!(pose_stability >= 0.0);
        assert!(track_consistency >= 0.0);

        let _ = std::fs::remove_file(PathBuf::from(path_a));
        let _ = std::fs::remove_file(PathBuf::from(path_b));
        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    #[test]
    fn external_match_csv_overrides_fallback_matching() {
        let tmp_dir = std::env::temp_dir().join("aiholoimager_rust_external_match_tmp");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("sfm_matches")).expect("match dir should be created");
        let mut frame_a = synthetic_frame(0, 0.5, 0.0);
        let mut frame_b = synthetic_frame(1, 0.5, 0.05);
        frame_a.features.truncate(2);
        frame_b.features.truncate(2);
        std::fs::write(
            external_match_path(&tmp_dir, 0, 1),
            "source_feature,target_feature,score\n1,0,0.97\n",
        )
        .expect("external match file should save");

        let frontend = CsvExternalSfmProvider::new(&tmp_dir);
        let pairs = super::matching::load_or_match_frames(&[frame_a, frame_b], &frontend)
            .expect("external matches should load");

        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].source_frame, 0);
        assert_eq!(pairs[0].target_frame, 1);
        assert_eq!(pairs[0].matches.len(), 1);
        assert!(pairs[0].used_external_matches);
        assert_eq!(pairs[0].matches[0].source_feature, 1);
        assert_eq!(pairs[0].matches[0].target_feature, 0);
        assert!((pairs[0].mean_score - 0.97).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    #[test]
    fn external_match_json_overrides_fallback_matching() {
        let tmp_dir = std::env::temp_dir().join("aiholoimager_rust_external_match_json_tmp");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("sfm_matches")).expect("match dir should be created");
        let mut frame_a = synthetic_frame(0, 0.5, 0.0);
        let mut frame_b = synthetic_frame(1, 0.5, 0.05);
        frame_a.features.truncate(2);
        frame_b.features.truncate(2);
        std::fs::write(
            external_match_json_path(&tmp_dir, 0, 1),
            "{\"matches\":[{\"source_feature\":1,\"target_feature\":0,\"score\":0.96}]}",
        )
        .expect("external match json should save");

        let frontend = CsvExternalSfmProvider::new(&tmp_dir);
        let pairs = super::matching::load_or_match_frames(&[frame_a, frame_b], &frontend)
            .expect("external matches should load");

        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].matches.len(), 1);
        assert!(pairs[0].used_external_matches);
        assert_eq!(pairs[0].matches[0].source_feature, 1);
        assert_eq!(pairs[0].matches[0].target_feature, 0);
        assert!((pairs[0].mean_score - 0.96).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    #[test]
    fn filters_sparse_point_outliers_but_keeps_cluster() {
        let mut points = vec![
            SparsePoint {
                position: [0.0, 0.0, 0.0],
                confidence: 0.8,
                view_count: 3,
                color: [1.0, 0.0, 0.0],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 0.0,
                depth_tolerance: 0.05,
                reprojection_error: 0.04,
                track_quality: 0.85,
            },
            SparsePoint {
                position: [0.04, 0.01, 0.02],
                confidence: 0.78,
                view_count: 3,
                color: [0.0, 1.0, 0.0],
                view_direction: [0.0, 0.1, 1.0],
                depth_hint: 0.02,
                depth_tolerance: 0.05,
                reprojection_error: 0.05,
                track_quality: 0.82,
            },
            SparsePoint {
                position: [-0.03, 0.02, -0.01],
                confidence: 0.76,
                view_count: 2,
                color: [0.0, 0.0, 1.0],
                view_direction: [0.1, 0.0, 1.0],
                depth_hint: -0.01,
                depth_tolerance: 0.05,
                reprojection_error: 0.05,
                track_quality: 0.80,
            },
            SparsePoint {
                position: [0.02, -0.04, 0.01],
                confidence: 0.74,
                view_count: 2,
                color: [1.0, 1.0, 0.0],
                view_direction: [0.0, -0.1, 1.0],
                depth_hint: 0.01,
                depth_tolerance: 0.05,
                reprojection_error: 0.06,
                track_quality: 0.78,
            },
            SparsePoint {
                position: [1.8, 1.6, 1.7],
                confidence: 0.25,
                view_count: 2,
                color: [1.0, 1.0, 1.0],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 1.7,
                depth_tolerance: 0.22,
                reprojection_error: 0.42,
                track_quality: 0.18,
            },
        ];
        points.push(SparsePoint {
            position: [0.01, 0.03, -0.02],
            confidence: 0.77,
            view_count: 3,
            color: [0.5, 0.5, 0.5],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: -0.02,
            depth_tolerance: 0.05,
            reprojection_error: 0.04,
            track_quality: 0.84,
        });

        let filtered = filter_sparse_points(&points, 0.8, 0.75);

        assert!(filtered.len() >= 4);
        assert!(filtered.len() < points.len());
        assert!(filtered.iter().all(|point| point.position[0].abs() < 1.0));
    }

    fn synthetic_feature(x: f32, y: f32, response: f32, feature_id: usize, seed: f32) -> Feature {
        let mut values = [0.0_f32; 25];
        values[feature_id % values.len()] = 1.0;
        Feature {
            keypoint: Keypoint { x, y, response },
            descriptor: Descriptor { values },
            color: [seed.fract(), (seed * 1.7).fract(), (seed * 2.3).fract()],
        }
    }

    fn synthetic_frame(frame_index: usize, brightness: f32, x_offset: f32) -> FrameInfo {
        let seeds = [0.15_f32, 0.31, 0.49, 0.67, 0.83];
        let mut features = Vec::new();
        for (index, seed) in seeds.iter().enumerate() {
            features.push(synthetic_feature(
                12.0 + index as f32 * 6.0 + x_offset,
                14.0 + index as f32 * 4.0,
                0.65 + index as f32 * 0.04,
                index,
                *seed,
            ));
        }
        FrameInfo {
            path: PathBuf::from(format!("synthetic_{frame_index}.png")),
            frame_index,
            width: 64,
            height: 64,
            intrinsics: estimate_default_intrinsics(64, 64),
            used_external_features: false,
            average_luma: brightness,
            contrast: 0.44,
            edge_density: 0.32,
            average_color: [brightness, brightness * 0.95, brightness * 0.9],
            features,
        }
    }

    #[test]
    fn match_frames_attempt_exhaustive_pairs_with_long_baseline_gates() {
        let frames = vec![
            synthetic_frame(0, 0.52, 0.0),
            synthetic_frame(1, 0.54, 1.0),
            synthetic_frame(2, 0.55, 2.0),
            synthetic_frame(3, 0.53, 0.5),
            synthetic_frame(4, 0.52, 1.5),
            synthetic_frame(5, 0.54, 2.5),
        ];

        let pairs = super::matching::match_frames(&frames);

        assert!(
            pairs
                .iter()
                .any(|pair| pair.source_frame == 0 && pair.target_frame == 2)
        );
        assert!(
            pairs
                .iter()
                .any(|pair| pair.source_frame == 0 && pair.target_frame == 3)
        );
        assert!(
            pairs
                .iter()
                .any(|pair| pair.source_frame == 0 && pair.target_frame == 5)
        );
    }

    #[test]
    fn spatial_match_augmentation_adds_geometrically_consistent_candidates() {
        let source = synthetic_frame(0, 0.52, 0.0);
        let target = synthetic_frame(1, 0.54, 2.0);
        let mut strict_matches = vec![
            Match {
                source_feature: 0,
                target_feature: 0,
                score: 0.94,
            },
            Match {
                source_feature: 1,
                target_feature: 1,
                score: 0.93,
            },
        ];

        augment_spatially_consistent_matches(&source, &target, &mut strict_matches);

        let unique_sources: HashSet<_> = strict_matches
            .iter()
            .map(|matched| matched.source_feature)
            .collect();
        let unique_targets: HashSet<_> = strict_matches
            .iter()
            .map(|matched| matched.target_feature)
            .collect();
        assert!(strict_matches.len() > 2);
        assert_eq!(unique_sources.len(), strict_matches.len());
        assert_eq!(unique_targets.len(), strict_matches.len());
    }

    #[test]
    fn loop_closure_consistency_downweights_weak_long_edges() {
        let strong = loop_closure_consistency_score(0, 4, 12, 0.94, 0.86, [0.01, 0.01]);
        let weak = loop_closure_consistency_score(0, 4, 3, 0.76, 0.25, [0.18, 0.10]);
        let short_pair = FramePairMatch {
            source_frame: 0,
            target_frame: 1,
            matches: vec![Match {
                source_feature: 0,
                target_feature: 0,
                score: 0.94,
            }],
            mean_score: 0.94,
            inlier_ratio: 0.86,
            mean_motion: [0.18, 0.10],
            used_external_matches: false,
        };
        let long_pair = FramePairMatch {
            target_frame: 4,
            ..short_pair.clone()
        };

        assert!(strong > weak);
        assert!(weak < 0.24);
        assert!(pair_confidence(&long_pair) < pair_confidence(&short_pair));
    }

    #[test]
    fn filter_pair_matches_rejects_inconsistent_loop_closure_edges() {
        let frames = vec![
            synthetic_frame(0, 0.52, 0.0),
            synthetic_frame(1, 0.54, 1.0),
            synthetic_frame(2, 0.55, 2.0),
            synthetic_frame(3, 0.53, 3.0),
            synthetic_frame(4, 0.52, 4.0),
        ];
        let bad_loop = FramePairMatch {
            source_frame: 0,
            target_frame: 4,
            matches: vec![
                Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.78,
                },
                Match {
                    source_feature: 1,
                    target_feature: 1,
                    score: 0.77,
                },
                Match {
                    source_feature: 2,
                    target_feature: 2,
                    score: 0.76,
                },
            ],
            mean_score: 0.77,
            inlier_ratio: 1.0,
            mean_motion: [0.35, 0.18],
            used_external_matches: false,
        };

        let filtered = filter_pair_matches(&frames, &[bad_loop]);

        assert!(filtered.is_empty());
    }

    #[test]
    fn build_feature_tracks_resolves_same_frame_conflicts() {
        let pair_matches = vec![
            FramePairMatch {
                source_frame: 0,
                target_frame: 1,
                matches: vec![
                    Match {
                        source_feature: 0,
                        target_feature: 0,
                        score: 0.92,
                    },
                    Match {
                        source_feature: 1,
                        target_feature: 1,
                        score: 0.91,
                    },
                ],
                mean_score: 0.915,
                inlier_ratio: 1.0,
                mean_motion: [0.01, 0.0],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 1,
                target_frame: 2,
                matches: vec![
                    Match {
                        source_feature: 0,
                        target_feature: 0,
                        score: 0.93,
                    },
                    Match {
                        source_feature: 1,
                        target_feature: 1,
                        score: 0.90,
                    },
                ],
                mean_score: 0.915,
                inlier_ratio: 1.0,
                mean_motion: [0.01, 0.0],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 0,
                target_frame: 2,
                matches: vec![
                    Match {
                        source_feature: 0,
                        target_feature: 0,
                        score: 0.94,
                    },
                    Match {
                        source_feature: 1,
                        target_feature: 1,
                        score: 0.89,
                    },
                ],
                mean_score: 0.915,
                inlier_ratio: 1.0,
                mean_motion: [0.02, 0.0],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 1,
                target_frame: 2,
                matches: vec![Match {
                    source_feature: 2,
                    target_feature: 0,
                    score: 0.52,
                }],
                mean_score: 0.52,
                inlier_ratio: 0.4,
                mean_motion: [0.03, 0.02],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 0,
                target_frame: 1,
                matches: vec![Match {
                    source_feature: 3,
                    target_feature: 3,
                    score: 0.44,
                }],
                mean_score: 0.44,
                inlier_ratio: 0.3,
                mean_motion: [0.01, 0.01],
                used_external_matches: false,
            },
        ];

        let tracks = build_feature_tracks(&pair_matches);

        assert!(!tracks.is_empty());
        assert!(tracks.iter().all(|track| {
            let mut last_frame = None;
            for observation in &track.observations {
                if last_frame == Some(observation.frame_index) {
                    return false;
                }
                last_frame = Some(observation.frame_index);
            }
            true
        }));
        assert!(tracks.iter().any(|track| track.observations.len() >= 3));
        assert!(
            tracks
                .iter()
                .filter(|track| track.mean_score < 0.58 && track.observations.len() == 2)
                .all(|track| track_management_score(track) < 0.55)
        );
    }

    #[test]
    fn track_management_score_prefers_long_high_confidence_tracks() {
        let strong = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 2,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 4,
                    feature_index: 0,
                },
            ],
            mean_score: 0.90,
        };
        let weak = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 1,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 1,
                },
            ],
            mean_score: 0.52,
        };

        assert!(track_management_score(&strong) > track_management_score(&weak));
        assert!(track_management_score(&strong) > 0.75);
        assert!(track_management_score(&weak) < 0.55);
    }

    #[test]
    fn track_graph_metrics_report_long_and_weak_tracks() {
        let strong = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 2,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 3,
                    feature_index: 0,
                },
            ],
            mean_score: 0.91,
        };
        let weak = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 1,
                },
                FeatureObservation {
                    frame_index: 2,
                    feature_index: 1,
                },
            ],
            mean_score: 0.52,
        };

        let metrics = estimate_track_graph_metrics(4, &[strong, weak]);

        assert_eq!(metrics.track_count, 2);
        assert_eq!(metrics.mean_observation_count, 3.0);
        assert_eq!(metrics.long_track_ratio, 0.5);
        assert_eq!(metrics.weak_track_ratio, 0.5);
        assert!(metrics.mean_track_score > 0.7);
        assert!(metrics.mean_management_score > 0.0);
        assert_eq!(metrics.frame_coverage_ratio, 1.0);
    }

    #[test]
    fn filter_feature_tracks_removes_only_weak_short_tracks() {
        let strong = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 2,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 3,
                    feature_index: 0,
                },
            ],
            mean_score: 0.91,
        };
        let medium = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 1,
                },
                FeatureObservation {
                    frame_index: 2,
                    feature_index: 1,
                },
                FeatureObservation {
                    frame_index: 3,
                    feature_index: 1,
                },
            ],
            mean_score: 0.70,
        };
        let weak = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 2,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 2,
                },
            ],
            mean_score: 0.42,
        };
        let tracks = vec![
            strong.clone(),
            medium.clone(),
            weak.clone(),
            weak.clone(),
            weak.clone(),
            medium.clone(),
            strong.clone(),
        ];

        let filtered = filter_feature_tracks(&tracks);

        assert!(filtered.len() < tracks.len());
        assert!(filtered.iter().any(|track| track.mean_score > 0.9));
        assert!(filtered.iter().all(|track| track.mean_score > 0.5));
        assert_eq!(filter_feature_tracks(&tracks[..3]).len(), 3);
    }

    #[test]
    fn filter_pair_matches_rejects_geometric_outliers() {
        let mut source = synthetic_frame(0, 0.52, 0.0);
        let mut target = synthetic_frame(1, 0.54, 0.0);
        source.features = vec![
            synthetic_feature(10.0, 10.0, 0.8, 0, 0.11),
            synthetic_feature(22.0, 10.0, 0.8, 1, 0.22),
            synthetic_feature(34.0, 18.0, 0.8, 2, 0.33),
            synthetic_feature(46.0, 30.0, 0.8, 3, 0.44),
            synthetic_feature(20.0, 42.0, 0.8, 4, 0.55),
            synthetic_feature(52.0, 48.0, 0.8, 5, 0.66),
        ];
        target.features = vec![
            synthetic_feature(13.0, 12.0, 0.8, 0, 0.11),
            synthetic_feature(25.0, 12.0, 0.8, 1, 0.22),
            synthetic_feature(37.0, 20.0, 0.8, 2, 0.33),
            synthetic_feature(49.0, 32.0, 0.8, 3, 0.44),
            synthetic_feature(60.0, 8.0, 0.8, 4, 0.55),
            synthetic_feature(5.0, 55.0, 0.8, 5, 0.66),
        ];
        let raw_pairs = vec![FramePairMatch {
            source_frame: 0,
            target_frame: 1,
            matches: (0..6)
                .map(|index| Match {
                    source_feature: index,
                    target_feature: index,
                    score: 0.86,
                })
                .collect(),
            mean_score: 0.86,
            inlier_ratio: 1.0,
            mean_motion: [0.0, 0.0],
            used_external_matches: false,
        }];

        let filtered = filter_pair_matches(&[source, target], &raw_pairs);

        assert_eq!(filtered.len(), 1);
        assert!(filtered[0].matches.len() < raw_pairs[0].matches.len());
        assert!(
            filtered[0]
                .matches
                .iter()
                .all(|matched| matched.source_feature < 4)
        );
        assert!(filtered[0].inlier_ratio < 1.0);
    }

    #[test]
    fn pair_motion_model_ransac_resists_high_score_outliers() {
        let mut source = synthetic_frame(0, 0.52, 0.0);
        let mut target = synthetic_frame(1, 0.54, 0.0);
        source.features = vec![
            synthetic_feature(10.0, 10.0, 0.8, 0, 0.11),
            synthetic_feature(22.0, 12.0, 0.8, 1, 0.22),
            synthetic_feature(34.0, 18.0, 0.8, 2, 0.33),
            synthetic_feature(46.0, 28.0, 0.8, 3, 0.44),
            synthetic_feature(54.0, 42.0, 0.8, 4, 0.55),
            synthetic_feature(18.0, 50.0, 0.8, 5, 0.66),
        ];
        target.features = vec![
            synthetic_feature(13.0, 12.0, 0.8, 0, 0.11),
            synthetic_feature(25.0, 14.0, 0.8, 1, 0.22),
            synthetic_feature(37.0, 20.0, 0.8, 2, 0.33),
            synthetic_feature(49.0, 30.0, 0.8, 3, 0.44),
            synthetic_feature(6.0, 58.0, 0.8, 4, 0.55),
            synthetic_feature(58.0, 5.0, 0.8, 5, 0.66),
        ];
        let matches = vec![
            Match {
                source_feature: 0,
                target_feature: 0,
                score: 0.86,
            },
            Match {
                source_feature: 1,
                target_feature: 1,
                score: 0.87,
            },
            Match {
                source_feature: 2,
                target_feature: 2,
                score: 0.88,
            },
            Match {
                source_feature: 3,
                target_feature: 3,
                score: 0.89,
            },
            Match {
                source_feature: 4,
                target_feature: 4,
                score: 0.98,
            },
            Match {
                source_feature: 5,
                target_feature: 5,
                score: 0.97,
            },
        ];

        let model = estimate_pair_motion_model(&source, &target, &matches);
        let inlier_residual = pair_motion_model_residual(&source, &target, &matches[0], model);
        let outlier_residual = pair_motion_model_residual(&source, &target, &matches[4], model);

        assert!(inlier_residual < 0.04);
        assert!(outlier_residual > inlier_residual * 3.0);
    }

    #[test]
    fn epipolar_geometry_filter_rejects_structured_outliers() {
        let mut source = synthetic_frame(0, 0.52, 0.0);
        let mut target = synthetic_frame(1, 0.54, 0.0);
        source.features = vec![
            synthetic_feature(8.0, 8.0, 0.8, 0, 0.10),
            synthetic_feature(16.0, 12.0, 0.8, 1, 0.20),
            synthetic_feature(24.0, 16.0, 0.8, 2, 0.30),
            synthetic_feature(32.0, 20.0, 0.8, 3, 0.40),
            synthetic_feature(40.0, 24.0, 0.8, 4, 0.50),
            synthetic_feature(48.0, 28.0, 0.8, 5, 0.60),
            synthetic_feature(18.0, 44.0, 0.8, 6, 0.70),
            synthetic_feature(54.0, 52.0, 0.8, 7, 0.80),
        ];
        target.features = vec![
            synthetic_feature(11.0, 10.0, 0.8, 0, 0.10),
            synthetic_feature(19.0, 14.0, 0.8, 1, 0.20),
            synthetic_feature(27.0, 18.0, 0.8, 2, 0.30),
            synthetic_feature(35.0, 22.0, 0.8, 3, 0.40),
            synthetic_feature(43.0, 26.0, 0.8, 4, 0.50),
            synthetic_feature(51.0, 30.0, 0.8, 5, 0.60),
            synthetic_feature(56.0, 8.0, 0.8, 6, 0.70),
            synthetic_feature(5.0, 56.0, 0.8, 7, 0.80),
        ];
        let matches = (0..8)
            .map(|index| Match {
                source_feature: index,
                target_feature: index,
                score: if index < 6 { 0.88 } else { 0.86 },
            })
            .collect::<Vec<_>>();

        let inliers = epipolar_geometry_inliers(&source, &target, &matches);

        assert!(inliers.len() < matches.len());
        assert!(inliers.iter().all(|matched| matched.source_feature < 6));
        assert!(inliers.len() >= 4);
    }

    #[test]
    fn essential_matrix_ransac_uses_camera_normalized_geometry() {
        let mut source = synthetic_frame(0, 0.52, 0.0);
        let mut target = synthetic_frame(1, 0.54, 0.0);
        source.features = vec![
            synthetic_feature(8.0, 10.0, 0.8, 0, 0.10),
            synthetic_feature(16.0, 14.0, 0.8, 1, 0.20),
            synthetic_feature(24.0, 18.0, 0.8, 2, 0.30),
            synthetic_feature(32.0, 22.0, 0.8, 3, 0.40),
            synthetic_feature(40.0, 26.0, 0.8, 4, 0.50),
            synthetic_feature(48.0, 30.0, 0.8, 5, 0.60),
            synthetic_feature(20.0, 42.0, 0.8, 6, 0.70),
            synthetic_feature(52.0, 46.0, 0.8, 7, 0.80),
            synthetic_feature(12.0, 52.0, 0.8, 8, 0.90),
            synthetic_feature(58.0, 8.0, 0.8, 9, 0.15),
        ];
        target.features = vec![
            synthetic_feature(12.0, 10.0, 0.8, 0, 0.10),
            synthetic_feature(20.0, 14.0, 0.8, 1, 0.20),
            synthetic_feature(28.0, 18.0, 0.8, 2, 0.30),
            synthetic_feature(36.0, 22.0, 0.8, 3, 0.40),
            synthetic_feature(44.0, 26.0, 0.8, 4, 0.50),
            synthetic_feature(52.0, 30.0, 0.8, 5, 0.60),
            synthetic_feature(24.0, 42.0, 0.8, 6, 0.70),
            synthetic_feature(56.0, 46.0, 0.8, 7, 0.80),
            synthetic_feature(4.0, 6.0, 0.8, 8, 0.90),
            synthetic_feature(60.0, 58.0, 0.8, 9, 0.15),
        ];
        let matches = (0..10)
            .map(|index| Match {
                source_feature: index,
                target_feature: index,
                score: if index < 8 { 0.90 } else { 0.86 },
            })
            .collect::<Vec<_>>();

        let inliers = essential_matrix_ransac_inliers(&source, &target, &matches);

        assert!(inliers.len() >= 6);
        assert!(inliers.len() < matches.len());
        assert!(
            inliers
                .iter()
                .filter(|matched| matched.source_feature < 8)
                .count()
                >= 6
        );
    }

    #[test]
    fn observation_ray_uses_camera_intrinsics_focal_length() {
        let pose = CameraPose {
            translation: [0.0, 0.0, 0.0],
            yaw_radians: 0.0,
        };
        let mut wide = synthetic_frame(0, 0.52, 0.0);
        wide.features[0].keypoint.x = 48.0;
        wide.features[0].keypoint.y = 32.0;
        wide.intrinsics.focal_x = 32.0;
        wide.intrinsics.focal_y = 32.0;
        wide.intrinsics.principal_x = 32.0;
        wide.intrinsics.principal_y = 32.0;
        let mut tele = wide.clone();
        tele.intrinsics.focal_x = 96.0;
        tele.intrinsics.focal_y = 96.0;

        let wide_observed = camera_normalized_observation(&wide, 0);
        let tele_observed = camera_normalized_observation(&tele, 0);
        let wide_ray = observation_ray(&wide, 0, pose);
        let tele_ray = observation_ray(&tele, 0, pose);

        assert!((wide_observed[0] - 0.5).abs() < 1e-6);
        assert!((tele_observed[0] - 0.166667).abs() < 1e-4);
        assert!(wide_ray.direction[0] > tele_ray.direction[0] * 2.0);
        assert!(tele_ray.direction[2] > wide_ray.direction[2]);
    }

    #[test]
    fn camera_normalized_observation_applies_radial_undistortion() {
        let mut frame = synthetic_frame(0, 0.52, 0.0);
        frame.features[0].keypoint.x = 56.0;
        frame.features[0].keypoint.y = 32.0;
        frame.intrinsics.focal_x = 32.0;
        frame.intrinsics.focal_y = 32.0;
        frame.intrinsics.principal_x = 32.0;
        frame.intrinsics.principal_y = 32.0;

        let baseline = camera_normalized_observation(&frame, 0);
        frame.intrinsics.radial_k1 = 0.25;
        frame.intrinsics.radial_k2 = 0.05;
        let undistorted = camera_normalized_observation(&frame, 0);

        assert!(undistorted[0] < baseline[0]);
        assert!((undistorted[1] - baseline[1]).abs() < 1e-6);
    }

    #[test]
    fn triangulation_seed_uses_camera_intrinsics_focal_length() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.04],
                yaw_radians: 0.0,
            },
        ];
        let track = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
            ],
            mean_score: 0.86,
        };
        let mut wide_frames = vec![synthetic_frame(0, 0.52, 0.0), synthetic_frame(1, 0.54, 0.0)];
        for frame in &mut wide_frames {
            frame.features[0].keypoint.x = 48.0;
            frame.features[0].keypoint.y = 32.0;
            frame.intrinsics.principal_x = 32.0;
            frame.intrinsics.principal_y = 32.0;
            frame.intrinsics.focal_x = 32.0;
            frame.intrinsics.focal_y = 32.0;
        }
        let mut tele_frames = wide_frames.clone();
        for frame in &mut tele_frames {
            frame.intrinsics.focal_x = 96.0;
            frame.intrinsics.focal_y = 96.0;
        }

        let wide_points =
            triangulate_sparse_points(&wide_frames, std::slice::from_ref(&track), &poses);
        let tele_points = triangulate_sparse_points(&tele_frames, &[track], &poses);

        assert_eq!(wide_points.len(), 1);
        assert_eq!(tele_points.len(), 1);
        assert!(wide_points[0].position[0] > tele_points[0].position[0] * 2.0);
    }

    #[test]
    fn triangulation_tracks_reprojection_quality() {
        let mut frames = vec![
            synthetic_frame(0, 0.52, 0.0),
            synthetic_frame(1, 0.54, 1.0),
            synthetic_frame(2, 0.55, 2.0),
        ];
        frames[2].features[0].keypoint.x = 60.0;
        frames[2].features[0].keypoint.y = 4.0;
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.16],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.32],
                yaw_radians: 0.0,
            },
        ];
        let tracks = vec![
            FeatureTrack {
                observations: vec![
                    FeatureObservation {
                        frame_index: 0,
                        feature_index: 1,
                    },
                    FeatureObservation {
                        frame_index: 1,
                        feature_index: 1,
                    },
                    FeatureObservation {
                        frame_index: 2,
                        feature_index: 1,
                    },
                ],
                mean_score: 0.92,
            },
            FeatureTrack {
                observations: vec![
                    FeatureObservation {
                        frame_index: 0,
                        feature_index: 0,
                    },
                    FeatureObservation {
                        frame_index: 1,
                        feature_index: 0,
                    },
                    FeatureObservation {
                        frame_index: 2,
                        feature_index: 0,
                    },
                ],
                mean_score: 0.92,
            },
        ];

        let points = triangulate_sparse_points(&frames, &tracks, &poses);

        assert_eq!(points.len(), 2);
        assert!(points[0].track_quality > points[1].track_quality);
        assert!(points.iter().all(|point| point.reprojection_error >= 0.0));
        assert!(points.iter().all(|point| point.reprojection_error <= 1.0));
    }

    #[test]
    fn ray_triangulation_recovers_intersection_point() {
        let target = [0.2_f32, -0.1, 1.4];
        let rays = vec![
            ObservationRay {
                origin: [0.0, 0.0, 0.0],
                direction: normalize3([target[0], target[1], target[2]]),
            },
            ObservationRay {
                origin: [0.4, 0.0, 0.0],
                direction: normalize3([target[0] - 0.4, target[1], target[2]]),
            },
            ObservationRay {
                origin: [0.0, 0.3, 0.0],
                direction: normalize3([target[0], target[1] - 0.3, target[2]]),
            },
        ];

        let (position, error, baseline) =
            triangulate_rays_least_squares(&rays).expect("rays should triangulate");

        assert!((position[0] - target[0]).abs() < 0.01);
        assert!((position[1] - target[1]).abs() < 0.01);
        assert!((position[2] - target[2]).abs() < 0.01);
        assert!(error < 0.01);
        assert!(baseline > 0.2);
    }

    #[test]
    fn refine_camera_poses_uses_pose_graph_constraints() {
        let initial = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.35, -0.12, 0.42],
                yaw_radians: 0.08,
            },
            CameraPose {
                translation: [0.62, 0.18, 0.66],
                yaw_radians: 0.12,
            },
        ];
        let pair_matches = vec![
            FramePairMatch {
                source_frame: 0,
                target_frame: 1,
                matches: vec![Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.9,
                }],
                mean_score: 0.9,
                inlier_ratio: 0.92,
                mean_motion: [4.0, 0.5],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 1,
                target_frame: 2,
                matches: vec![Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.91,
                }],
                mean_score: 0.91,
                inlier_ratio: 0.93,
                mean_motion: [4.0, 0.5],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 0,
                target_frame: 2,
                matches: vec![Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.94,
                }],
                mean_score: 0.94,
                inlier_ratio: 0.95,
                mean_motion: [8.0, 1.0],
                used_external_matches: false,
            },
        ];

        let refined = refine_camera_poses(&initial, &pair_matches);

        assert_eq!(refined.len(), 3);
        assert!(refined[1].translation[2] > refined[0].translation[2]);
        assert!(refined[2].translation[2] > refined[1].translation[2]);
        assert!(refined[1].translation[0].abs() < initial[1].translation[0].abs());
        assert!(refined[2].translation[0].abs() < initial[2].translation[0].abs());
    }

    #[test]
    fn pose_graph_metrics_report_loop_strength_and_residuals() {
        let pairs = vec![
            FramePairMatch {
                source_frame: 0,
                target_frame: 1,
                matches: vec![Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.94,
                }],
                mean_score: 0.94,
                inlier_ratio: 0.90,
                mean_motion: [0.01, 0.0],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 1,
                target_frame: 2,
                matches: vec![Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.92,
                }],
                mean_score: 0.92,
                inlier_ratio: 0.88,
                mean_motion: [0.01, 0.0],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 0,
                target_frame: 2,
                matches: vec![
                    Match {
                        source_feature: 0,
                        target_feature: 0,
                        score: 0.76,
                    },
                    Match {
                        source_feature: 1,
                        target_feature: 1,
                        score: 0.75,
                    },
                    Match {
                        source_feature: 2,
                        target_feature: 2,
                        score: 0.74,
                    },
                ],
                mean_score: 0.75,
                inlier_ratio: 0.24,
                mean_motion: [0.18, 0.11],
                used_external_matches: false,
            },
        ];
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.18],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.36],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.54],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.72],
                yaw_radians: 0.0,
            },
        ];

        let metrics = estimate_pose_graph_metrics(5, &pairs, &poses);

        assert_eq!(metrics.edge_count, 3);
        assert_eq!(metrics.sequential_edge_count, 3);
        assert_eq!(metrics.loop_edge_count, 0);
        assert_eq!(metrics.weak_loop_edge_ratio, 0.0);
        assert_eq!(metrics.cycle_count, 1);
        assert!(metrics.mean_cycle_residual >= 0.0);
        assert!(metrics.weak_cycle_ratio >= 0.0);
        assert!(metrics.mean_constraint_confidence > 0.0);
        assert!(metrics.mean_constraint_residual >= 0.0);
        assert!(metrics.max_constraint_residual >= metrics.mean_constraint_residual);
        assert_eq!(metrics.frame_coverage_ratio, 0.6);
    }

    #[test]
    fn joint_refinement_applies_conservative_yaw_correction() {
        let mut frames = vec![synthetic_frame(0, 0.52, 0.0), synthetic_frame(1, 0.54, 4.0)];
        frames[0].features[0].keypoint.x = 18.0;
        frames[1].features[0].keypoint.x = 28.0;
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.18],
                yaw_radians: 0.0,
            },
        ];
        let sparse_points = vec![SparsePoint {
            position: [0.08, 0.0, 0.40],
            confidence: 0.7,
            view_count: 2,
            color: [0.5, 0.5, 0.5],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: 0.40,
            depth_tolerance: 0.08,
            reprojection_error: 0.12,
            track_quality: 0.7,
        }];
        let tracks = vec![FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
            ],
            mean_score: 0.9,
        }];

        let (refined, _) =
            jointly_refine_geometry(poses, sparse_points, &frames, &tracks, 0.9, 0.9);

        assert_eq!(refined[0].yaw_radians, 0.0);
        assert!(refined[1].yaw_radians.abs() > 0.0);
        assert!(refined[1].yaw_radians.abs() <= 0.04);
    }

    #[test]
    fn numeric_point_refinement_reduces_track_reprojection_error() {
        let mut frames = vec![synthetic_frame(0, 0.52, 0.0), synthetic_frame(1, 0.54, 0.0)];
        frames[0].features[0].keypoint.x = 32.0;
        frames[1].features[0].keypoint.x = 36.0;
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.04, 0.0, 0.18],
                yaw_radians: 0.0,
            },
        ];
        let track = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
            ],
            mean_score: 0.92,
        };
        let initial_position = [0.09, 0.03, 0.42];
        let before_error = track_reprojection_error(&track, &frames, &poses, initial_position);

        let (refined_position, after_error) =
            refine_point_by_numeric_gradient(&track, &frames, &poses, initial_position, 0.05);

        assert!(after_error < before_error);
        assert_ne!(refined_position, initial_position);
    }

    #[test]
    fn numeric_camera_refinement_reduces_camera_reprojection_error() {
        let mut frames = vec![synthetic_frame(0, 0.52, 0.0), synthetic_frame(1, 0.54, 0.0)];
        frames[0].features[0].keypoint.x = 32.0;
        frames[1].features[0].keypoint.x = 36.0;
        let tracks = vec![FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
            ],
            mean_score: 0.92,
        }];
        let sparse_points = vec![SparsePoint {
            position: [0.03, 0.0, 0.28],
            confidence: 0.72,
            view_count: 2,
            color: [0.5, 0.5, 0.5],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: 0.28,
            depth_tolerance: 0.08,
            reprojection_error: 0.14,
            track_quality: 0.74,
        }];
        let mut poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [-0.08, 0.0, 0.18],
                yaw_radians: 0.0,
            },
        ];
        let before_error = camera_reprojection_error(1, &frames, &tracks, &sparse_points, &poses);

        let improvement = refine_camera_pose_by_numeric_search(
            1,
            &frames,
            &tracks,
            &sparse_points,
            &mut poses,
            0.04,
            0.01,
        );
        let after_error = camera_reprojection_error(1, &frames, &tracks, &sparse_points, &poses);

        assert!(improvement > 0.0);
        assert!(after_error < before_error);
        assert_eq!(poses[0].translation, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn global_bundle_adjustment_reduces_error_and_preserves_pose_order() {
        let mut frames = vec![
            synthetic_frame(0, 0.52, 0.0),
            synthetic_frame(1, 0.54, 0.0),
            synthetic_frame(2, 0.56, 0.0),
        ];
        frames[0].features[0].keypoint.x = 30.0;
        frames[1].features[0].keypoint.x = 34.0;
        frames[2].features[0].keypoint.x = 38.0;
        frames[0].features[1].keypoint.x = 22.0;
        frames[1].features[1].keypoint.x = 25.0;
        frames[2].features[1].keypoint.x = 28.0;
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [-0.05, 0.0, 0.14],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.05, 0.0, 0.20],
                yaw_radians: 0.0,
            },
        ];
        let tracks = vec![
            FeatureTrack {
                observations: vec![
                    FeatureObservation {
                        frame_index: 0,
                        feature_index: 0,
                    },
                    FeatureObservation {
                        frame_index: 1,
                        feature_index: 0,
                    },
                    FeatureObservation {
                        frame_index: 2,
                        feature_index: 0,
                    },
                ],
                mean_score: 0.94,
            },
            FeatureTrack {
                observations: vec![
                    FeatureObservation {
                        frame_index: 0,
                        feature_index: 1,
                    },
                    FeatureObservation {
                        frame_index: 1,
                        feature_index: 1,
                    },
                    FeatureObservation {
                        frame_index: 2,
                        feature_index: 1,
                    },
                ],
                mean_score: 0.90,
            },
        ];
        let sparse_points = vec![
            SparsePoint {
                position: [0.01, 0.0, 0.32],
                confidence: 0.76,
                view_count: 3,
                color: [0.5, 0.5, 0.5],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 0.32,
                depth_tolerance: 0.08,
                reprojection_error: 0.16,
                track_quality: 0.76,
            },
            SparsePoint {
                position: [-0.03, 0.02, 0.34],
                confidence: 0.72,
                view_count: 3,
                color: [0.4, 0.5, 0.6],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 0.34,
                depth_tolerance: 0.08,
                reprojection_error: 0.15,
                track_quality: 0.72,
            },
        ];
        let total_error = |poses: &[CameraPose], points: &[SparsePoint]| -> f32 {
            tracks
                .iter()
                .zip(points)
                .map(|(track, point)| {
                    track_reprojection_error(track, &frames, poses, point.position)
                })
                .sum()
        };
        let before_error = total_error(&poses, &sparse_points);

        let (refined_poses, refined_points) =
            run_global_bundle_adjustment(poses, sparse_points, &frames, &tracks);
        let after_error = total_error(&refined_poses, &refined_points);

        assert!(after_error <= before_error + 1e-4);
        assert_eq!(refined_poses[0].translation, [0.0, 0.0, 0.0]);
        assert!(
            refined_poses
                .windows(2)
                .all(|pair| { pair[1].translation[2] >= pair[0].translation[2] + 0.079 })
        );
    }

    #[test]
    fn joint_refinement_gates_point_moves_that_increase_reprojection_error() {
        let mut frames = vec![
            synthetic_frame(0, 0.52, 0.0),
            synthetic_frame(1, 0.54, 0.0),
            synthetic_frame(2, 0.56, 0.0),
        ];
        frames[0].features[0].keypoint.x = 32.0;
        frames[1].features[0].keypoint.x = 34.0;
        frames[2].features[0].keypoint.x = 36.0;
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.03, 0.0, 0.18],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.06, 0.0, 0.36],
                yaw_radians: 0.0,
            },
        ];
        let track = FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 2,
                    feature_index: 0,
                },
            ],
            mean_score: 0.94,
        };
        let initial_position = [0.0, 0.0, 0.18];
        let sparse_points = vec![SparsePoint {
            position: initial_position,
            confidence: 0.7,
            view_count: 3,
            color: [0.5, 0.5, 0.5],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: initial_position[2],
            depth_tolerance: 0.08,
            reprojection_error: track_reprojection_error(&track, &frames, &poses, initial_position),
            track_quality: 0.78,
        }];
        let before_error = track_reprojection_error(&track, &frames, &poses, initial_position);

        let (_, refined_points) = jointly_refine_geometry(
            poses.clone(),
            sparse_points,
            &frames,
            std::slice::from_ref(&track),
            0.95,
            0.95,
        );
        let after_error =
            track_reprojection_error(&track, &frames, &poses, refined_points[0].position);

        assert!(after_error <= before_error + 0.025);
    }

    #[test]
    fn joint_refinement_downweights_outlier_observations() {
        let mut frames = vec![
            synthetic_frame(0, 0.52, 0.0),
            synthetic_frame(1, 0.54, 0.0),
            synthetic_frame(2, 0.56, 0.0),
        ];
        frames[0].features[0].keypoint.x = 32.0;
        frames[1].features[0].keypoint.x = 34.0;
        frames[2].features[0].keypoint.x = 60.0;
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.03, 0.0, 0.18],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.06, 0.0, 0.36],
                yaw_radians: 0.0,
            },
        ];
        let tracks = vec![FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 2,
                    feature_index: 0,
                },
            ],
            mean_score: 0.93,
        }];
        let initial_position = [0.02, 0.0, 0.20];
        let sparse_points = vec![SparsePoint {
            position: initial_position,
            confidence: 0.72,
            view_count: 3,
            color: [0.5, 0.5, 0.5],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: initial_position[2],
            depth_tolerance: 0.08,
            reprojection_error: 0.12,
            track_quality: 0.76,
        }];

        let (_, refined_points) =
            jointly_refine_geometry(poses, sparse_points, &frames, &tracks, 0.95, 0.95);

        assert!((refined_points[0].position[0] - initial_position[0]).abs() < 0.035);
        assert!(huber_weight(0.30, 0.09) < huber_weight(0.03, 0.09));
    }

    #[test]
    fn dense_depth_estimation_and_fusion_generate_support_points() {
        let frames = vec![
            synthetic_frame(0, 0.52, 0.0),
            synthetic_frame(1, 0.54, 1.0),
            synthetic_frame(2, 0.55, 2.0),
        ];
        let pair_matches = vec![
            FramePairMatch {
                source_frame: 0,
                target_frame: 1,
                matches: vec![
                    Match {
                        source_feature: 0,
                        target_feature: 0,
                        score: 0.92,
                    },
                    Match {
                        source_feature: 1,
                        target_feature: 1,
                        score: 0.90,
                    },
                ],
                mean_score: 0.91,
                inlier_ratio: 0.88,
                mean_motion: [0.02, 0.0],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 1,
                target_frame: 2,
                matches: vec![
                    Match {
                        source_feature: 0,
                        target_feature: 0,
                        score: 0.91,
                    },
                    Match {
                        source_feature: 1,
                        target_feature: 1,
                        score: 0.89,
                    },
                ],
                mean_score: 0.90,
                inlier_ratio: 0.87,
                mean_motion: [0.02, 0.0],
                used_external_matches: false,
            },
            FramePairMatch {
                source_frame: 0,
                target_frame: 2,
                matches: vec![
                    Match {
                        source_feature: 0,
                        target_feature: 0,
                        score: 0.93,
                    },
                    Match {
                        source_feature: 1,
                        target_feature: 1,
                        score: 0.90,
                    },
                ],
                mean_score: 0.915,
                inlier_ratio: 0.90,
                mean_motion: [0.04, 0.0],
                used_external_matches: false,
            },
        ];
        let tracks = build_feature_tracks(&pair_matches);
        let poses = refine_camera_poses(
            &estimate_camera_poses(&frames, &pair_matches),
            &pair_matches,
        );
        let sparse_points = triangulate_sparse_points(&frames, &tracks, &poses);
        let sparse_points = optimize_sparse_points(&sparse_points, &pair_matches);
        let dense_samples = estimate_dense_depth_samples(&frames, &tracks, &poses, &sparse_points);
        let depth_grid = build_dense_depth_grid(&frames, &dense_samples, &poses);
        let dense_points = fuse_dense_depth_samples(&dense_samples, &depth_grid, &poses);
        let coverage = depth_grid.len() as f32
            / (frames.len() as f32 * (DENSE_DEPTH_GRID_SIZE * DENSE_DEPTH_GRID_SIZE) as f32);

        assert!(!dense_samples.is_empty());
        assert!(!depth_grid.is_empty());
        assert!(!dense_points.is_empty());
        assert!(coverage > 0.0);
        assert!(dense_points.iter().all(|point| point.supporting_views >= 1));
    }

    #[test]
    fn sfm_result_recomputes_dense_geometry_from_existing_sparse_state() {
        let frames = vec![synthetic_frame(0, 0.45, 0.0), synthetic_frame(1, 0.50, 1.5)];
        let pair_matches = vec![FramePairMatch {
            source_frame: 0,
            target_frame: 1,
            matches: vec![
                Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.92,
                },
                Match {
                    source_feature: 1,
                    target_feature: 1,
                    score: 0.90,
                },
            ],
            mean_score: 0.91,
            inlier_ratio: 0.88,
            mean_motion: [1.5, 0.0],
            used_external_matches: false,
        }];
        let feature_tracks = build_feature_tracks(&pair_matches);
        let camera_poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.18, 0.0, 0.05],
                yaw_radians: 0.02,
            },
        ];
        let sparse_points = vec![
            SparsePoint {
                position: [0.0, 0.0, 0.5],
                confidence: 0.82,
                view_count: 2,
                color: [0.7, 0.4, 0.2],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 0.5,
                depth_tolerance: 0.05,
                reprojection_error: 0.04,
                track_quality: 0.88,
            },
            SparsePoint {
                position: [0.1, 0.05, 0.55],
                confidence: 0.78,
                view_count: 2,
                color: [0.3, 0.6, 0.4],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 0.55,
                depth_tolerance: 0.06,
                reprojection_error: 0.05,
                track_quality: 0.82,
            },
        ];
        let mut sfm = SfmResult {
            frames,
            pair_matches,
            feature_tracks,
            camera_poses,
            sparse_points,
            dense_depth_samples: Vec::new(),
            dense_depth_grid: Vec::new(),
            dense_points: Vec::new(),
            sparse_bounds: compute_bounds(&[]),
            point_count: 2,
            dense_point_count: 0,
            dense_depth_cell_count: 0,
            estimated_radius: 1.0,
            center_offset: [0.0, 0.0, 0.0],
            delight_applied: false,
            average_aspect_ratio: 1.0,
            average_brightness: 0.5,
            feature_strength: 0.7,
            reconstruction_quality: 0.1,
            optimized_match_ratio: 0.88,
            mean_track_views: 2.0,
            pose_stability: 0.9,
            track_consistency: 0.8,
            dense_depth_coverage: 0.0,
            dense_depth_candidate_metrics: Default::default(),
            dense_fusion_metrics: Default::default(),
            pose_graph_metrics: Default::default(),
            track_graph_metrics: Default::default(),
            ba_metrics: Default::default(),
        };

        super::super::dense::recompute_dense_geometry(&mut sfm);

        assert!(!sfm.dense_depth_samples.is_empty());
        assert!(!sfm.dense_depth_grid.is_empty());
        assert!(!sfm.dense_points.is_empty());
        assert_eq!(sfm.dense_point_count, sfm.dense_points.len());
        assert_eq!(sfm.dense_depth_cell_count, sfm.dense_depth_grid.len());
        assert!(sfm.dense_depth_coverage > 0.0);
        assert!(sfm.reconstruction_quality > 0.1);
    }

    #[test]
    fn dense_depth_sampling_expands_high_quality_tracks() {
        let frames = vec![synthetic_frame(0, 0.52, 0.0), synthetic_frame(1, 0.54, 1.0)];
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.18],
                yaw_radians: 0.0,
            },
        ];
        let tracks = vec![FeatureTrack {
            observations: vec![
                FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                },
                FeatureObservation {
                    frame_index: 1,
                    feature_index: 0,
                },
            ],
            mean_score: 0.96,
        }];
        let strong_points = vec![SparsePoint {
            position: [0.0, 0.0, 0.22],
            confidence: 0.92,
            view_count: 4,
            color: [0.5, 0.5, 0.5],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: 0.22,
            depth_tolerance: 0.04,
            reprojection_error: 0.05,
            track_quality: 0.92,
        }];
        let weak_points = vec![SparsePoint {
            track_quality: 0.40,
            confidence: 0.42,
            ..strong_points[0]
        }];

        let strong_samples = estimate_dense_depth_samples(&frames, &tracks, &poses, &strong_points);
        let weak_samples = estimate_dense_depth_samples(&frames, &tracks, &poses, &weak_points);

        assert!(strong_samples.len() > weak_samples.len());
    }

    #[test]
    fn projected_dense_anchor_requires_close_observation_agreement() {
        let pose = CameraPose {
            translation: [0.0, 0.0, 0.0],
            yaw_radians: 0.0,
        };
        let point = SparsePoint {
            position: [0.0, 0.0, 0.40],
            confidence: 0.90,
            view_count: 4,
            color: [0.5, 0.5, 0.5],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: 0.40,
            depth_tolerance: 0.04,
            reprojection_error: 0.04,
            track_quality: 0.94,
        };
        let projected_uv = project_sparse_point_to_dense_uv(point.position, pose)
            .expect("projected point should be visible");
        let mut samples = Vec::new();
        let mut anchors = vec![Vec::new()];
        let mut occupied = HashSet::new();

        maybe_insert_projected_dense_anchor(
            &mut samples,
            &mut anchors,
            &mut occupied,
            0,
            [projected_uv[0] + 0.01, projected_uv[1] - 0.01],
            point,
            pose,
            0.90,
            [0.6, 0.5, 0.4],
            Some(7),
        );
        maybe_insert_projected_dense_anchor(
            &mut samples,
            &mut anchors,
            &mut occupied,
            0,
            [projected_uv[0] + 0.20, projected_uv[1]],
            point,
            pose,
            0.90,
            [0.6, 0.5, 0.4],
            Some(7),
        );

        assert_eq!(samples.len(), 1);
        assert!((samples[0].uv[0] - projected_uv[0]).abs() < 1e-5);
        assert_eq!(samples[0].track_index, Some(7));
    }

    #[test]
    fn dense_point_quality_score_prefers_supported_low_variance_points() {
        let supported = DensePoint {
            position: [0.0, 0.0, 0.35],
            confidence: 0.88,
            supporting_views: 3,
            color: [0.55, 0.50, 0.45],
            normal_hint: [0.0, 0.0, 1.0],
            depth_variance: 0.03,
            propagated_support_ratio: 0.0,
        };
        let noisy = DensePoint {
            position: [0.0, 0.0, 0.35],
            confidence: 0.35,
            supporting_views: 1,
            color: [0.55, 0.50, 0.45],
            normal_hint: [0.0, 0.0, 1.0],
            depth_variance: 0.24,
            propagated_support_ratio: 0.0,
        };

        let supported_score = dense_point_quality_score(supported, 0.82, 0.95);
        let noisy_score = dense_point_quality_score(noisy, 0.12, 0.30);

        assert!(supported_score > noisy_score + 0.35);
        assert!(supported_score > 0.75);
        assert!(noisy_score < 0.35);
    }

    #[test]
    fn dense_sample_group_consistency_prefers_cross_view_agreement() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.16],
                yaw_radians: 0.0,
            },
        ];
        let agreed = vec![
            DenseDepthSample {
                frame_index: 0,
                uv: [0.50, 0.50],
                depth: 0.40,
                confidence: 0.80,
                color: [0.60, 0.50, 0.40],
                track_index: Some(2),
                propagated_support_ratio: 0.0,
            },
            DenseDepthSample {
                frame_index: 1,
                uv: [0.50, 0.50],
                depth: 0.24,
                confidence: 0.78,
                color: [0.62, 0.50, 0.39],
                track_index: Some(2),
                propagated_support_ratio: 0.0,
            },
        ];
        let conflicted = vec![
            agreed[0],
            DenseDepthSample {
                frame_index: 1,
                uv: [0.18, 0.82],
                depth: 0.05,
                confidence: 0.78,
                color: [0.10, 0.20, 0.90],
                track_index: Some(2),
                propagated_support_ratio: 0.0,
            },
        ];

        let agreed_score = dense_sample_group_consistency(&agreed, &poses);
        let conflicted_score = dense_sample_group_consistency(&conflicted, &poses);

        assert!(agreed_score > conflicted_score + 0.30);
        assert!(agreed_score > 0.70);
    }

    #[test]
    fn view_aware_dense_fusion_key_uses_projection_context() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.20],
                yaw_radians: 0.0,
            },
        ];
        let near = DenseDepthSample {
            frame_index: 0,
            uv: [0.50, 0.50],
            depth: 0.42,
            confidence: 0.85,
            color: [0.5, 0.5, 0.5],
            track_index: Some(4),
            propagated_support_ratio: 0.0,
        };
        let far = DenseDepthSample {
            depth: 0.62,
            ..near
        };

        let near_position = dense_sample_world_position(near, poses[0]);
        let far_position = dense_sample_world_position(far, poses[0]);
        let near_key = view_aware_dense_fusion_key(near_position, near, &poses);
        let far_key = view_aware_dense_fusion_key(far_position, far, &poses);

        assert_ne!(near_key, far_key);
        assert_eq!(near_key.3, far_key.3);
        assert_eq!(near_key.4, far_key.4);
        assert_ne!(near_key.5, far_key.5);
    }

    #[test]
    fn dense_depth_candidate_metrics_reward_cross_view_candidates() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.03, 0.0, 0.0],
                yaw_radians: 0.02,
            },
            CameraPose {
                translation: [0.45, 0.40, 0.0],
                yaw_radians: 0.0,
            },
        ];
        let samples = vec![
            DenseDepthSample {
                frame_index: 0,
                uv: [0.50, 0.50],
                depth: 0.40,
                confidence: 0.85,
                color: [0.45, 0.50, 0.55],
                track_index: Some(0),
                propagated_support_ratio: 0.0,
            },
            DenseDepthSample {
                frame_index: 1,
                uv: [0.48, 0.50],
                depth: 0.40,
                confidence: 0.82,
                color: [0.46, 0.50, 0.55],
                track_index: Some(0),
                propagated_support_ratio: 0.0,
            },
            DenseDepthSample {
                frame_index: 2,
                uv: [0.10, 0.10],
                depth: 0.12,
                confidence: 0.80,
                color: [0.90, 0.10, 0.10],
                track_index: Some(1),
                propagated_support_ratio: 0.0,
            },
        ];

        let supported = dense_depth_sample_candidate_consistency(samples[0], &samples, &poses, 0);
        let isolated = dense_depth_sample_candidate_consistency(samples[2], &samples, &poses, 2);
        let metrics = estimate_dense_depth_candidate_metrics(&samples, &poses);

        assert!(supported > isolated + 0.20);
        assert_eq!(metrics.candidate_count, samples.len());
        assert!(metrics.cross_view_candidate_ratio > 0.0);
        assert!(metrics.weak_candidate_ratio > 0.0);
    }

    #[test]
    fn dense_fusion_neighbor_merge_keeps_consistent_cross_view_groups() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.02, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
        ];
        let lhs = DenseDepthSample {
            frame_index: 0,
            uv: [0.50, 0.50],
            depth: 0.40,
            confidence: 0.90,
            color: [0.45, 0.50, 0.55],
            track_index: Some(0),
            propagated_support_ratio: 0.0,
        };
        let rhs = DenseDepthSample {
            frame_index: 1,
            uv: [0.49, 0.50],
            depth: 0.40,
            confidence: 0.88,
            color: [0.46, 0.50, 0.55],
            track_index: Some(0),
            propagated_support_ratio: 0.0,
        };
        let conflict = DenseDepthSample {
            frame_index: 2,
            uv: [0.51, 0.50],
            depth: 0.20,
            confidence: 0.88,
            color: [0.95, 0.05, 0.05],
            track_index: Some(1),
            propagated_support_ratio: 0.0,
        };
        let mut grouped = HashMap::new();
        grouped.insert((0, 0, 0), vec![lhs]);
        grouped.insert((1, 0, 0), vec![rhs]);
        grouped.insert((0, 1, 0), vec![conflict]);

        let merged = merge_neighboring_dense_fusion_groups(grouped, &poses);
        let merged_sizes = merged.values().map(|group| group.len()).collect::<Vec<_>>();

        assert_eq!(merged.len(), 2);
        assert!(merged_sizes.contains(&2));
        assert!(merged_sizes.contains(&1));
    }

    #[test]
    fn track_aware_dense_fusion_merges_same_track_projection_neighbors() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.02, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.05, 0.0, 0.0],
                yaw_radians: 0.0,
            },
        ];
        let lhs = DenseDepthSample {
            frame_index: 0,
            uv: [0.50, 0.50],
            depth: 0.40,
            confidence: 0.90,
            color: [0.45, 0.50, 0.55],
            track_index: Some(42),
            propagated_support_ratio: 0.0,
        };
        let rhs = DenseDepthSample {
            frame_index: 1,
            uv: [0.51, 0.50],
            depth: 0.40,
            confidence: 0.88,
            color: [0.46, 0.50, 0.55],
            track_index: Some(42),
            propagated_support_ratio: 0.0,
        };
        let different_track = DenseDepthSample {
            frame_index: 2,
            uv: [0.52, 0.50],
            depth: 0.40,
            confidence: 0.86,
            color: [0.48, 0.50, 0.55],
            track_index: Some(7),
            propagated_support_ratio: 0.0,
        };
        let untracked_grid_like = DenseDepthSample {
            frame_index: 2,
            uv: [0.50, 0.52],
            depth: 0.40,
            confidence: 0.84,
            color: [0.46, 0.50, 0.55],
            track_index: None,
            propagated_support_ratio: 1.0,
        };
        let mut grouped = HashMap::new();
        grouped.insert((0, 0, 10), vec![lhs]);
        grouped.insert((1, 0, 10), vec![rhs]);
        grouped.insert((2, 0, 10), vec![different_track]);
        grouped.insert((0, 1, 10), vec![untracked_grid_like]);

        let merged = merge_track_aware_dense_fusion_groups(grouped, &poses);
        let mut merged_sizes = merged.values().map(|group| group.len()).collect::<Vec<_>>();
        merged_sizes.sort_unstable();

        assert_eq!(merged_sizes, vec![1, 1, 2]);
    }

    #[test]
    fn dense_depth_grid_regularization_stabilizes_low_confidence_cells() {
        let mut cells = vec![DenseDepthCell {
            frame_index: 0,
            grid_x: 8,
            grid_y: 8,
            depth: 0.62,
            confidence: 0.10,
            color: [0.8, 0.2, 0.2],
            observed_weight: 0.20,
            propagated_weight: 0.0,
        }];
        for (grid_x, grid_y) in [(7, 8), (9, 8), (8, 7), (8, 9)] {
            cells.push(DenseDepthCell {
                frame_index: 0,
                grid_x,
                grid_y,
                depth: 0.50,
                confidence: 0.80,
                color: [0.4, 0.5, 0.6],
                observed_weight: 1.60,
                propagated_weight: 0.0,
            });
        }
        for grid_x in 0..4 {
            cells.push(DenseDepthCell {
                frame_index: 0,
                grid_x,
                grid_y: 0,
                depth: 0.05,
                confidence: 0.05,
                color: [0.1, 0.1, 0.1],
                observed_weight: 0.10,
                propagated_weight: 0.0,
            });
        }

        let regularized = regularize_dense_depth_grid(cells);
        let center = regularized
            .iter()
            .find(|cell| cell.grid_x == 8 && cell.grid_y == 8)
            .expect("center cell should remain");

        assert!(center.depth < 0.62);
        assert!(center.depth > 0.54);
        assert!(center.confidence > 0.10);
    }

    #[test]
    fn track_projected_depth_cells_propagate_weak_cross_view_priors() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.02, 0.0, 0.10],
                yaw_radians: 0.0,
            },
        ];
        let sample = DenseDepthSample {
            frame_index: 0,
            uv: [0.50, 0.50],
            depth: 0.40,
            confidence: 0.90,
            color: [0.4, 0.5, 0.6],
            track_index: Some(3),
            propagated_support_ratio: 0.0,
        };
        let cell_count =
            (poses.len() as u32 * DENSE_DEPTH_GRID_SIZE * DENSE_DEPTH_GRID_SIZE) as usize;
        let mut depth_sum = vec![0.0_f32; cell_count];
        let mut depth_sq_sum = vec![0.0_f32; cell_count];
        let mut color_sum = vec![[0.0_f32; 3]; cell_count];
        let mut weight_sum = vec![0.0_f32; cell_count];
        let mut propagated_weight_sum = vec![0.0_f32; cell_count];

        propagate_track_projected_depth_cells(
            std::slice::from_ref(&sample),
            &poses,
            &mut depth_sum,
            &mut depth_sq_sum,
            &mut color_sum,
            &mut weight_sum,
            &mut propagated_weight_sum,
        );

        let position = dense_sample_world_position(sample, poses[0]);
        let projected_uv = project_sparse_point_to_dense_uv(position, poses[1]).unwrap();
        let x = (projected_uv[0] * DENSE_DEPTH_GRID_SIZE as f32)
            .floor()
            .clamp(0.0, (DENSE_DEPTH_GRID_SIZE - 1) as f32) as u32;
        let y = (projected_uv[1] * DENSE_DEPTH_GRID_SIZE as f32)
            .floor()
            .clamp(0.0, (DENSE_DEPTH_GRID_SIZE - 1) as f32) as u32;
        let index = dense_depth_cell_index(1, x, y);

        assert!(weight_sum[index] > 0.0);
        assert!(weight_sum[index] < 0.20);
        assert!(propagated_weight_sum[index] > 0.0);
        assert!((depth_sum[index] / weight_sum[index] - 0.30).abs() < 1e-4);
    }

    #[test]
    fn dense_fusion_carries_propagated_support_ratio() {
        let poses = vec![CameraPose {
            translation: [0.0, 0.0, 0.0],
            yaw_radians: 0.0,
        }];
        let propagated_cell = DenseDepthCell {
            frame_index: 0,
            grid_x: 8,
            grid_y: 8,
            depth: 0.40,
            confidence: 0.60,
            color: [0.4, 0.5, 0.6],
            observed_weight: 0.0,
            propagated_weight: 0.40,
        };

        let sample = dense_depth_cell_to_sample(propagated_cell);
        let dense_points = fuse_dense_depth_samples(&[], &[propagated_cell], &poses);

        assert!(sample.propagated_support_ratio > 0.95);
        assert_eq!(dense_points.len(), 1);
        assert!(dense_points[0].propagated_support_ratio > 0.95);
    }

    #[test]
    fn dense_depth_grid_consistency_boosts_cross_view_support() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.16],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.0, 0.0, 0.32],
                yaw_radians: 0.0,
            },
        ];
        let cells = vec![
            DenseDepthCell {
                frame_index: 0,
                grid_x: 8,
                grid_y: 8,
                depth: 0.40,
                confidence: 0.15,
                color: [0.6, 0.5, 0.4],
                observed_weight: 0.30,
                propagated_weight: 0.0,
            },
            DenseDepthCell {
                frame_index: 1,
                grid_x: 8,
                grid_y: 8,
                depth: 0.40,
                confidence: 0.15,
                color: [0.6, 0.5, 0.4],
                observed_weight: 0.30,
                propagated_weight: 0.0,
            },
            DenseDepthCell {
                frame_index: 2,
                grid_x: 1,
                grid_y: 1,
                depth: 0.05,
                confidence: 0.15,
                color: [0.2, 0.2, 0.2],
                observed_weight: 0.30,
                propagated_weight: 0.0,
            },
        ];

        let filtered = filter_dense_depth_grid_consistency(cells, &poses);
        let supported = filtered
            .iter()
            .find(|cell| cell.frame_index == 0 && cell.grid_x == 8 && cell.grid_y == 8)
            .expect("supported cell should remain");
        assert!(supported.confidence >= 0.15);
        assert!(filtered.len() <= 3);
    }

    #[test]
    fn dense_depth_cross_view_consistency_rewards_depth_color_and_baseline() {
        let poses = vec![
            CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.02, 0.0, 0.16],
                yaw_radians: 0.0,
            },
            CameraPose {
                translation: [0.03, 0.0, 0.32],
                yaw_radians: 0.0,
            },
        ];
        let base = DenseDepthCell {
            frame_index: 0,
            grid_x: 8,
            grid_y: 8,
            depth: 0.40,
            confidence: 0.35,
            color: [0.6, 0.5, 0.4],
            observed_weight: 0.70,
            propagated_weight: 0.0,
        };
        let supported_cells = vec![
            base,
            DenseDepthCell {
                frame_index: 1,
                confidence: 0.80,
                ..base
            },
            DenseDepthCell {
                frame_index: 2,
                confidence: 0.75,
                ..base
            },
        ];
        let conflicting_cells = vec![
            base,
            DenseDepthCell {
                frame_index: 1,
                depth: 0.12,
                confidence: 0.80,
                color: [0.1, 0.1, 0.9],
                ..base
            },
            DenseDepthCell {
                frame_index: 2,
                grid_x: 1,
                grid_y: 1,
                depth: 0.08,
                confidence: 0.75,
                color: [0.9, 0.1, 0.1],
                ..base
            },
        ];

        let position = dense_sample_world_position(dense_depth_cell_to_sample(base), poses[0]);
        let supported =
            dense_depth_cross_view_consistency(base, position, &supported_cells, &poses, 0);
        let conflicting =
            dense_depth_cross_view_consistency(base, position, &conflicting_cells, &poses, 0);

        assert!(supported > conflicting + 0.25);
        assert!(supported > 0.45);
    }
}
