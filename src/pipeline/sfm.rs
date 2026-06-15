use crate::error::{Error, Result};
use image::{GenericImageView, GrayImage, Pixel, RgbImage};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const GRID_COLS: usize = 12;
const GRID_ROWS: usize = 12;
const DESCRIPTOR_RADIUS: i32 = 2;
const MAX_FEATURES_PER_FRAME: usize = 96;
const MAX_MATCHES_PER_PAIR: usize = 48;
const MAX_MATCH_FRAME_DISTANCE: usize = 2;
const EXHAUSTIVE_MATCH_FRAME_LIMIT: usize = 64;
const DENSE_FUSION_BIN_SCALE: f32 = 24.0;

#[derive(Debug, Clone, Copy)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub response: f32,
}

#[derive(Debug, Clone)]
pub struct Descriptor {
    pub values: [f32; 25],
}

#[derive(Debug, Clone)]
pub struct Feature {
    pub keypoint: Keypoint,
    pub descriptor: Descriptor,
    pub color: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct FrameInfo {
    pub path: PathBuf,
    pub frame_index: usize,
    pub width: u32,
    pub height: u32,
    pub intrinsics: CameraIntrinsics,
    pub average_luma: f32,
    pub contrast: f32,
    pub edge_density: f32,
    pub average_color: [f32; 3],
    pub features: Vec<Feature>,
}

#[derive(Debug, Clone, Copy)]
pub struct CameraIntrinsics {
    pub focal_x: f32,
    pub focal_y: f32,
    pub principal_x: f32,
    pub principal_y: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Match {
    pub source_feature: usize,
    pub target_feature: usize,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct FramePairMatch {
    pub source_frame: usize,
    pub target_frame: usize,
    pub matches: Vec<Match>,
    pub mean_score: f32,
    pub inlier_ratio: f32,
    pub mean_motion: [f32; 2],
}

#[derive(Debug, Clone, Copy)]
pub struct CameraPose {
    pub translation: [f32; 3],
    pub yaw_radians: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct SparsePoint {
    pub position: [f32; 3],
    pub confidence: f32,
    pub view_count: u32,
    pub color: [f32; 3],
    pub view_direction: [f32; 3],
    pub depth_hint: f32,
    pub depth_tolerance: f32,
    pub reprojection_error: f32,
    pub track_quality: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct DenseDepthSample {
    pub frame_index: usize,
    pub uv: [f32; 2],
    pub depth: f32,
    pub confidence: f32,
    pub color: [f32; 3],
    pub track_index: Option<usize>,
    pub propagated_support_ratio: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct DenseDepthCell {
    pub frame_index: usize,
    pub grid_x: u32,
    pub grid_y: u32,
    pub depth: f32,
    pub confidence: f32,
    pub color: [f32; 3],
    pub observed_weight: f32,
    pub propagated_weight: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct DensePoint {
    pub position: [f32; 3],
    pub confidence: f32,
    pub supporting_views: u32,
    pub color: [f32; 3],
    pub normal_hint: [f32; 3],
    pub depth_variance: f32,
    pub propagated_support_ratio: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FeatureObservation {
    pub frame_index: usize,
    pub feature_index: usize,
}

#[derive(Debug, Clone)]
pub struct FeatureTrack {
    pub observations: Vec<FeatureObservation>,
    pub mean_score: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BoundingBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl BoundingBox {
    pub fn size(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn center(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) * 0.5,
            (self.min[1] + self.max[1]) * 0.5,
            (self.min[2] + self.max[2]) * 0.5,
        ]
    }
}

#[derive(Debug, Clone)]
pub struct SfmResult {
    pub frames: Vec<FrameInfo>,
    pub pair_matches: Vec<FramePairMatch>,
    pub feature_tracks: Vec<FeatureTrack>,
    pub camera_poses: Vec<CameraPose>,
    pub sparse_points: Vec<SparsePoint>,
    pub dense_depth_samples: Vec<DenseDepthSample>,
    pub dense_depth_grid: Vec<DenseDepthCell>,
    pub dense_points: Vec<DensePoint>,
    pub sparse_bounds: BoundingBox,
    pub point_count: usize,
    pub dense_point_count: usize,
    pub dense_depth_cell_count: usize,
    pub estimated_radius: f32,
    pub center_offset: [f32; 3],
    pub delight_applied: bool,
    pub average_aspect_ratio: f32,
    pub average_brightness: f32,
    pub feature_strength: f32,
    pub reconstruction_quality: f32,
    pub optimized_match_ratio: f32,
    pub mean_track_views: f32,
    pub pose_stability: f32,
    pub track_consistency: f32,
    pub dense_depth_coverage: f32,
    pub dense_depth_candidate_metrics: DenseDepthCandidateMetrics,
    pub dense_fusion_metrics: DenseFusionMetrics,
    pub pose_graph_metrics: PoseGraphMetrics,
    pub track_graph_metrics: TrackGraphMetrics,
    pub ba_metrics: BundleAdjustmentMetrics,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DenseDepthCandidateMetrics {
    pub candidate_count: usize,
    pub mean_consistency: f32,
    pub cross_view_candidate_ratio: f32,
    pub weak_candidate_ratio: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DenseFusionMetrics {
    pub group_count: usize,
    pub cross_view_group_ratio: f32,
    pub mean_group_consistency: f32,
    pub weak_group_ratio: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PoseGraphMetrics {
    pub edge_count: usize,
    pub sequential_edge_count: usize,
    pub loop_edge_count: usize,
    pub weak_loop_edge_ratio: f32,
    pub cycle_count: usize,
    pub weak_cycle_ratio: f32,
    pub mean_cycle_residual: f32,
    pub mean_constraint_confidence: f32,
    pub mean_constraint_residual: f32,
    pub max_constraint_residual: f32,
    pub frame_coverage_ratio: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TrackGraphMetrics {
    pub track_count: usize,
    pub mean_observation_count: f32,
    pub long_track_ratio: f32,
    pub weak_track_ratio: f32,
    pub mean_track_score: f32,
    pub mean_management_score: f32,
    pub frame_coverage_ratio: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BundleAdjustmentMetrics {
    pub before_mean_reprojection_error: f32,
    pub after_mean_reprojection_error: f32,
    pub before_mean_track_quality: f32,
    pub after_mean_track_quality: f32,
    pub before_mean_depth_tolerance: f32,
    pub after_mean_depth_tolerance: f32,
    pub point_count_before: usize,
    pub point_count_after: usize,
    pub reprojection_improvement: f32,
    pub track_quality_improvement: f32,
}

#[derive(Debug, Clone)]
pub struct StructureFromMotion {
    tmp_dir: PathBuf,
    verbose: bool,
}

impl StructureFromMotion {
    pub fn new(tmp_dir: PathBuf, verbose: bool) -> Self {
        Self { tmp_dir, verbose }
    }

    pub fn process(&self, input_path: &Path, delight_enabled: bool) -> Result<SfmResult> {
        let frames = discover_frames(input_path)?;
        let raw_pair_matches = match_frames(&frames);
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
        let dense_depth_samples =
            estimate_dense_depth_samples(&frames, &feature_tracks, &camera_poses, &sparse_points);
        let dense_depth_grid = build_dense_depth_grid(&frames, &dense_depth_samples, &camera_poses);
        let dense_points =
            fuse_dense_depth_samples(&dense_depth_samples, &dense_depth_grid, &camera_poses);
        let dense_depth_candidate_metrics =
            estimate_dense_depth_candidate_metrics(&dense_depth_samples, &camera_poses);
        let dense_fusion_metrics =
            estimate_dense_fusion_metrics(&dense_depth_samples, &dense_depth_grid, &camera_poses);
        let pose_graph_metrics =
            estimate_pose_graph_metrics(frames.len(), &pair_matches, &camera_poses);
        let track_graph_metrics = estimate_track_graph_metrics(frames.len(), &feature_tracks);
        let sparse_bounds = compute_reconstruction_bounds(&sparse_points, &dense_points);
        let dense_depth_coverage = estimate_dense_depth_coverage(&frames, &dense_depth_grid);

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
        let dense_point_count = dense_points.len().min(262_144);
        let dense_depth_cell_count = dense_depth_grid.len().min(262_144);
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
            + (dense_points.len() as f32 / 4096.0).clamp(0.0, 1.0) * 0.12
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
                "SfM stage: {} frame(s), features={}, pairs={}, loops={}, weak_loops={:.3}, cycles={}, cycle_residual={:.3}, weak_cycles={:.3}, pose_residual={:.3}, pose_coverage={:.3}, tracks={}, track_obs={:.2}, long_tracks={:.3}, weak_tracks={:.3}, sparse_points={}/{}, dense_samples={}, dense_cells={}, dense_points={}, dense_coverage={:.3}, depth_candidate_consistency={:.3}, depth_candidate_cross_view={:.3}, dense_fusion={:.3}, weak_groups={:.3}, cross_view_groups={:.3}, match_score={:.3}, inliers={:.3}, track_views={:.2}, pose_stability={:.3}, track_consistency={:.3}, ba_error={:.3}->{:.3}, quality={:.3}, delight={}",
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
                dense_depth_samples.len(),
                dense_depth_grid.len(),
                dense_points.len(),
                dense_depth_coverage,
                dense_depth_candidate_metrics.mean_consistency,
                dense_depth_candidate_metrics.cross_view_candidate_ratio,
                dense_fusion_metrics.mean_group_consistency,
                dense_fusion_metrics.weak_group_ratio,
                dense_fusion_metrics.cross_view_group_ratio,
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
            dense_depth_samples,
            dense_depth_grid,
            dense_points,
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
            dense_depth_candidate_metrics,
            dense_fusion_metrics,
            pose_graph_metrics,
            track_graph_metrics,
            ba_metrics,
        })
    }
}

fn discover_frames(input_path: &Path) -> Result<Vec<FrameInfo>> {
    if input_path.is_file() {
        if is_supported_image(input_path) {
            return Ok(vec![analyze_frame(input_path, 0)?]);
        }

        return Err(Error::Argument(format!(
            "Unsupported input file {}. Expected an image.",
            input_path.display()
        )));
    }

    if !input_path.is_dir() {
        return Err(Error::Argument(format!(
            "Input path {} is neither a file nor a directory.",
            input_path.display()
        )));
    }

    let mut frame_paths = Vec::new();
    for entry in fs::read_dir(input_path)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && is_supported_image(&path) {
            frame_paths.push(path);
        }
    }

    frame_paths.sort();

    if frame_paths.is_empty() {
        return Err(Error::Argument(format!(
            "No supported image files found in {}",
            input_path.display()
        )));
    }

    let mut frames = Vec::with_capacity(frame_paths.len());
    for (frame_index, path) in frame_paths.into_iter().enumerate() {
        frames.push(analyze_frame(&path, frame_index)?);
    }

    Ok(frames)
}

fn is_supported_image(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some(ext)
            if ext.eq_ignore_ascii_case("png")
                || ext.eq_ignore_ascii_case("jpg")
                || ext.eq_ignore_ascii_case("jpeg")
                || ext.eq_ignore_ascii_case("bmp")
                || ext.eq_ignore_ascii_case("tif")
                || ext.eq_ignore_ascii_case("tiff")
                || ext.eq_ignore_ascii_case("webp")
    )
}

fn analyze_frame(path: &Path, frame_index: usize) -> Result<FrameInfo> {
    let image = image::open(path)?;
    let (width, height) = image.dimensions();
    let rgb = image.to_rgb8();
    let gray = image.to_luma8();

    let mut luma_sum = 0.0_f32;
    let mut luma_sq_sum = 0.0_f32;
    let mut edge_hits = 0usize;
    let mut sample_count = 0usize;

    for y in 0..height {
        for x in 0..width {
            let pixel = rgb.get_pixel(x, y).channels();
            let luma = rgb_to_luma(pixel[0], pixel[1], pixel[2]);
            luma_sum += luma;
            luma_sq_sum += luma * luma;
            sample_count += 1;

            if x > 0 && y > 0 {
                let left = rgb.get_pixel(x - 1, y).channels();
                let up = rgb.get_pixel(x, y - 1).channels();
                let left_luma = rgb_to_luma(left[0], left[1], left[2]);
                let up_luma = rgb_to_luma(up[0], up[1], up[2]);
                let gradient = (luma - left_luma).abs() + (luma - up_luma).abs();
                if gradient > 0.18 {
                    edge_hits += 1;
                }
            }
        }
    }

    let denom = sample_count.max(1) as f32;
    let average_luma = luma_sum / denom;
    let variance = (luma_sq_sum / denom) - average_luma * average_luma;
    let contrast = variance.max(0.0).sqrt().clamp(0.0, 1.0);
    let edge_density = edge_hits as f32 / denom;
    let average_color = average_rgb(&rgb);
    let features = extract_features(&gray, &rgb);
    Ok(FrameInfo {
        path: path.to_path_buf(),
        frame_index,
        width,
        height,
        intrinsics: estimate_default_intrinsics(width, height),
        average_luma,
        contrast,
        edge_density,
        average_color,
        features,
    })
}

fn estimate_default_intrinsics(width: u32, height: u32) -> CameraIntrinsics {
    let max_dim = width.max(height).max(1) as f32;
    let focal = max_dim * 1.15;
    CameraIntrinsics {
        focal_x: focal,
        focal_y: focal,
        principal_x: width as f32 * 0.5,
        principal_y: height as f32 * 0.5,
    }
}

fn extract_features(gray: &GrayImage, rgb: &RgbImage) -> Vec<Feature> {
    let width = gray.width().max(1);
    let height = gray.height().max(1);
    let step_x = (width as usize / GRID_COLS.max(1)).max(1);
    let step_y = (height as usize / GRID_ROWS.max(1)).max(1);

    let mut candidates = Vec::with_capacity(GRID_COLS * GRID_ROWS);
    for gy in 0..GRID_ROWS {
        for gx in 0..GRID_COLS {
            let x0 = gx * step_x;
            let x1 = ((gx + 1) * step_x).min(width as usize);
            let y0 = gy * step_y;
            let y1 = ((gy + 1) * step_y).min(height as usize);

            let mut best: Option<Keypoint> = None;
            for y in y0.max(1)..y1.saturating_sub(1).max(y0.max(1) + 1) {
                for x in x0.max(1)..x1.saturating_sub(1).max(x0.max(1) + 1) {
                    let response = local_response(gray, x as u32, y as u32);
                    if best
                        .as_ref()
                        .map(|kp| response > kp.response)
                        .unwrap_or(true)
                    {
                        best = Some(Keypoint {
                            x: x as f32,
                            y: y as f32,
                            response,
                        });
                    }
                }
            }

            if let Some(keypoint) = best {
                if keypoint.response > 0.03 {
                    let descriptor = build_descriptor(gray, keypoint);
                    let color = sample_feature_color(rgb, keypoint);
                    candidates.push(Feature {
                        keypoint,
                        descriptor,
                        color,
                    });
                }
            }
        }
    }

    candidates.sort_by(|lhs, rhs| rhs.keypoint.response.total_cmp(&lhs.keypoint.response));
    candidates.truncate(MAX_FEATURES_PER_FRAME);
    candidates
}

fn local_response(gray: &GrayImage, x: u32, y: u32) -> f32 {
    let center = gray.get_pixel(x, y)[0] as f32 / 255.0;
    let left = gray.get_pixel(x - 1, y)[0] as f32 / 255.0;
    let right = gray.get_pixel(x + 1, y)[0] as f32 / 255.0;
    let up = gray.get_pixel(x, y - 1)[0] as f32 / 255.0;
    let down = gray.get_pixel(x, y + 1)[0] as f32 / 255.0;

    let gx = right - left;
    let gy = down - up;
    let laplacian = (left + right + up + down - center * 4.0).abs();
    ((gx * gx + gy * gy).sqrt() * 0.7 + laplacian * 0.3).clamp(0.0, 1.0)
}

fn build_descriptor(gray: &GrayImage, keypoint: Keypoint) -> Descriptor {
    let mut values = [0.0_f32; 25];
    let width = gray.width() as i32;
    let height = gray.height() as i32;
    let mut i = 0usize;
    for dy in -DESCRIPTOR_RADIUS..=DESCRIPTOR_RADIUS {
        for dx in -DESCRIPTOR_RADIUS..=DESCRIPTOR_RADIUS {
            let x = (keypoint.x as i32 + dx).clamp(0, width - 1) as u32;
            let y = (keypoint.y as i32 + dy).clamp(0, height - 1) as u32;
            values[i] = gray.get_pixel(x, y)[0] as f32 / 255.0;
            i += 1;
        }
    }

    let mean = values.iter().copied().sum::<f32>() / values.len() as f32;
    let mut variance = 0.0;
    for value in &mut values {
        *value -= mean;
        variance += *value * *value;
    }
    let norm = variance.sqrt().max(1e-6);
    for value in &mut values {
        *value /= norm;
    }

    Descriptor { values }
}

fn sample_feature_color(rgb: &RgbImage, keypoint: Keypoint) -> [f32; 3] {
    let width = rgb.width() as i32;
    let height = rgb.height() as i32;
    let mut accum = [0.0_f32; 3];
    let mut weight_sum = 0.0_f32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let x = (keypoint.x.round() as i32 + dx).clamp(0, width - 1) as u32;
            let y = (keypoint.y.round() as i32 + dy).clamp(0, height - 1) as u32;
            let pixel = rgb.get_pixel(x, y);
            let distance_sq = (dx * dx + dy * dy) as f32;
            let weight = 1.0 / (1.0 + distance_sq);
            accum[0] += (pixel[0] as f32 / 255.0) * weight;
            accum[1] += (pixel[1] as f32 / 255.0) * weight;
            accum[2] += (pixel[2] as f32 / 255.0) * weight;
            weight_sum += weight;
        }
    }

    if weight_sum <= 1e-6 {
        [0.5, 0.5, 0.5]
    } else {
        [
            accum[0] / weight_sum,
            accum[1] / weight_sum,
            accum[2] / weight_sum,
        ]
    }
}

fn match_frames(frames: &[FrameInfo]) -> Vec<FramePairMatch> {
    if frames.len() < 2 {
        return Vec::new();
    }

    let mut pairs = Vec::new();
    for source_index in 0..frames.len() - 1 {
        for target_index in source_index + 1..frames.len() {
            let source = &frames[source_index];
            let target = &frames[target_index];
            let frame_gap = target_index - source_index;
            if !should_attempt_pair_match(source, target, frame_gap, frames.len()) {
                continue;
            }
            let mut matches = collect_bidirectional_matches(source, target);
            if matches.is_empty() && target_index == source_index + 1 {
                matches = fallback_best_match(source, target);
            }
            if matches.is_empty() {
                continue;
            }
            if !should_keep_raw_pair_matches(&matches, source, target, frame_gap) {
                continue;
            }

            matches.sort_by(|lhs, rhs| rhs.score.total_cmp(&lhs.score));
            let match_budget = if frame_gap > MAX_MATCH_FRAME_DISTANCE {
                MAX_MATCHES_PER_PAIR / 2
            } else {
                MAX_MATCHES_PER_PAIR
            };
            matches.truncate(match_budget.max(8));
            let mean_score = if matches.is_empty() {
                0.0
            } else {
                matches.iter().map(|m| m.score).sum::<f32>() / matches.len() as f32
            };
            let mean_motion = average_motion(source, target, &matches);

            pairs.push(FramePairMatch {
                source_frame: source_index,
                target_frame: target_index,
                matches,
                mean_score,
                inlier_ratio: 1.0,
                mean_motion: [mean_motion.0, mean_motion.1],
            });
        }
    }

    pairs.sort_by_key(|pair| (pair.source_frame, pair.target_frame));
    pairs
}

fn should_attempt_pair_match(
    source: &FrameInfo,
    target: &FrameInfo,
    frame_gap: usize,
    frame_count: usize,
) -> bool {
    if frame_gap <= MAX_MATCH_FRAME_DISTANCE {
        return true;
    }
    if frame_count <= EXHAUSTIVE_MATCH_FRAME_LIMIT {
        return true;
    }

    frame_gap <= 6 || pair_appearance_gap(source, target) <= 0.22
}

fn should_keep_raw_pair_matches(
    matches: &[Match],
    source: &FrameInfo,
    target: &FrameInfo,
    frame_gap: usize,
) -> bool {
    if frame_gap <= MAX_MATCH_FRAME_DISTANCE {
        return true;
    }
    if matches.len() < 4 || pair_appearance_gap(source, target) > 0.24 {
        return false;
    }

    let mean_score =
        matches.iter().map(|matched| matched.score).sum::<f32>() / matches.len() as f32;
    mean_score >= 0.76
}

fn pair_appearance_gap(source: &FrameInfo, target: &FrameInfo) -> f32 {
    (source.average_luma - target.average_luma).abs()
        + (source.contrast - target.contrast).abs() * 0.5
        + (source.edge_density - target.edge_density).abs() * 0.5
}

fn filter_pair_matches(frames: &[FrameInfo], raw_pairs: &[FramePairMatch]) -> Vec<FramePairMatch> {
    let mut filtered = Vec::with_capacity(raw_pairs.len());
    for pair in raw_pairs {
        let source = &frames[pair.source_frame];
        let target = &frames[pair.target_frame];
        let frame_gap = (pair.target_frame - pair.source_frame).max(1) as f32;
        let (base_dx, base_dy) = average_motion(source, target, &pair.matches);
        let residual_threshold = (0.045 + frame_gap * 0.015).clamp(0.05, 0.11);
        let min_score = (0.78 - (frame_gap - 1.0) * 0.02).clamp(0.70, 0.78);
        let mut kept = Vec::new();
        for matched in &pair.matches {
            let [dx, dy] = motion_for_match(source, target, matched);
            let residual = ((dx - base_dx).powi(2) + (dy - base_dy).powi(2)).sqrt();
            let gap_normalized = residual / frame_gap.sqrt().max(1.0);
            if residual < residual_threshold && gap_normalized < 0.07 && matched.score > min_score {
                kept.push(*matched);
            }
        }

        if kept.len() >= 3 {
            let (refined_dx, refined_dy) = average_motion(source, target, &kept);
            kept.retain(|matched| {
                let [dx, dy] = motion_for_match(source, target, matched);
                let residual = ((dx - refined_dx).powi(2) + (dy - refined_dy).powi(2)).sqrt();
                residual < residual_threshold * 0.8 || matched.score > 0.88
            });
        }

        if pair.matches.len() >= 4 {
            let model = estimate_pair_motion_model(source, target, &pair.matches);
            let model_threshold = residual_threshold * 0.82;
            let mut model_kept = Vec::new();
            for matched in &pair.matches {
                let residual = pair_motion_model_residual(source, target, matched, model);
                let adaptive_threshold =
                    model_threshold * (1.0 + (1.0 - matched.score).clamp(0.0, 0.4));
                if residual < adaptive_threshold || matched.score > 0.94 && residual < 0.13 {
                    model_kept.push(*matched);
                }
            }
            if model_kept.len() >= kept.len().max(3) {
                kept = model_kept;
            } else if kept.len() >= 4 {
                kept.retain(|matched| {
                    let residual = pair_motion_model_residual(source, target, matched, model);
                    residual < model_threshold || matched.score > 0.92
                });
            }
        }

        if pair.matches.len() >= 8 {
            let epipolar_kept = epipolar_geometry_inliers(source, target, &pair.matches);
            if epipolar_kept.len() >= kept.len().max(4) {
                kept = epipolar_kept;
            } else if kept.len() >= 6 {
                let epipolar_model = estimate_epipolar_line_model(source, target, &kept);
                kept.retain(|matched| {
                    epipolar_line_residual(source, target, matched, epipolar_model) < 0.030
                        || matched.score > 0.92
                });
            }
        }

        if kept.is_empty() && !pair.matches.is_empty() {
            let mut fallback = None;
            let mut fallback_score = f32::NEG_INFINITY;
            for matched in &pair.matches {
                let [dx, dy] = motion_for_match(source, target, matched);
                let residual = ((dx - base_dx).powi(2) + (dy - base_dy).powi(2)).sqrt();
                let candidate_score = matched.score - residual * (4.5 / frame_gap.sqrt().max(1.0));
                if candidate_score > fallback_score {
                    fallback_score = candidate_score;
                    fallback = Some(*matched);
                }
            }
            if let Some(best) = fallback {
                kept.push(best);
            }
        }

        let mean_score = if kept.is_empty() {
            0.0
        } else {
            kept.iter().map(|m| m.score).sum::<f32>() / kept.len() as f32
        };
        let mean_motion = average_motion(source, target, &kept);
        let inlier_ratio = if pair.matches.is_empty() {
            0.0
        } else {
            kept.len() as f32 / pair.matches.len() as f32
        };
        let consistency = loop_closure_consistency_score(
            pair.source_frame,
            pair.target_frame,
            kept.len(),
            mean_score,
            inlier_ratio,
            [mean_motion.0, mean_motion.1],
        );
        if pair.target_frame.saturating_sub(pair.source_frame) > MAX_MATCH_FRAME_DISTANCE {
            if kept.len() < 4 || consistency < 0.24 {
                continue;
            }
        }

        filtered.push(FramePairMatch {
            source_frame: pair.source_frame,
            target_frame: pair.target_frame,
            matches: kept,
            mean_score,
            inlier_ratio: if pair.target_frame.saturating_sub(pair.source_frame)
                > MAX_MATCH_FRAME_DISTANCE
            {
                inlier_ratio * consistency.clamp(0.72, 1.0)
            } else {
                inlier_ratio
            },
            mean_motion: [mean_motion.0, mean_motion.1],
        });
    }

    filtered
}

#[derive(Debug, Clone, Copy)]
struct PairMotionModel {
    source_center: [f32; 2],
    target_center: [f32; 2],
    scale: f32,
    rotation: f32,
}

fn estimate_pair_motion_model(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> PairMotionModel {
    if matches.len() < 2 {
        let (dx, dy) = average_motion(source, target, matches);
        return PairMotionModel {
            source_center: [0.5, 0.5],
            target_center: [0.5 + dx, 0.5 + dy],
            scale: 1.0,
            rotation: 0.0,
        };
    }

    let mut best_model = translation_pair_motion_model(source, target, matches);
    let mut best_score = score_pair_motion_model(source, target, matches, best_model);

    for lhs_index in 0..matches.len() {
        for rhs_index in lhs_index + 1..matches.len() {
            let Some(model) = pair_motion_model_from_two_matches(
                source,
                target,
                matches[lhs_index],
                matches[rhs_index],
            ) else {
                continue;
            };
            let score = score_pair_motion_model(source, target, matches, model);
            if score > best_score {
                best_score = score;
                best_model = model;
            }
        }
    }

    let inliers = pair_motion_model_inliers(source, target, matches, best_model, 0.075);
    if inliers.len() >= 3 {
        estimate_pair_motion_model_from_correspondences(source, target, &inliers)
    } else {
        best_model
    }
}

fn translation_pair_motion_model(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> PairMotionModel {
    let (dx, dy) = average_motion(source, target, matches);
    PairMotionModel {
        source_center: [0.5, 0.5],
        target_center: [0.5 + dx, 0.5 + dy],
        scale: 1.0,
        rotation: 0.0,
    }
}

fn pair_motion_model_from_two_matches(
    source: &FrameInfo,
    target: &FrameInfo,
    lhs: Match,
    rhs: Match,
) -> Option<PairMotionModel> {
    let lhs_src = normalized_keypoint(source, lhs.source_feature);
    let rhs_src = normalized_keypoint(source, rhs.source_feature);
    let lhs_dst = normalized_keypoint(target, lhs.target_feature);
    let rhs_dst = normalized_keypoint(target, rhs.target_feature);
    let src_delta = [rhs_src[0] - lhs_src[0], rhs_src[1] - lhs_src[1]];
    let dst_delta = [rhs_dst[0] - lhs_dst[0], rhs_dst[1] - lhs_dst[1]];
    let src_len = (src_delta[0] * src_delta[0] + src_delta[1] * src_delta[1]).sqrt();
    let dst_len = (dst_delta[0] * dst_delta[0] + dst_delta[1] * dst_delta[1]).sqrt();
    if src_len < 1e-4 || dst_len < 1e-4 {
        return None;
    }

    let src_angle = src_delta[1].atan2(src_delta[0]);
    let dst_angle = dst_delta[1].atan2(dst_delta[0]);
    Some(PairMotionModel {
        source_center: [
            (lhs_src[0] + rhs_src[0]) * 0.5,
            (lhs_src[1] + rhs_src[1]) * 0.5,
        ],
        target_center: [
            (lhs_dst[0] + rhs_dst[0]) * 0.5,
            (lhs_dst[1] + rhs_dst[1]) * 0.5,
        ],
        scale: (dst_len / src_len).clamp(0.55, 1.85),
        rotation: dst_angle - src_angle,
    })
}

fn estimate_pair_motion_model_from_correspondences(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> PairMotionModel {
    if matches.len() < 2 {
        return translation_pair_motion_model(source, target, matches);
    }

    let mut source_center = [0.0_f32; 2];
    let mut target_center = [0.0_f32; 2];
    let mut weight_sum = 0.0_f32;
    for matched in matches {
        let src = normalized_keypoint(source, matched.source_feature);
        let dst = normalized_keypoint(target, matched.target_feature);
        let weight = matched.score.max(0.05);
        source_center[0] += src[0] * weight;
        source_center[1] += src[1] * weight;
        target_center[0] += dst[0] * weight;
        target_center[1] += dst[1] * weight;
        weight_sum += weight;
    }
    if weight_sum <= 1e-6 {
        return translation_pair_motion_model(source, target, matches);
    }
    source_center[0] /= weight_sum;
    source_center[1] /= weight_sum;
    target_center[0] /= weight_sum;
    target_center[1] /= weight_sum;

    let mut a = 0.0_f32;
    let mut b = 0.0_f32;
    let mut source_energy = 0.0_f32;
    let mut target_energy = 0.0_f32;
    for matched in matches {
        let src = normalized_keypoint(source, matched.source_feature);
        let dst = normalized_keypoint(target, matched.target_feature);
        let sx = src[0] - source_center[0];
        let sy = src[1] - source_center[1];
        let tx = dst[0] - target_center[0];
        let ty = dst[1] - target_center[1];
        let weight = matched.score.max(0.05);
        a += weight * (sx * tx + sy * ty);
        b += weight * (sx * ty - sy * tx);
        source_energy += weight * (sx * sx + sy * sy);
        target_energy += weight * (tx * tx + ty * ty);
    }

    if source_energy <= 1e-8 || target_energy <= 1e-8 {
        return translation_pair_motion_model(source, target, matches);
    }

    PairMotionModel {
        source_center,
        target_center,
        scale: (target_energy / source_energy).sqrt().clamp(0.55, 1.85),
        rotation: b.atan2(a),
    }
}

fn pair_motion_model_inliers(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
    model: PairMotionModel,
    threshold: f32,
) -> Vec<Match> {
    matches
        .iter()
        .copied()
        .filter(|matched| pair_motion_model_residual(source, target, matched, model) <= threshold)
        .collect()
}

fn score_pair_motion_model(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
    model: PairMotionModel,
) -> f32 {
    let mut score = 0.0_f32;
    for matched in matches {
        let residual = pair_motion_model_residual(source, target, matched, model);
        let inlier_weight = (1.0 - residual / 0.12).clamp(0.0, 1.0);
        score += inlier_weight * matched.score;
    }
    score
}

fn pair_motion_model_residual(
    source: &FrameInfo,
    target: &FrameInfo,
    matched: &Match,
    model: PairMotionModel,
) -> f32 {
    let src = normalized_keypoint(source, matched.source_feature);
    let dst = normalized_keypoint(target, matched.target_feature);
    let centered = [
        src[0] - model.source_center[0],
        src[1] - model.source_center[1],
    ];
    let (sin_r, cos_r) = model.rotation.sin_cos();
    let predicted = [
        model.target_center[0] + (centered[0] * cos_r - centered[1] * sin_r) * model.scale,
        model.target_center[1] + (centered[0] * sin_r + centered[1] * cos_r) * model.scale,
    ];
    let dx = dst[0] - predicted[0];
    let dy = dst[1] - predicted[1];
    (dx * dx + dy * dy).sqrt()
}

#[derive(Debug, Clone, Copy)]
struct EpipolarLineModel {
    coeffs: [f32; 5],
}

#[derive(Debug, Clone, Copy)]
struct EssentialMatrixModel {
    coeffs: [f32; 9],
}

fn epipolar_geometry_inliers(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> Vec<Match> {
    let model = estimate_epipolar_line_model(source, target, matches);
    let threshold = if matches.len() >= 16 { 0.022 } else { 0.030 };
    let line_inliers = matches
        .iter()
        .copied()
        .filter(|matched| {
            epipolar_line_residual(source, target, matched, model) <= threshold
                || matched.score > 0.94
                    && epipolar_line_residual(source, target, matched, model) <= threshold * 1.8
        })
        .collect::<Vec<_>>();
    let matrix_inliers = essential_matrix_ransac_inliers(source, target, matches);
    let translation_inliers = epipolar_translation_consensus_inliers(source, target, matches);
    let line_translation_consensus = intersect_match_sets(&line_inliers, &translation_inliers);
    let consensus_inliers = if matrix_inliers.len() >= 6 {
        intersect_match_sets(&line_translation_consensus, &matrix_inliers)
    } else {
        line_translation_consensus
    };
    if consensus_inliers.len() >= 4 {
        return consensus_inliers;
    }
    if matrix_inliers.len() >= line_inliers.len().max(6) {
        return matrix_inliers;
    }
    if translation_inliers.len() >= line_inliers.len().max(4) {
        translation_inliers
    } else {
        line_inliers
    }
}

fn intersect_match_sets(lhs: &[Match], rhs: &[Match]) -> Vec<Match> {
    lhs.iter()
        .copied()
        .filter(|lhs_match| {
            rhs.iter().any(|rhs_match| {
                lhs_match.source_feature == rhs_match.source_feature
                    && lhs_match.target_feature == rhs_match.target_feature
            })
        })
        .collect()
}

fn essential_matrix_ransac_inliers(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> Vec<Match> {
    if matches.len() < 8 {
        return Vec::new();
    }

    let mut best_model = estimate_essential_matrix_model(source, target, matches);
    let mut best_score = score_essential_matrix_model(source, target, matches, best_model);
    let mut ranked = matches.to_vec();
    ranked.sort_by(|lhs, rhs| rhs.score.total_cmp(&lhs.score));
    let top_subset = ranked.iter().take(8).copied().collect::<Vec<_>>();
    if top_subset.len() == 8 {
        let candidate = estimate_essential_matrix_model(source, target, &top_subset);
        let score = score_essential_matrix_model(source, target, matches, candidate);
        if score > best_score {
            best_score = score;
            best_model = candidate;
        }
    }
    for offset in 0..matches.len().min(18) {
        let mut subset = Vec::with_capacity(8);
        for step in 0..8 {
            subset.push(matches[(offset + step * 3) % matches.len()]);
        }
        let candidate = estimate_essential_matrix_model(source, target, &subset);
        let score = score_essential_matrix_model(source, target, matches, candidate);
        if score > best_score {
            best_score = score;
            best_model = candidate;
        }
    }

    let threshold = if matches.len() >= 16 { 0.020 } else { 0.028 };
    matches
        .iter()
        .copied()
        .filter(|matched| {
            let residual = essential_matrix_residual(source, target, matched, best_model);
            residual <= threshold || matched.score > 0.94 && residual <= threshold * 1.7
        })
        .collect()
}

fn estimate_essential_matrix_model(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> EssentialMatrixModel {
    let mut normal = [[0.0_f32; 9]; 9];
    for matched in matches {
        let src = camera_normalized_keypoint(source, matched.source_feature);
        let dst = camera_normalized_keypoint(target, matched.target_feature);
        let row = [
            dst[0] * src[0],
            dst[0] * src[1],
            dst[0],
            dst[1] * src[0],
            dst[1] * src[1],
            dst[1],
            src[0],
            src[1],
            1.0,
        ];
        let weight = matched.score.clamp(0.05, 1.0);
        for y in 0..9 {
            for x in 0..9 {
                normal[y][x] += row[y] * row[x] * weight;
            }
        }
    }

    let mut coeffs = smallest_eigenvector_jacobi_9x9(normal);
    normalize_matrix_coeffs(&mut coeffs);
    EssentialMatrixModel { coeffs }
}

fn score_essential_matrix_model(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
    model: EssentialMatrixModel,
) -> f32 {
    matches
        .iter()
        .map(|matched| {
            let residual = essential_matrix_residual(source, target, matched, model);
            let robust = (1.0 - residual / 0.060).clamp(0.0, 1.0);
            robust * matched.score
        })
        .sum()
}

fn essential_matrix_residual(
    source: &FrameInfo,
    target: &FrameInfo,
    matched: &Match,
    model: EssentialMatrixModel,
) -> f32 {
    let src = camera_normalized_keypoint(source, matched.source_feature);
    let dst = camera_normalized_keypoint(target, matched.target_feature);
    let e = model.coeffs;
    let ex = [
        e[0] * src[0] + e[1] * src[1] + e[2],
        e[3] * src[0] + e[4] * src[1] + e[5],
        e[6] * src[0] + e[7] * src[1] + e[8],
    ];
    let etx = [
        e[0] * dst[0] + e[3] * dst[1] + e[6],
        e[1] * dst[0] + e[4] * dst[1] + e[7],
        e[2] * dst[0] + e[5] * dst[1] + e[8],
    ];
    let numerator = (dst[0] * ex[0] + dst[1] * ex[1] + ex[2]).abs();
    let denominator = (ex[0] * ex[0] + ex[1] * ex[1] + etx[0] * etx[0] + etx[1] * etx[1])
        .sqrt()
        .max(1e-5);
    (numerator / denominator).clamp(0.0, 1.0)
}

fn estimate_epipolar_line_model(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> EpipolarLineModel {
    if matches.len() < 4 {
        return EpipolarLineModel {
            coeffs: [1.0, 0.0, -1.0, 0.0, 0.0],
        };
    }

    let mut best_model = estimate_epipolar_line_model_weighted(source, target, matches);
    let mut best_score = score_epipolar_line_model(source, target, matches, best_model);
    for candidate in estimate_axis_aligned_epipolar_candidates(source, target, matches) {
        let score = score_epipolar_line_model(source, target, matches, candidate);
        if score > best_score {
            best_score = score;
            best_model = candidate;
        }
    }
    for offset in 0..matches.len().min(12) {
        let mut subset = Vec::new();
        for step in 0..4 {
            subset.push(matches[(offset + step * 3) % matches.len()]);
        }
        let candidate = estimate_epipolar_line_model_weighted(source, target, &subset);
        let score = score_epipolar_line_model(source, target, matches, candidate);
        if score > best_score {
            best_score = score;
            best_model = candidate;
        }
        for candidate in estimate_axis_aligned_epipolar_candidates(source, target, &subset) {
            let score = score_epipolar_line_model(source, target, matches, candidate);
            if score > best_score {
                best_score = score;
                best_model = candidate;
            }
        }
    }
    best_model
}

fn estimate_axis_aligned_epipolar_candidates(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> [EpipolarLineModel; 2] {
    let mut dx_values = Vec::with_capacity(matches.len());
    let mut dy_values = Vec::with_capacity(matches.len());
    for matched in matches {
        let src = normalized_keypoint(source, matched.source_feature);
        let dst = normalized_keypoint(target, matched.target_feature);
        dx_values.push(dst[0] - src[0]);
        dy_values.push(dst[1] - src[1]);
    }
    let dx = median_f32(&mut dx_values);
    let dy = median_f32(&mut dy_values);
    [
        EpipolarLineModel {
            coeffs: normalize_epipolar_coeffs_value([1.0, 0.0, -1.0, 0.0, dx]),
        },
        EpipolarLineModel {
            coeffs: normalize_epipolar_coeffs_value([0.0, 1.0, 0.0, -1.0, dy]),
        },
    ]
}

fn median_f32(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|lhs, rhs| lhs.total_cmp(rhs));
    values[values.len() / 2]
}

fn epipolar_translation_consensus_inliers(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> Vec<Match> {
    let mut dx_values = Vec::with_capacity(matches.len());
    let mut dy_values = Vec::with_capacity(matches.len());
    for matched in matches {
        let src = normalized_keypoint(source, matched.source_feature);
        let dst = normalized_keypoint(target, matched.target_feature);
        dx_values.push(dst[0] - src[0]);
        dy_values.push(dst[1] - src[1]);
    }
    let median_dx = median_f32(&mut dx_values);
    let median_dy = median_f32(&mut dy_values);
    let threshold = if matches.len() >= 16 { 0.040 } else { 0.052 };
    matches
        .iter()
        .copied()
        .filter(|matched| {
            let src = normalized_keypoint(source, matched.source_feature);
            let dst = normalized_keypoint(target, matched.target_feature);
            let dx = dst[0] - src[0] - median_dx;
            let dy = dst[1] - src[1] - median_dy;
            let residual = (dx * dx + dy * dy).sqrt();
            residual <= threshold || matched.score > 0.94 && residual <= threshold * 1.6
        })
        .collect()
}

fn estimate_epipolar_line_model_weighted(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
) -> EpipolarLineModel {
    let mut normal = [[0.0_f32; 5]; 5];
    for matched in matches {
        let src = normalized_keypoint(source, matched.source_feature);
        let dst = normalized_keypoint(target, matched.target_feature);
        let row = [src[0], src[1], dst[0], dst[1], 1.0];
        let weight = matched.score.clamp(0.05, 1.0);
        for y in 0..5 {
            for x in 0..5 {
                normal[y][x] += row[y] * row[x] * weight;
            }
        }
    }

    let mut coeffs = smallest_eigenvector_jacobi_5x5(normal);
    normalize_epipolar_coeffs(&mut coeffs);
    EpipolarLineModel { coeffs }
}

fn score_epipolar_line_model(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &[Match],
    model: EpipolarLineModel,
) -> f32 {
    matches
        .iter()
        .map(|matched| {
            let residual = epipolar_line_residual(source, target, matched, model);
            let robust = (1.0 - residual / 0.055).clamp(0.0, 1.0);
            robust * matched.score
        })
        .sum()
}

fn epipolar_line_residual(
    source: &FrameInfo,
    target: &FrameInfo,
    matched: &Match,
    model: EpipolarLineModel,
) -> f32 {
    let src = normalized_keypoint(source, matched.source_feature);
    let dst = normalized_keypoint(target, matched.target_feature);
    let c = model.coeffs;
    (c[0] * src[0] + c[1] * src[1] + c[2] * dst[0] + c[3] * dst[1] + c[4]).abs()
}

fn smallest_eigenvector_jacobi_5x5(mut matrix: [[f32; 5]; 5]) -> [f32; 5] {
    let mut vectors = [[0.0_f32; 5]; 5];
    for (index, row) in vectors.iter_mut().enumerate() {
        row[index] = 1.0;
    }

    for _ in 0..32 {
        let mut p = 0_usize;
        let mut q = 1_usize;
        let mut max_value = matrix[p][q].abs();
        for y in 0..5 {
            for x in y + 1..5 {
                let value = matrix[y][x].abs();
                if value > max_value {
                    max_value = value;
                    p = y;
                    q = x;
                }
            }
        }
        if max_value < 1e-7 {
            break;
        }

        let theta = 0.5 * (matrix[q][q] - matrix[p][p]).atan2(2.0 * matrix[p][q]);
        let (sin_t, cos_t) = theta.sin_cos();
        for k in 0..5 {
            let mpk = matrix[p][k];
            let mqk = matrix[q][k];
            matrix[p][k] = cos_t * mpk - sin_t * mqk;
            matrix[q][k] = sin_t * mpk + cos_t * mqk;
        }
        for k in 0..5 {
            let mkp = matrix[k][p];
            let mkq = matrix[k][q];
            matrix[k][p] = cos_t * mkp - sin_t * mkq;
            matrix[k][q] = sin_t * mkp + cos_t * mkq;
        }
        for row in &mut vectors {
            let vkp = row[p];
            let vkq = row[q];
            row[p] = cos_t * vkp - sin_t * vkq;
            row[q] = sin_t * vkp + cos_t * vkq;
        }
    }

    let mut min_index = 0;
    for index in 1..5 {
        if matrix[index][index] < matrix[min_index][min_index] {
            min_index = index;
        }
    }

    [
        vectors[0][min_index],
        vectors[1][min_index],
        vectors[2][min_index],
        vectors[3][min_index],
        vectors[4][min_index],
    ]
}

fn smallest_eigenvector_jacobi_9x9(mut matrix: [[f32; 9]; 9]) -> [f32; 9] {
    let mut vectors = [[0.0_f32; 9]; 9];
    for (index, row) in vectors.iter_mut().enumerate() {
        row[index] = 1.0;
    }

    for _ in 0..48 {
        let mut p = 0_usize;
        let mut q = 1_usize;
        let mut max_value = matrix[p][q].abs();
        for y in 0..9 {
            for x in y + 1..9 {
                let value = matrix[y][x].abs();
                if value > max_value {
                    max_value = value;
                    p = y;
                    q = x;
                }
            }
        }
        if max_value < 1e-7 {
            break;
        }

        let theta = 0.5 * (matrix[q][q] - matrix[p][p]).atan2(2.0 * matrix[p][q]);
        let (sin_t, cos_t) = theta.sin_cos();
        for k in 0..9 {
            let mpk = matrix[p][k];
            let mqk = matrix[q][k];
            matrix[p][k] = cos_t * mpk - sin_t * mqk;
            matrix[q][k] = sin_t * mpk + cos_t * mqk;
        }
        for k in 0..9 {
            let mkp = matrix[k][p];
            let mkq = matrix[k][q];
            matrix[k][p] = cos_t * mkp - sin_t * mkq;
            matrix[k][q] = sin_t * mkp + cos_t * mkq;
        }
        for row in &mut vectors {
            let vkp = row[p];
            let vkq = row[q];
            row[p] = cos_t * vkp - sin_t * vkq;
            row[q] = sin_t * vkp + cos_t * vkq;
        }
    }

    let mut min_index = 0;
    for index in 1..9 {
        if matrix[index][index] < matrix[min_index][min_index] {
            min_index = index;
        }
    }

    [
        vectors[0][min_index],
        vectors[1][min_index],
        vectors[2][min_index],
        vectors[3][min_index],
        vectors[4][min_index],
        vectors[5][min_index],
        vectors[6][min_index],
        vectors[7][min_index],
        vectors[8][min_index],
    ]
}

fn normalize_epipolar_coeffs(coeffs: &mut [f32; 5]) {
    let norm = coeffs.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm <= 1e-7 {
        *coeffs = [1.0, 0.0, -1.0, 0.0, 0.0];
    } else {
        for value in coeffs {
            *value /= norm;
        }
    }
}

fn normalize_epipolar_coeffs_value(mut coeffs: [f32; 5]) -> [f32; 5] {
    normalize_epipolar_coeffs(&mut coeffs);
    coeffs
}

fn normalize_matrix_coeffs(coeffs: &mut [f32; 9]) {
    let norm = coeffs.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm <= 1e-7 {
        *coeffs = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    } else {
        for value in coeffs {
            *value /= norm;
        }
    }
}

fn normalized_keypoint(frame: &FrameInfo, feature_index: usize) -> [f32; 2] {
    let keypoint = frame.features[feature_index].keypoint;
    [
        keypoint.x / frame.width.max(1) as f32,
        keypoint.y / frame.height.max(1) as f32,
    ]
}

fn camera_normalized_keypoint(frame: &FrameInfo, feature_index: usize) -> [f32; 2] {
    let keypoint = frame.features[feature_index].keypoint;
    [
        (keypoint.x - frame.intrinsics.principal_x) / frame.intrinsics.focal_x.max(1e-5),
        (keypoint.y - frame.intrinsics.principal_y) / frame.intrinsics.focal_y.max(1e-5),
    ]
}

fn collect_bidirectional_matches(source: &FrameInfo, target: &FrameInfo) -> Vec<Match> {
    let mut matches = Vec::new();
    for (source_index, source_feature) in source.features.iter().enumerate() {
        let Some((target_index, best_score, second_score)) =
            best_two_matches(source_feature, &target.features)
        else {
            continue;
        };
        let ratio_margin = best_score - second_score;
        if best_score < 0.72 || ratio_margin < 0.03 {
            continue;
        }
        let Some((reverse_index, reverse_score, _)) =
            best_two_matches(&target.features[target_index], &source.features)
        else {
            continue;
        };
        if reverse_index != source_index || reverse_score < 0.70 {
            continue;
        }

        matches.push(Match {
            source_feature: source_index,
            target_feature: target_index,
            score: (best_score * 0.7 + reverse_score * 0.3).clamp(0.0, 1.0),
        });
    }

    augment_spatially_consistent_matches(source, target, &mut matches);
    matches
}

fn augment_spatially_consistent_matches(
    source: &FrameInfo,
    target: &FrameInfo,
    matches: &mut Vec<Match>,
) {
    if matches.len() < 2 {
        return;
    }

    let (base_dx, base_dy) = average_motion(source, target, matches);
    let mut used_sources: HashSet<usize> = matches
        .iter()
        .map(|matched| matched.source_feature)
        .collect();
    let mut used_targets: HashSet<usize> = matches
        .iter()
        .map(|matched| matched.target_feature)
        .collect();
    let mut candidates = Vec::new();

    for (source_index, source_feature) in source.features.iter().enumerate() {
        if used_sources.contains(&source_index) {
            continue;
        }
        let Some((target_index, best_score, second_score)) =
            best_two_matches(source_feature, &target.features)
        else {
            continue;
        };
        if used_targets.contains(&target_index) {
            continue;
        }
        let ratio_margin = best_score - second_score;
        if best_score < 0.68 || ratio_margin < 0.012 {
            continue;
        }

        let Some((reverse_index, reverse_score, _)) =
            best_two_matches(&target.features[target_index], &source.features)
        else {
            continue;
        };
        let reverse_support = if reverse_index == source_index {
            1.0
        } else {
            (best_score - reverse_score).abs().min(0.08) / 0.08
        };
        if reverse_index != source_index && reverse_score > best_score + 0.045 {
            continue;
        }

        let candidate = Match {
            source_feature: source_index,
            target_feature: target_index,
            score: (best_score * 0.82 + reverse_support * 0.18).clamp(0.0, 1.0),
        };
        let [dx, dy] = motion_for_match(source, target, &candidate);
        let residual = ((dx - base_dx).powi(2) + (dy - base_dy).powi(2)).sqrt();
        if residual > 0.055 {
            continue;
        }
        candidates.push((candidate, residual));
    }

    candidates.sort_by(|(lhs, lhs_residual), (rhs, rhs_residual)| {
        rhs.score
            .total_cmp(&lhs.score)
            .then_with(|| lhs_residual.total_cmp(rhs_residual))
    });

    let supplement_budget = (MAX_MATCHES_PER_PAIR / 4).max(4);
    for (candidate, _) in candidates.into_iter().take(supplement_budget) {
        if used_sources.insert(candidate.source_feature)
            && used_targets.insert(candidate.target_feature)
        {
            matches.push(candidate);
        }
    }
}

fn fallback_best_match(source: &FrameInfo, target: &FrameInfo) -> Vec<Match> {
    let mut best = None;
    let mut best_score = f32::MIN;
    for (source_index, source_feature) in source.features.iter().enumerate() {
        for (target_index, target_feature) in target.features.iter().enumerate() {
            let score =
                descriptor_similarity(&source_feature.descriptor, &target_feature.descriptor);
            if score > best_score {
                best_score = score;
                best = Some((source_index, target_index, score));
            }
        }
    }

    best.filter(|(_, _, score)| *score > 0.78)
        .map(|(source_feature, target_feature, score)| {
            vec![Match {
                source_feature,
                target_feature,
                score,
            }]
        })
        .unwrap_or_default()
}

fn best_two_matches(feature: &Feature, candidates: &[Feature]) -> Option<(usize, f32, f32)> {
    let mut best_index = None;
    let mut best_score = f32::MIN;
    let mut second_score = f32::MIN;

    for (index, candidate) in candidates.iter().enumerate() {
        let score = descriptor_similarity(&feature.descriptor, &candidate.descriptor);
        if score > best_score {
            second_score = best_score;
            best_score = score;
            best_index = Some(index);
        } else if score > second_score {
            second_score = score;
        }
    }

    best_index.map(|index| (index, best_score, second_score.max(-1.0)))
}

fn build_feature_tracks(pair_matches: &[FramePairMatch]) -> Vec<FeatureTrack> {
    let mut observation_to_node: HashMap<FeatureObservation, usize> = HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut edge_scores: HashMap<((usize, usize), (usize, usize)), f32> = HashMap::new();

    for pair in pair_matches {
        for matched in &pair.matches {
            let source_obs = FeatureObservation {
                frame_index: pair.source_frame,
                feature_index: matched.source_feature,
            };
            let target_obs = FeatureObservation {
                frame_index: pair.target_frame,
                feature_index: matched.target_feature,
            };
            let source_node = ensure_node(&mut observation_to_node, &mut parent, source_obs);
            let target_node = ensure_node(&mut observation_to_node, &mut parent, target_obs);
            union_nodes(&mut parent, source_node, target_node);
            let edge_key = observation_pair_key(source_obs, target_obs);
            edge_scores
                .entry(edge_key)
                .and_modify(|score| *score = score.max(matched.score))
                .or_insert(matched.score);
        }
    }

    let mut grouped: HashMap<usize, Vec<FeatureObservation>> = HashMap::new();
    for (observation, node) in observation_to_node {
        let root = find_root(&mut parent, node);
        grouped.entry(root).or_default().push(observation);
    }

    let mut tracks = Vec::new();
    for (_, observations) in grouped {
        let component_tracks = split_component_into_tracks(observations, &edge_scores);
        tracks.extend(component_tracks);
    }

    tracks.sort_by(|lhs, rhs| rhs.mean_score.total_cmp(&lhs.mean_score));
    tracks
}

fn filter_feature_tracks(feature_tracks: &[FeatureTrack]) -> Vec<FeatureTrack> {
    if feature_tracks.len() < 6 {
        return feature_tracks.to_vec();
    }

    let mut kept = Vec::with_capacity(feature_tracks.len());
    for track in feature_tracks {
        let management_score = track_management_score(track);
        let is_short = track.observations.len() <= 2;
        let is_weak = track.mean_score < 0.62 && management_score < 0.52;
        let is_borderline =
            track.mean_score < 0.56 && management_score < 0.58 && track.observations.len() < 4;
        if is_short && (is_weak || is_borderline) {
            continue;
        }
        kept.push(track.clone());
    }

    if kept.len().max(1) * 2 < feature_tracks.len() {
        feature_tracks.to_vec()
    } else {
        kept
    }
}

fn ensure_node(
    observation_to_node: &mut HashMap<FeatureObservation, usize>,
    parent: &mut Vec<usize>,
    observation: FeatureObservation,
) -> usize {
    if let Some(node) = observation_to_node.get(&observation) {
        *node
    } else {
        let node = parent.len();
        parent.push(node);
        observation_to_node.insert(observation, node);
        node
    }
}

fn find_root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

fn union_nodes(parent: &mut [usize], lhs: usize, rhs: usize) {
    let lhs_root = find_root(parent, lhs);
    let rhs_root = find_root(parent, rhs);
    if lhs_root != rhs_root {
        parent[rhs_root] = lhs_root;
    }
}

fn observation_pair_key(
    lhs: FeatureObservation,
    rhs: FeatureObservation,
) -> ((usize, usize), (usize, usize)) {
    let lhs_key = (lhs.frame_index, lhs.feature_index);
    let rhs_key = (rhs.frame_index, rhs.feature_index);
    if lhs_key <= rhs_key {
        (lhs_key, rhs_key)
    } else {
        (rhs_key, lhs_key)
    }
}

fn edge_score_between(
    edge_scores: &HashMap<((usize, usize), (usize, usize)), f32>,
    lhs: FeatureObservation,
    rhs: FeatureObservation,
) -> f32 {
    edge_scores
        .get(&observation_pair_key(lhs, rhs))
        .copied()
        .unwrap_or(0.0)
}

fn observation_support(
    observation: FeatureObservation,
    observations: &[FeatureObservation],
    edge_scores: &HashMap<((usize, usize), (usize, usize)), f32>,
) -> f32 {
    let mut support = 0.0;
    let mut count = 0.0;
    for candidate in observations {
        if *candidate == observation || candidate.frame_index == observation.frame_index {
            continue;
        }
        let edge = edge_score_between(edge_scores, observation, *candidate);
        if edge > 0.0 {
            support += edge;
            count += 1.0;
        }
    }
    if count <= 0.0 { 0.0 } else { support / count }
}

fn track_mean_edge_score(
    observations: &[FeatureObservation],
    edge_scores: &HashMap<((usize, usize), (usize, usize)), f32>,
) -> f32 {
    let mut total = 0.0;
    let mut count = 0.0;
    for lhs_index in 0..observations.len() {
        for rhs_index in lhs_index + 1..observations.len() {
            let edge = edge_score_between(
                edge_scores,
                observations[lhs_index],
                observations[rhs_index],
            );
            if edge > 0.0 {
                total += edge;
                count += 1.0;
            }
        }
    }
    if count <= 0.0 { 0.5 } else { total / count }
}

fn track_management_score(track: &FeatureTrack) -> f32 {
    let view_score = (track.observations.len() as f32 / 5.0).clamp(0.0, 1.0);
    let span = match (track.observations.first(), track.observations.last()) {
        (Some(first), Some(last)) => last.frame_index.saturating_sub(first.frame_index) as f32,
        _ => 0.0,
    };
    let span_score = (span / 4.0).clamp(0.0, 1.0);
    (track.mean_score * 0.58 + view_score * 0.27 + span_score * 0.15).clamp(0.0, 1.0)
}

fn split_component_into_tracks(
    mut observations: Vec<FeatureObservation>,
    edge_scores: &HashMap<((usize, usize), (usize, usize)), f32>,
) -> Vec<FeatureTrack> {
    observations.sort_by_key(|obs| (obs.frame_index, obs.feature_index));
    let mut remaining = observations;
    let mut tracks = Vec::new();

    while remaining.len() >= 2 {
        let snapshot = remaining.clone();
        remaining.sort_by(|lhs, rhs| {
            observation_support(*rhs, &snapshot, edge_scores)
                .total_cmp(&observation_support(*lhs, &snapshot, edge_scores))
                .then_with(|| lhs.frame_index.cmp(&rhs.frame_index))
                .then_with(|| lhs.feature_index.cmp(&rhs.feature_index))
        });
        let anchor = remaining.remove(0);
        let mut track = vec![anchor];

        loop {
            let mut best_candidate = None;
            let mut best_score = 0.0;
            for candidate in &remaining {
                if track
                    .iter()
                    .any(|obs| obs.frame_index == candidate.frame_index)
                {
                    continue;
                }

                let mut support_sum = 0.0;
                let mut support_count = 0.0;
                for member in &track {
                    let edge = edge_score_between(edge_scores, *candidate, *member);
                    if edge > 0.0 {
                        support_sum += edge;
                        support_count += 1.0;
                    }
                }
                if support_count <= 0.0 {
                    continue;
                }

                let local_support = support_sum / support_count;
                let global_support = observation_support(*candidate, &remaining, edge_scores);
                let candidate_score = local_support * 0.8 + global_support * 0.2;
                if candidate_score > best_score {
                    best_score = candidate_score;
                    best_candidate = Some(*candidate);
                }
            }

            if let Some(candidate) = best_candidate {
                if best_score < 0.68 && track.len() >= 2 {
                    break;
                }
                track.push(candidate);
                remaining.retain(|obs| *obs != candidate);
            } else {
                break;
            }
        }

        track.sort_by_key(|obs| (obs.frame_index, obs.feature_index));
        if track.len() >= 2 {
            let mean_score = track_mean_edge_score(&track, edge_scores);
            tracks.push(FeatureTrack {
                observations: track,
                mean_score,
            });
        }
    }

    tracks
}

fn descriptor_similarity(lhs: &Descriptor, rhs: &Descriptor) -> f32 {
    let mut dot = 0.0;
    for i in 0..lhs.values.len() {
        dot += lhs.values[i] * rhs.values[i];
    }
    ((dot).clamp(-1.0, 1.0) + 1.0) * 0.5
}

fn pair_confidence(pair: &FramePairMatch) -> f32 {
    let match_coverage = (pair.matches.len() as f32 / MAX_MATCHES_PER_PAIR as f32).clamp(0.0, 1.0);
    let base = (pair.mean_score * 0.55 + pair.inlier_ratio * 0.30 + match_coverage * 0.15)
        .clamp(0.05, 1.0);
    if pair.target_frame.saturating_sub(pair.source_frame) > MAX_MATCH_FRAME_DISTANCE {
        let consistency = loop_closure_consistency_score(
            pair.source_frame,
            pair.target_frame,
            pair.matches.len(),
            pair.mean_score,
            pair.inlier_ratio,
            pair.mean_motion,
        );
        (base * consistency.clamp(0.28, 1.0)).clamp(0.03, 0.82)
    } else {
        base
    }
}

fn loop_closure_consistency_score(
    source_frame: usize,
    target_frame: usize,
    match_count: usize,
    mean_score: f32,
    inlier_ratio: f32,
    mean_motion: [f32; 2],
) -> f32 {
    let frame_gap = target_frame.saturating_sub(source_frame).max(1) as f32;
    let match_score = (match_count as f32 / 10.0).clamp(0.0, 1.0);
    let appearance_score = ((mean_score - 0.72) / 0.22).clamp(0.0, 1.0);
    let inlier_score = ((inlier_ratio - 0.28) / 0.55).clamp(0.0, 1.0);
    let motion_norm = (mean_motion[0] * mean_motion[0] + mean_motion[1] * mean_motion[1]).sqrt();
    let expected_motion = 0.025 * frame_gap.sqrt();
    let motion_score = (1.0 - motion_norm / expected_motion.max(0.035)).clamp(0.0, 1.0);
    (appearance_score * 0.34 + inlier_score * 0.30 + match_score * 0.20 + motion_score * 0.16)
        .clamp(0.0, 1.0)
}

fn pair_constraint_delta(pair: &FramePairMatch) -> ([f32; 3], f32, f32) {
    let confidence = pair_confidence(pair);
    let frame_gap = (pair.target_frame - pair.source_frame).max(1) as f32;
    let delta = [
        pair.mean_motion[0] * 0.0025 * confidence * frame_gap,
        pair.mean_motion[1] * 0.0015 * confidence * frame_gap,
        frame_gap * (0.16 + (1.0 - pair.inlier_ratio.clamp(0.0, 1.0)) * 0.06),
    ];
    let yaw_delta = pair.mean_motion[0] * 0.0008 * frame_gap;
    (delta, yaw_delta, confidence)
}

fn estimate_pose_graph_metrics(
    frame_count: usize,
    pair_matches: &[FramePairMatch],
    camera_poses: &[CameraPose],
) -> PoseGraphMetrics {
    if pair_matches.is_empty() {
        return PoseGraphMetrics::default();
    }

    let mut covered_frames = HashSet::new();
    let mut sequential_edge_count = 0_usize;
    let mut loop_edge_count = 0_usize;
    let mut weak_loop_edge_count = 0_usize;
    let mut confidence_sum = 0.0_f32;
    let mut residual_sum = 0.0_f32;
    let mut max_constraint_residual = 0.0_f32;

    for pair in pair_matches {
        covered_frames.insert(pair.source_frame);
        covered_frames.insert(pair.target_frame);
        let frame_gap = pair.target_frame.saturating_sub(pair.source_frame);
        if frame_gap <= MAX_MATCH_FRAME_DISTANCE {
            sequential_edge_count += 1;
        } else {
            loop_edge_count += 1;
            if loop_closure_consistency_score(
                pair.source_frame,
                pair.target_frame,
                pair.matches.len(),
                pair.mean_score,
                pair.inlier_ratio,
                pair.mean_motion,
            ) < 0.38
            {
                weak_loop_edge_count += 1;
            }
        }

        let (expected_delta, expected_yaw_delta, confidence) = pair_constraint_delta(pair);
        confidence_sum += confidence;
        if let (Some(source), Some(target)) = (
            camera_poses.get(pair.source_frame),
            camera_poses.get(pair.target_frame),
        ) {
            let actual_delta = [
                target.translation[0] - source.translation[0],
                target.translation[1] - source.translation[1],
                target.translation[2] - source.translation[2],
            ];
            let translation_residual = distance3(actual_delta, expected_delta);
            let yaw_residual = (target.yaw_radians - source.yaw_radians - expected_yaw_delta).abs();
            let residual = (translation_residual + yaw_residual * 0.6).clamp(0.0, 1.0);
            residual_sum += residual;
            max_constraint_residual = max_constraint_residual.max(residual);
        }
    }

    let edge_count = pair_matches.len();
    let cycle_summary = estimate_pose_graph_cycle_summary(pair_matches);
    PoseGraphMetrics {
        edge_count,
        sequential_edge_count,
        loop_edge_count,
        weak_loop_edge_ratio: if loop_edge_count == 0 {
            0.0
        } else {
            weak_loop_edge_count as f32 / loop_edge_count as f32
        },
        cycle_count: cycle_summary.0,
        weak_cycle_ratio: cycle_summary.2,
        mean_cycle_residual: cycle_summary.1,
        mean_constraint_confidence: confidence_sum / edge_count as f32,
        mean_constraint_residual: residual_sum / edge_count as f32,
        max_constraint_residual,
        frame_coverage_ratio: if frame_count == 0 {
            0.0
        } else {
            covered_frames.len() as f32 / frame_count as f32
        },
    }
}

fn estimate_pose_graph_cycle_summary(pair_matches: &[FramePairMatch]) -> (usize, f32, f32) {
    let mut edge_lookup: HashMap<(usize, usize), ([f32; 3], f32)> = HashMap::new();
    let mut frame_ids = HashSet::new();
    for pair in pair_matches {
        let (delta, _, confidence) = pair_constraint_delta(pair);
        edge_lookup.insert((pair.source_frame, pair.target_frame), (delta, confidence));
        edge_lookup.insert(
            (pair.target_frame, pair.source_frame),
            ([-delta[0], -delta[1], -delta[2]], confidence),
        );
        frame_ids.insert(pair.source_frame);
        frame_ids.insert(pair.target_frame);
    }

    let mut frames = frame_ids.into_iter().collect::<Vec<_>>();
    frames.sort_unstable();
    let mut cycle_count = 0_usize;
    let mut residual_sum = 0.0_f32;
    let mut weak_cycle_count = 0_usize;

    for a_index in 0..frames.len() {
        for b_index in a_index + 1..frames.len() {
            for c_index in b_index + 1..frames.len() {
                let a = frames[a_index];
                let b = frames[b_index];
                let c = frames[c_index];
                let (Some((ab, ab_conf)), Some((bc, bc_conf)), Some((ca, ca_conf))) = (
                    edge_lookup.get(&(a, b)).copied(),
                    edge_lookup.get(&(b, c)).copied(),
                    edge_lookup.get(&(c, a)).copied(),
                ) else {
                    continue;
                };

                let closure = [
                    ab[0] + bc[0] + ca[0],
                    ab[1] + bc[1] + ca[1],
                    ab[2] + bc[2] + ca[2],
                ];
                let mean_confidence = (ab_conf + bc_conf + ca_conf) / 3.0;
                let residual = (distance3(closure, [0.0, 0.0, 0.0])
                    * (1.0 + (1.0 - mean_confidence).clamp(0.0, 1.0) * 0.35))
                    .clamp(0.0, 1.0);
                cycle_count += 1;
                residual_sum += residual;
                if residual > 0.12 || mean_confidence < 0.38 {
                    weak_cycle_count += 1;
                }
            }
        }
    }

    if cycle_count == 0 {
        (0, 0.0, 0.0)
    } else {
        (
            cycle_count,
            residual_sum / cycle_count as f32,
            weak_cycle_count as f32 / cycle_count as f32,
        )
    }
}

fn estimate_camera_poses(frames: &[FrameInfo], pair_matches: &[FramePairMatch]) -> Vec<CameraPose> {
    if frames.is_empty() {
        return Vec::new();
    }

    let mut poses = Vec::with_capacity(frames.len());
    for index in 0..frames.len() {
        poses.push(CameraPose {
            translation: [0.0, 0.0, index as f32 * 0.16],
            yaw_radians: 0.0,
        });
    }

    for _ in 0..6 {
        for pair in pair_matches {
            let source = poses[pair.source_frame];
            let target = poses[pair.target_frame];
            let (expected_delta, yaw_delta, confidence) = pair_constraint_delta(pair);
            let source_pred = [
                target.translation[0] - expected_delta[0],
                target.translation[1] - expected_delta[1],
                target.translation[2] - expected_delta[2],
            ];
            let target_pred = [
                source.translation[0] + expected_delta[0],
                source.translation[1] + expected_delta[1],
                source.translation[2] + expected_delta[2],
            ];
            let source_yaw_pred = target.yaw_radians - yaw_delta;
            let target_yaw_pred = source.yaw_radians + yaw_delta;
            let blend = (0.10 + confidence * 0.18).clamp(0.10, 0.28);

            if pair.source_frame != 0 {
                poses[pair.source_frame].translation[0] =
                    source.translation[0] * (1.0 - blend) + source_pred[0] * blend;
                poses[pair.source_frame].translation[1] =
                    source.translation[1] * (1.0 - blend) + source_pred[1] * blend;
                poses[pair.source_frame].translation[2] =
                    source.translation[2] * (1.0 - blend) + source_pred[2] * blend;
                poses[pair.source_frame].yaw_radians =
                    source.yaw_radians * (1.0 - blend) + source_yaw_pred * blend;
            }

            poses[pair.target_frame].translation[0] =
                target.translation[0] * (1.0 - blend) + target_pred[0] * blend;
            poses[pair.target_frame].translation[1] =
                target.translation[1] * (1.0 - blend) + target_pred[1] * blend;
            poses[pair.target_frame].translation[2] =
                target.translation[2] * (1.0 - blend) + target_pred[2] * blend;
            poses[pair.target_frame].yaw_radians =
                target.yaw_radians * (1.0 - blend) + target_yaw_pred * blend;
        }
    }

    while poses.len() < frames.len() {
        let last = *poses.last().unwrap();
        poses.push(CameraPose {
            translation: [
                last.translation[0],
                last.translation[1],
                last.translation[2] + 0.18,
            ],
            yaw_radians: last.yaw_radians,
        });
    }

    poses
}

fn refine_camera_poses(
    initial_poses: &[CameraPose],
    pair_matches: &[FramePairMatch],
) -> Vec<CameraPose> {
    if initial_poses.is_empty() {
        return Vec::new();
    }

    let mut refined = initial_poses.to_vec();
    if pair_matches.is_empty() {
        return refined;
    }

    for _ in 0..6 {
        let previous = refined.clone();
        let mut translation_accum = vec![[0.0_f32; 3]; refined.len()];
        let mut yaw_accum = vec![0.0_f32; refined.len()];
        let mut weight_accum = vec![0.0_f32; refined.len()];

        for pair in pair_matches {
            let (expected_delta, yaw_delta, confidence) = pair_constraint_delta(pair);
            let source_pose = previous[pair.source_frame];
            let target_pose = previous[pair.target_frame];
            let source_prediction = [
                target_pose.translation[0] - expected_delta[0],
                target_pose.translation[1] - expected_delta[1],
                target_pose.translation[2] - expected_delta[2],
            ];
            let target_prediction = [
                source_pose.translation[0] + expected_delta[0],
                source_pose.translation[1] + expected_delta[1],
                source_pose.translation[2] + expected_delta[2],
            ];

            for axis in 0..3 {
                translation_accum[pair.source_frame][axis] += source_prediction[axis] * confidence;
                translation_accum[pair.target_frame][axis] += target_prediction[axis] * confidence;
            }
            yaw_accum[pair.source_frame] += (target_pose.yaw_radians - yaw_delta) * confidence;
            yaw_accum[pair.target_frame] += (source_pose.yaw_radians + yaw_delta) * confidence;
            weight_accum[pair.source_frame] += confidence;
            weight_accum[pair.target_frame] += confidence;
        }

        for index in 1..refined.len() {
            if weight_accum[index] > 1e-6 {
                let inv = 1.0 / weight_accum[index];
                let predicted_translation = [
                    translation_accum[index][0] * inv,
                    translation_accum[index][1] * inv,
                    translation_accum[index][2] * inv,
                ];
                let predicted_yaw = yaw_accum[index] * inv;
                let blend = (0.22 + weight_accum[index].min(1.0) * 0.18).clamp(0.22, 0.40);
                for axis in 0..3 {
                    refined[index].translation[axis] = previous[index].translation[axis]
                        * (1.0 - blend)
                        + predicted_translation[axis] * blend;
                }
                refined[index].yaw_radians =
                    previous[index].yaw_radians * (1.0 - blend) + predicted_yaw * blend;
            }
        }

        for index in 1..refined.len() {
            let prev = refined[index - 1];
            let min_step = 0.08;
            let target_z = prev.translation[2] + 0.16;
            refined[index].translation[0] =
                refined[index].translation[0] * 0.82 + prev.translation[0] * 0.18;
            refined[index].translation[1] =
                refined[index].translation[1] * 0.82 + prev.translation[1] * 0.18;
            refined[index].translation[2] = refined[index].translation[2] * 0.72 + target_z * 0.28;
            if refined[index].translation[2] < prev.translation[2] + min_step {
                refined[index].translation[2] = prev.translation[2] + min_step;
            }
            refined[index].yaw_radians =
                refined[index].yaw_radians * 0.78 + prev.yaw_radians * 0.22;
        }
    }

    refined[0] = initial_poses[0];
    refined
}

fn motion_for_match(source: &FrameInfo, target: &FrameInfo, matched: &Match) -> [f32; 2] {
    let src = source.features[matched.source_feature].keypoint;
    let dst = target.features[matched.target_feature].keypoint;
    [
        (dst.x / target.width as f32) - (src.x / source.width as f32),
        (dst.y / target.height as f32) - (src.y / source.height as f32),
    ]
}

fn average_motion(source: &FrameInfo, target: &FrameInfo, matches: &[Match]) -> (f32, f32) {
    if matches.is_empty() {
        return (0.0, 0.0);
    }

    let mut dx = 0.0;
    let mut dy = 0.0;
    for matched in matches {
        let motion = motion_for_match(source, target, matched);
        dx += motion[0];
        dy += motion[1];
    }

    (dx / matches.len() as f32, dy / matches.len() as f32)
}

fn triangulate_sparse_points(
    frames: &[FrameInfo],
    feature_tracks: &[FeatureTrack],
    camera_poses: &[CameraPose],
) -> Vec<SparsePoint> {
    let mut points = Vec::new();
    for track in feature_tracks {
        let mut heuristic_position = [0.0_f32; 3];
        let mut response_sum = 0.0_f32;
        let mut min_depth = f32::INFINITY;
        let mut max_depth = f32::NEG_INFINITY;
        let mut observation_poses = Vec::with_capacity(track.observations.len());
        let mut rays = Vec::with_capacity(track.observations.len());

        for observation in &track.observations {
            let frame = &frames[observation.frame_index];
            let keypoint = frame.features[observation.feature_index].keypoint;
            let pose = camera_poses
                .get(observation.frame_index)
                .copied()
                .unwrap_or(CameraPose {
                    translation: [0.0, 0.0, 0.0],
                    yaw_radians: 0.0,
                });

            let x = (keypoint.x / frame.width as f32) - 0.5;
            let y = 0.5 - (keypoint.y / frame.height as f32);
            let depth = pose.translation[2] + keypoint.response * 0.18;

            heuristic_position[0] += x * 0.85 + pose.translation[0] * 0.35;
            heuristic_position[1] += y * 0.85 + pose.translation[1] * 0.35;
            heuristic_position[2] += depth;
            response_sum += keypoint.response;
            min_depth = min_depth.min(depth);
            max_depth = max_depth.max(depth);
            observation_poses.push(pose);
            rays.push(observation_ray(frame, observation.feature_index, pose));
        }

        let count = track.observations.len() as f32;
        let mean_response = response_sum / count.max(1.0);
        let depth_span = (max_depth - min_depth).abs();
        let heuristic_position = [
            heuristic_position[0] / count,
            heuristic_position[1] / count,
            heuristic_position[2] / count + depth_span * 0.08,
        ];
        let (triangulated_position, ray_error, baseline) =
            triangulate_rays_least_squares(&rays).unwrap_or((heuristic_position, 1.0, 0.0));
        let geometry_weight = ((baseline / 0.08).clamp(0.0, 1.0)
            * (1.0 - ray_error / 0.18).clamp(0.0, 1.0))
        .clamp(0.0, 0.82);
        let mean_position = [
            heuristic_position[0] * (1.0 - geometry_weight)
                + triangulated_position[0] * geometry_weight,
            heuristic_position[1] * (1.0 - geometry_weight)
                + triangulated_position[1] * geometry_weight,
            heuristic_position[2] * (1.0 - geometry_weight * 0.75)
                + triangulated_position[2] * (geometry_weight * 0.75),
        ];
        let image_reprojection_error =
            track_reprojection_error(track, frames, camera_poses, mean_position);
        let reprojection_error =
            (image_reprojection_error * 0.72 + ray_error.clamp(0.0, 1.0) * 0.28).clamp(0.0, 1.0);
        let track_quality = (track_quality_score(track, reprojection_error, depth_span) * 0.82
            + (1.0 - ray_error / 0.16).clamp(0.0, 1.0) * 0.18)
            .clamp(0.0, 1.0);
        let mut view_direction = [0.0_f32; 3];
        for pose in &observation_poses {
            let to_camera = [
                pose.translation[0] - mean_position[0],
                pose.translation[1] - mean_position[1],
                pose.translation[2] - mean_position[2],
            ];
            let to_camera = normalize3(to_camera);
            view_direction[0] += to_camera[0];
            view_direction[1] += to_camera[1];
            view_direction[2] += to_camera[2];
        }
        view_direction = normalize3(view_direction);

        points.push(SparsePoint {
            position: mean_position,
            confidence: ((track.mean_score * 0.58) + (mean_response * 0.22) + track_quality * 0.20)
                .clamp(0.05, 1.0),
            view_count: track.observations.len() as u32,
            color: track_color(track, frames),
            view_direction,
            depth_hint: mean_position[2],
            depth_tolerance: (0.03
                + depth_span * 0.55
                + reprojection_error * 0.08
                + ray_error * 0.10
                + (1.0 - track.mean_score) * 0.05)
                .clamp(0.03, 0.32),
            reprojection_error,
            track_quality,
        });
    }

    if points.is_empty() {
        points.push(SparsePoint {
            position: [0.0, 0.0, 0.0],
            confidence: 0.1,
            view_count: 1,
            color: [0.8, 0.8, 0.8],
            view_direction: [0.0, 0.0, 1.0],
            depth_hint: 0.0,
            depth_tolerance: 0.10,
            reprojection_error: 0.5,
            track_quality: 0.1,
        });
    }

    points
}

fn track_reprojection_error(
    track: &FeatureTrack,
    frames: &[FrameInfo],
    camera_poses: &[CameraPose],
    position: [f32; 3],
) -> f32 {
    if track.observations.is_empty() {
        return 1.0;
    }

    let mut error_sum = 0.0_f32;
    for observation in &track.observations {
        let frame = &frames[observation.frame_index];
        let keypoint = frame.features[observation.feature_index].keypoint;
        let pose = camera_poses
            .get(observation.frame_index)
            .copied()
            .unwrap_or(CameraPose {
                translation: [0.0, 0.0, 0.0],
                yaw_radians: 0.0,
            });
        let observed = [
            keypoint.x / frame.width.max(1) as f32 - 0.5,
            0.5 - keypoint.y / frame.height.max(1) as f32,
        ];
        let predicted = [
            (position[0] - pose.translation[0] * 0.35) / 0.85,
            (position[1] - pose.translation[1] * 0.35) / 0.85,
        ];
        let dx = observed[0] - predicted[0];
        let dy = observed[1] - predicted[1];
        let depth = pose.translation[2] + keypoint.response * 0.18;
        let dz = (position[2] - depth).abs();
        error_sum += (dx * dx + dy * dy).sqrt() + dz * 0.20;
    }

    (error_sum / track.observations.len().max(1) as f32).clamp(0.0, 1.0)
}

fn huber_weight(residual: f32, delta: f32) -> f32 {
    let residual = residual.abs();
    if residual <= delta || residual <= 1e-6 {
        1.0
    } else {
        (delta / residual).clamp(0.08, 1.0)
    }
}

fn refine_point_by_numeric_gradient(
    track: &FeatureTrack,
    frames: &[FrameInfo],
    camera_poses: &[CameraPose],
    position: [f32; 3],
    max_step: f32,
) -> ([f32; 3], f32) {
    let base_error = track_reprojection_error(track, frames, camera_poses, position);
    if !base_error.is_finite() || track.observations.len() < 2 {
        return (position, base_error);
    }

    let epsilon = 0.008_f32;
    let mut gradient = [0.0_f32; 3];
    for axis in 0..3 {
        let mut plus = position;
        let mut minus = position;
        plus[axis] += epsilon;
        minus[axis] -= epsilon;
        let plus_error = track_reprojection_error(track, frames, camera_poses, plus);
        let minus_error = track_reprojection_error(track, frames, camera_poses, minus);
        gradient[axis] = (plus_error - minus_error) / (2.0 * epsilon);
    }

    let gradient_len =
        (gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2]).sqrt();
    if gradient_len <= 1e-6 {
        return (position, base_error);
    }

    let direction = [
        -gradient[0] / gradient_len,
        -gradient[1] / gradient_len,
        -gradient[2] / gradient_len,
    ];
    let mut best_position = position;
    let mut best_error = base_error;
    for step_scale in [1.0_f32, 0.5, 0.25, 0.125] {
        let step = max_step * step_scale;
        let candidate = [
            position[0] + direction[0] * step,
            position[1] + direction[1] * step,
            position[2] + direction[2] * step * 0.75,
        ];
        let error = track_reprojection_error(track, frames, camera_poses, candidate);
        if error + 1e-5 < best_error {
            best_error = error;
            best_position = candidate;
        }
    }

    (best_position, best_error)
}

fn camera_reprojection_error(
    camera_index: usize,
    frames: &[FrameInfo],
    feature_tracks: &[FeatureTrack],
    sparse_points: &[SparsePoint],
    camera_poses: &[CameraPose],
) -> f32 {
    if camera_index >= camera_poses.len() {
        return 1.0;
    }

    let mut error_sum = 0.0_f32;
    let mut weight_sum = 0.0_f32;
    for (track, point) in feature_tracks.iter().zip(sparse_points.iter()) {
        for observation in &track.observations {
            if observation.frame_index != camera_index {
                continue;
            }
            let Some(frame) = frames.get(observation.frame_index) else {
                continue;
            };
            let Some(feature) = frame.features.get(observation.feature_index) else {
                continue;
            };
            let pose = camera_poses[camera_index];
            let observed_x = feature.keypoint.x / frame.width.max(1) as f32 - 0.5;
            let observed_y = 0.5 - feature.keypoint.y / frame.height.max(1) as f32;
            let predicted_x = (point.position[0] - pose.translation[0] * 0.35) / 0.85;
            let predicted_y = (point.position[1] - pose.translation[1] * 0.35) / 0.85;
            let depth = pose.translation[2] + feature.keypoint.response * 0.18;
            let residual =
                ((observed_x - predicted_x).powi(2) + (observed_y - predicted_y).powi(2)).sqrt()
                    + (point.position[2] - depth).abs() * 0.20;
            let weight = (track.mean_score * 0.65
                + point.track_quality * 0.20
                + feature.keypoint.response * 0.15)
                .clamp(0.05, 1.0)
                * huber_weight(residual, 0.10);
            error_sum += residual * weight;
            weight_sum += weight;
        }
    }

    if weight_sum <= 1e-6 {
        1.0
    } else {
        (error_sum / weight_sum).clamp(0.0, 1.0)
    }
}

fn refine_camera_pose_by_numeric_search(
    camera_index: usize,
    frames: &[FrameInfo],
    feature_tracks: &[FeatureTrack],
    sparse_points: &[SparsePoint],
    camera_poses: &mut [CameraPose],
    translation_step: f32,
    yaw_step: f32,
) -> f32 {
    if camera_index == 0 || camera_index >= camera_poses.len() {
        return 0.0;
    }

    let original_pose = camera_poses[camera_index];
    let mut best_pose = original_pose;
    let before_error = camera_reprojection_error(
        camera_index,
        frames,
        feature_tracks,
        sparse_points,
        camera_poses,
    );
    let mut best_error = before_error;

    let translation_candidates = [
        [translation_step, 0.0, 0.0],
        [-translation_step, 0.0, 0.0],
        [0.0, translation_step, 0.0],
        [0.0, -translation_step, 0.0],
        [0.0, 0.0, translation_step * 0.8],
        [0.0, 0.0, -translation_step * 0.8],
    ];
    for delta in translation_candidates {
        camera_poses[camera_index] = CameraPose {
            translation: [
                original_pose.translation[0] + delta[0],
                original_pose.translation[1] + delta[1],
                original_pose.translation[2] + delta[2],
            ],
            yaw_radians: original_pose.yaw_radians,
        };
        let error = camera_reprojection_error(
            camera_index,
            frames,
            feature_tracks,
            sparse_points,
            camera_poses,
        );
        if error + 1e-5 < best_error {
            best_error = error;
            best_pose = camera_poses[camera_index];
        }
    }

    for delta_yaw in [-yaw_step, yaw_step] {
        camera_poses[camera_index] = CameraPose {
            translation: best_pose.translation,
            yaw_radians: original_pose.yaw_radians + delta_yaw,
        };
        let error = camera_reprojection_error(
            camera_index,
            frames,
            feature_tracks,
            sparse_points,
            camera_poses,
        );
        if error + 1e-5 < best_error {
            best_error = error;
            best_pose = camera_poses[camera_index];
        }
    }

    camera_poses[camera_index] = best_pose;
    (before_error - best_error).max(0.0)
}

fn run_global_bundle_adjustment(
    mut camera_poses: Vec<CameraPose>,
    mut sparse_points: Vec<SparsePoint>,
    frames: &[FrameInfo],
    feature_tracks: &[FeatureTrack],
) -> (Vec<CameraPose>, Vec<SparsePoint>) {
    if camera_poses.len() < 2 || sparse_points.is_empty() || feature_tracks.is_empty() {
        return (camera_poses, sparse_points);
    }

    let pair_count = sparse_points.len().min(feature_tracks.len());
    for pass in 0..3 {
        let point_step = [0.030_f32, 0.020, 0.012][pass];
        for index in 0..pair_count {
            let track = &feature_tracks[index];
            if track.observations.len() < 2 {
                continue;
            }
            let before_position = sparse_points[index].position;
            let before_error =
                track_reprojection_error(track, frames, &camera_poses, before_position);
            let (candidate_position, candidate_error) = refine_point_by_numeric_gradient(
                track,
                frames,
                &camera_poses,
                before_position,
                point_step,
            );
            if candidate_error + 1e-4 < before_error {
                sparse_points[index].position = candidate_position;
                sparse_points[index].depth_hint = candidate_position[2];
                sparse_points[index].reprojection_error =
                    (sparse_points[index].reprojection_error * 0.45 + candidate_error * 0.55)
                        .clamp(0.0, 1.0);
                let quality = track_quality_score(
                    track,
                    candidate_error,
                    sparse_points[index].depth_tolerance,
                );
                sparse_points[index].track_quality =
                    (sparse_points[index].track_quality * 0.65 + quality * 0.35).clamp(0.0, 1.0);
            }
        }

        let translation_step = [0.010_f32, 0.006, 0.003][pass];
        let yaw_step = [0.005_f32, 0.003, 0.0015][pass];
        for camera_index in 1..camera_poses.len() {
            let _ = refine_camera_pose_by_numeric_search(
                camera_index,
                frames,
                feature_tracks,
                &sparse_points,
                &mut camera_poses,
                translation_step,
                yaw_step,
            );
            if camera_poses[camera_index].translation[2]
                < camera_poses[camera_index - 1].translation[2] + 0.08
            {
                camera_poses[camera_index].translation[2] =
                    camera_poses[camera_index - 1].translation[2] + 0.08;
            }
        }
    }

    (camera_poses, sparse_points)
}

#[derive(Debug, Clone, Copy)]
struct ObservationRay {
    origin: [f32; 3],
    direction: [f32; 3],
}

fn observation_ray(frame: &FrameInfo, feature_index: usize, pose: CameraPose) -> ObservationRay {
    let keypoint = frame.features[feature_index].keypoint;
    let x = keypoint.x / frame.width.max(1) as f32 - 0.5;
    let y = 0.5 - keypoint.y / frame.height.max(1) as f32;
    let focal = (0.85 + frame.average_aspect_ratio_hint() * 0.12).clamp(0.75, 1.15);
    let local = normalize3([x, y, focal]);
    let (sin_y, cos_y) = pose.yaw_radians.sin_cos();
    ObservationRay {
        origin: pose.translation,
        direction: normalize3([
            local[0] * cos_y + local[2] * sin_y,
            local[1],
            -local[0] * sin_y + local[2] * cos_y,
        ]),
    }
}

trait FrameAspectHint {
    fn average_aspect_ratio_hint(&self) -> f32;
}

impl FrameAspectHint for FrameInfo {
    fn average_aspect_ratio_hint(&self) -> f32 {
        self.width.max(1) as f32 / self.height.max(1) as f32
    }
}

fn triangulate_rays_least_squares(rays: &[ObservationRay]) -> Option<([f32; 3], f32, f32)> {
    if rays.len() < 2 {
        return None;
    }

    let mut ata = [[0.0_f32; 3]; 3];
    let mut atb = [0.0_f32; 3];
    let mut baseline = 0.0_f32;
    let mut baseline_count = 0.0_f32;

    for (index, ray) in rays.iter().enumerate() {
        let d = normalize3(ray.direction);
        let projector = [
            [1.0 - d[0] * d[0], -d[0] * d[1], -d[0] * d[2]],
            [-d[1] * d[0], 1.0 - d[1] * d[1], -d[1] * d[2]],
            [-d[2] * d[0], -d[2] * d[1], 1.0 - d[2] * d[2]],
        ];
        for row in 0..3 {
            for col in 0..3 {
                ata[row][col] += projector[row][col];
            }
            atb[row] += projector[row][0] * ray.origin[0]
                + projector[row][1] * ray.origin[1]
                + projector[row][2] * ray.origin[2];
        }

        for other in &rays[index + 1..] {
            baseline += distance3(ray.origin, other.origin);
            baseline_count += 1.0;
        }
    }

    let position = solve_3x3(ata, atb)?;
    let mut error = 0.0_f32;
    for ray in rays {
        error += point_to_ray_distance(position, *ray);
    }
    error /= rays.len() as f32;
    let mean_baseline = if baseline_count > 0.0 {
        baseline / baseline_count
    } else {
        0.0
    };
    Some((position, error, mean_baseline))
}

fn point_to_ray_distance(point: [f32; 3], ray: ObservationRay) -> f32 {
    let delta = [
        point[0] - ray.origin[0],
        point[1] - ray.origin[1],
        point[2] - ray.origin[2],
    ];
    let along = dot3(delta, ray.direction);
    let closest = [
        ray.origin[0] + ray.direction[0] * along,
        ray.origin[1] + ray.direction[1] * along,
        ray.origin[2] + ray.direction[2] * along,
    ];
    distance3(point, closest)
}

fn solve_3x3(mut a: [[f32; 3]; 3], mut b: [f32; 3]) -> Option<[f32; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut pivot_abs = a[col][col].abs();
        for row in col + 1..3 {
            let candidate = a[row][col].abs();
            if candidate > pivot_abs {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if pivot_abs < 1e-7 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }

        let inv_pivot = 1.0 / a[col][col];
        for c in col..3 {
            a[col][c] *= inv_pivot;
        }
        b[col] *= inv_pivot;

        for row in 0..3 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for c in col..3 {
                a[row][c] -= factor * a[col][c];
            }
            b[row] -= factor * b[col];
        }
    }
    Some(b)
}

fn distance3(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    let dx = lhs[0] - rhs[0];
    let dy = lhs[1] - rhs[1];
    let dz = lhs[2] - rhs[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn color_distance3(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    let dr = lhs[0] - rhs[0];
    let dg = lhs[1] - rhs[1];
    let db = lhs[2] - rhs[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

fn dot3(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

fn track_quality_score(track: &FeatureTrack, reprojection_error: f32, depth_span: f32) -> f32 {
    let view_score = (track.observations.len() as f32 / 4.0).clamp(0.0, 1.0);
    let reprojection_score = (1.0 - reprojection_error / 0.22).clamp(0.0, 1.0);
    let depth_score = (1.0 - depth_span / 0.45).clamp(0.0, 1.0);
    let managed_score = track_management_score(track);
    (track.mean_score * 0.36
        + view_score * 0.20
        + reprojection_score * 0.28
        + depth_score * 0.08
        + managed_score * 0.08)
        .clamp(0.0, 1.0)
}

fn refined_track_quality_hint(track: &FeatureTrack) -> f32 {
    let view_score = (track.observations.len() as f32 / 4.0).clamp(0.15, 1.0);
    (track.mean_score * 0.60 + view_score * 0.25 + track_management_score(track) * 0.15)
        .clamp(0.0, 1.0)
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

fn estimate_pose_stability(camera_poses: &[CameraPose]) -> f32 {
    if camera_poses.len() < 2 {
        return 1.0;
    }

    let mut smoothness_sum = 0.0;
    let mut count = 0.0;
    for window in camera_poses.windows(2) {
        let dx = (window[1].translation[0] - window[0].translation[0]).abs();
        let dy = (window[1].translation[1] - window[0].translation[1]).abs();
        let dz = (window[1].translation[2] - window[0].translation[2]).abs();
        let motion = (dx + dy + dz).clamp(0.0, 1.0);
        smoothness_sum += 1.0 - motion.min(1.0);
        count += 1.0;
    }
    (smoothness_sum / count).clamp(0.0, 1.0)
}

fn summarize_sparse_ba_metrics(points: &[SparsePoint]) -> BundleAdjustmentMetrics {
    if points.is_empty() {
        return BundleAdjustmentMetrics::default();
    }

    let inv = 1.0 / points.len() as f32;
    BundleAdjustmentMetrics {
        before_mean_reprojection_error: points
            .iter()
            .map(|point| point.reprojection_error)
            .sum::<f32>()
            * inv,
        before_mean_track_quality: points.iter().map(|point| point.track_quality).sum::<f32>()
            * inv,
        before_mean_depth_tolerance: points
            .iter()
            .map(|point| point.depth_tolerance)
            .sum::<f32>()
            * inv,
        point_count_before: points.len(),
        ..Default::default()
    }
}

fn finalize_ba_metrics(
    before: BundleAdjustmentMetrics,
    after_points: &[SparsePoint],
) -> BundleAdjustmentMetrics {
    if after_points.is_empty() {
        return BundleAdjustmentMetrics {
            point_count_after: 0,
            ..before
        };
    }

    let inv = 1.0 / after_points.len() as f32;
    let after_mean_reprojection_error = after_points
        .iter()
        .map(|point| point.reprojection_error)
        .sum::<f32>()
        * inv;
    let after_mean_track_quality = after_points
        .iter()
        .map(|point| point.track_quality)
        .sum::<f32>()
        * inv;
    let after_mean_depth_tolerance = after_points
        .iter()
        .map(|point| point.depth_tolerance)
        .sum::<f32>()
        * inv;

    BundleAdjustmentMetrics {
        after_mean_reprojection_error,
        after_mean_track_quality,
        after_mean_depth_tolerance,
        point_count_after: after_points.len(),
        reprojection_improvement: before.before_mean_reprojection_error
            - after_mean_reprojection_error,
        track_quality_improvement: after_mean_track_quality - before.before_mean_track_quality,
        ..before
    }
}

fn jointly_refine_geometry(
    mut camera_poses: Vec<CameraPose>,
    mut sparse_points: Vec<SparsePoint>,
    frames: &[FrameInfo],
    feature_tracks: &[FeatureTrack],
    track_consistency: f32,
    pose_stability: f32,
) -> (Vec<CameraPose>, Vec<SparsePoint>) {
    if camera_poses.is_empty() || sparse_points.is_empty() {
        return (camera_poses, sparse_points);
    }

    let track_influence = (track_consistency * 0.12).clamp(0.0, 0.12);
    let pose_influence = (pose_stability * 0.10).clamp(0.0, 0.10);

    for _ in 0..2 {
        for index in 1..camera_poses.len() {
            let prev = camera_poses[index - 1];
            let current = camera_poses[index];
            camera_poses[index].translation[0] = current.translation[0]
                * (0.91 - track_influence * 0.10)
                + prev.translation[0] * (0.09 + track_influence * 0.10);
            camera_poses[index].translation[1] = current.translation[1]
                * (0.91 - track_influence * 0.10)
                + prev.translation[1] * (0.09 + track_influence * 0.10);
            camera_poses[index].translation[2] = current.translation[2]
                * (0.88 - pose_influence * 0.10)
                + (prev.translation[2] + 0.16) * (0.12 + pose_influence * 0.10);
            camera_poses[index].yaw_radians = current.yaw_radians * 0.90 + prev.yaw_radians * 0.10;
        }
    }

    let pair_count = sparse_points.len().min(feature_tracks.len());
    for _ in 0..2 {
        let mut camera_adjustment = vec![[0.0_f32; 3]; camera_poses.len()];
        let mut yaw_adjustment = vec![0.0_f32; camera_poses.len()];
        let mut camera_weight = vec![0.0_f32; camera_poses.len()];

        for index in 0..pair_count {
            let track = &feature_tracks[index];
            let point = &mut sparse_points[index];
            let mut reprojection_center = [0.0_f32; 3];
            let mut reprojection_weight = 0.0_f32;
            let mut response_sum = 0.0_f32;
            let mut min_depth = f32::INFINITY;
            let mut max_depth = f32::NEG_INFINITY;
            let mut view_direction = [0.0_f32; 3];
            let mut error_sum = 0.0_f32;
            let mut error_weight = 0.0_f32;
            let mut rays = Vec::with_capacity(track.observations.len());

            for observation in &track.observations {
                let frame = &frames[observation.frame_index];
                let feature = &frame.features[observation.feature_index];
                let pose = camera_poses[observation.frame_index];
                let x = (feature.keypoint.x / frame.width as f32) - 0.5;
                let y = 0.5 - (feature.keypoint.y / frame.height as f32);
                let depth = pose.translation[2] + feature.keypoint.response * 0.18;
                let sample = [
                    x * 0.85 + pose.translation[0] * 0.35,
                    y * 0.85 + pose.translation[1] * 0.35,
                    depth,
                ];
                let weight =
                    (track.mean_score * 0.7 + feature.keypoint.response * 0.3).clamp(0.05, 1.0);
                let predicted_x = (point.position[0] - pose.translation[0] * 0.35) / 0.85;
                let predicted_y = (point.position[1] - pose.translation[1] * 0.35) / 0.85;
                let residual_x = x - predicted_x;
                let residual_y = y - predicted_y;
                let residual_z = point.position[2] - depth;
                let residual_norm = (residual_x * residual_x + residual_y * residual_y).sqrt()
                    + residual_z.abs() * 0.25;
                let robust_weight = huber_weight(residual_norm, 0.09);
                let effective_weight = weight * robust_weight;
                reprojection_center[0] += sample[0] * effective_weight;
                reprojection_center[1] += sample[1] * effective_weight;
                reprojection_center[2] += sample[2] * effective_weight;
                reprojection_weight += effective_weight;
                response_sum += feature.keypoint.response;
                min_depth = min_depth.min(depth);
                max_depth = max_depth.max(depth);
                rays.push(observation_ray(frame, observation.feature_index, pose));

                let to_camera = [
                    pose.translation[0] - point.position[0],
                    pose.translation[1] - point.position[1],
                    pose.translation[2] - point.position[2],
                ];
                let to_camera = normalize3(to_camera);
                view_direction[0] += to_camera[0] * effective_weight;
                view_direction[1] += to_camera[1] * effective_weight;
                view_direction[2] += to_camera[2] * effective_weight;
                error_sum += residual_norm * effective_weight;
                error_weight += effective_weight;

                if observation.frame_index != 0 {
                    camera_adjustment[observation.frame_index][0] +=
                        residual_x * 0.035 * effective_weight;
                    camera_adjustment[observation.frame_index][1] +=
                        residual_y * 0.035 * effective_weight;
                    camera_adjustment[observation.frame_index][2] -=
                        residual_z * 0.045 * effective_weight;
                    let depth_from_camera =
                        (point.position[2] - pose.translation[2]).abs().max(0.18);
                    yaw_adjustment[observation.frame_index] += (residual_x / depth_from_camera)
                        .clamp(-0.35, 0.35)
                        * 0.018
                        * effective_weight;
                    camera_weight[observation.frame_index] += effective_weight;
                }
            }

            if reprojection_weight > 1e-6 {
                let inv = 1.0 / reprojection_weight;
                let reprojection_center = [
                    reprojection_center[0] * inv,
                    reprojection_center[1] * inv,
                    reprojection_center[2] * inv,
                ];
                let mean_response = response_sum / track.observations.len().max(1) as f32;
                let reprojection_error = (error_sum / error_weight.max(1e-6)).clamp(0.0, 1.0);
                let (target_center, ray_error, baseline) = triangulate_rays_least_squares(&rays)
                    .unwrap_or((reprojection_center, 1.0, 0.0));
                let ray_blend = ((baseline / 0.10).clamp(0.0, 1.0)
                    * (1.0 - ray_error / 0.18).clamp(0.0, 1.0)
                    * refined_track_quality_hint(track))
                .clamp(0.0, 0.48);
                let reprojection_center = [
                    reprojection_center[0] * (1.0 - ray_blend) + target_center[0] * ray_blend,
                    reprojection_center[1] * (1.0 - ray_blend) + target_center[1] * ray_blend,
                    reprojection_center[2] * (1.0 - ray_blend * 0.75)
                        + target_center[2] * (ray_blend * 0.75),
                ];
                let combined_error =
                    (reprojection_error * 0.76 + ray_error.clamp(0.0, 1.0) * 0.24).clamp(0.0, 1.0);
                let refined_track_quality =
                    track_quality_score(track, combined_error, (max_depth - min_depth).abs());
                let blend =
                    (0.10 + refined_track_quality * 0.14 + track_influence * 0.3).clamp(0.08, 0.28);
                let previous_position = point.position;
                let candidate_position = [
                    point.position[0] * (1.0 - blend) + reprojection_center[0] * blend,
                    point.position[1] * (1.0 - blend) + reprojection_center[1] * blend,
                    point.position[2] * (1.0 - blend * 0.9)
                        + reprojection_center[2] * (blend * 0.9),
                ];
                let previous_error =
                    track_reprojection_error(track, frames, &camera_poses, previous_position);
                let (gradient_position, gradient_error) = refine_point_by_numeric_gradient(
                    track,
                    frames,
                    &camera_poses,
                    candidate_position,
                    (0.025 + refined_track_quality * 0.025).clamp(0.018, 0.050),
                );
                let raw_candidate_error =
                    track_reprojection_error(track, frames, &camera_poses, candidate_position);
                let (candidate_position, candidate_error) =
                    if gradient_error <= raw_candidate_error + 1e-5 {
                        (gradient_position, gradient_error)
                    } else {
                        (candidate_position, raw_candidate_error)
                    };
                let accepted_position = if candidate_error <= previous_error + 0.015 {
                    candidate_position
                } else {
                    [
                        previous_position[0] * 0.82 + candidate_position[0] * 0.18,
                        previous_position[1] * 0.82 + candidate_position[1] * 0.18,
                        previous_position[2] * 0.86 + candidate_position[2] * 0.14,
                    ]
                };
                let accepted_error =
                    track_reprojection_error(track, frames, &camera_poses, accepted_position);
                point.position = accepted_position;
                point.confidence = (point.confidence * 0.72
                    + refined_track_quality * 0.18
                    + (1.0 - accepted_error) * 0.10)
                    .clamp(0.05, 1.0);
                point.view_count = track.observations.len() as u32;
                point.view_direction = normalize3(view_direction);
                point.depth_hint = point.position[2];
                let accepted_combined_error =
                    (accepted_error * 0.76 + ray_error.clamp(0.0, 1.0) * 0.24).clamp(0.0, 1.0);
                point.reprojection_error = (point.reprojection_error * 0.45
                    + accepted_combined_error * 0.55)
                    .clamp(0.0, 1.0);
                point.track_quality =
                    (point.track_quality * 0.45 + refined_track_quality * 0.55).clamp(0.0, 1.0);
                point.depth_tolerance = (0.03
                    + (max_depth - min_depth).abs() * 0.55
                    + combined_error * 0.04
                    + ray_error * 0.04
                    + (1.0 - mean_response) * 0.02)
                    .clamp(0.03, 0.35);
            }
        }

        for index in 1..camera_poses.len() {
            if camera_weight[index] > 1e-6 {
                let inv = 1.0 / camera_weight[index];
                camera_poses[index].translation[0] += camera_adjustment[index][0] * inv;
                camera_poses[index].translation[1] += camera_adjustment[index][1] * inv;
                camera_poses[index].translation[2] += camera_adjustment[index][2] * inv;
                camera_poses[index].yaw_radians +=
                    (yaw_adjustment[index] * inv).clamp(-0.018, 0.018);
            }
            let _ = refine_camera_pose_by_numeric_search(
                index,
                frames,
                feature_tracks,
                &sparse_points,
                &mut camera_poses,
                0.012,
                0.006,
            );
            if camera_poses[index].translation[2] < camera_poses[index - 1].translation[2] + 0.08 {
                camera_poses[index].translation[2] = camera_poses[index - 1].translation[2] + 0.08;
            }
        }
    }

    let centroid = {
        let mut center = [0.0_f32; 3];
        for point in &sparse_points {
            center[0] += point.position[0];
            center[1] += point.position[1];
            center[2] += point.position[2];
        }
        let inv = 1.0 / sparse_points.len() as f32;
        [center[0] * inv, center[1] * inv, center[2] * inv]
    };

    let avg_track_len = if feature_tracks.is_empty() {
        2.0
    } else {
        feature_tracks
            .iter()
            .map(|track| track.observations.len() as f32)
            .sum::<f32>()
            / feature_tracks.len() as f32
    };

    for point in &mut sparse_points {
        let stability_boost =
            ((point.view_count as f32 / avg_track_len.max(1.0)) * 0.08).clamp(0.0, 0.08);
        point.position[0] =
            point.position[0] * (0.86 + stability_boost) + centroid[0] * (0.14 - stability_boost);
        point.position[1] =
            point.position[1] * (0.86 + stability_boost) + centroid[1] * (0.14 - stability_boost);
        point.position[2] = point.position[2] * (0.90 + stability_boost * 0.5)
            + centroid[2] * (0.10 - stability_boost * 0.5);
        point.confidence = (point.confidence * 0.8 + track_consistency * 0.2).clamp(0.05, 1.0);
        point.view_direction = normalize3(point.view_direction);
        point.depth_hint = point.depth_hint * (0.90 + stability_boost * 0.5)
            + centroid[2] * (0.10 - stability_boost * 0.5);
        point.depth_tolerance = (point.depth_tolerance * (1.04 - pose_stability * 0.04)
            + (1.0 - track_consistency) * 0.01)
            .clamp(0.03, 0.35);
    }

    (camera_poses, sparse_points)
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

fn estimate_dense_depth_samples(
    frames: &[FrameInfo],
    feature_tracks: &[FeatureTrack],
    camera_poses: &[CameraPose],
    sparse_points: &[SparsePoint],
) -> Vec<DenseDepthSample> {
    if frames.is_empty()
        || camera_poses.is_empty()
        || feature_tracks.is_empty()
        || sparse_points.is_empty()
    {
        return Vec::new();
    }

    let pair_count = feature_tracks.len().min(sparse_points.len());
    let mut samples = Vec::new();
    let mut occupied_bins: HashSet<(usize, u32, u32)> = HashSet::new();
    let mut frame_anchors = vec![Vec::new(); frames.len()];

    for index in 0..pair_count {
        let track = &feature_tracks[index];
        let point = sparse_points[index];
        for observation in &track.observations {
            let frame = &frames[observation.frame_index];
            let feature = &frame.features[observation.feature_index];
            let pose = camera_poses[observation.frame_index];
            let uv = [
                (feature.keypoint.x / frame.width.max(1) as f32).clamp(0.0, 1.0),
                (feature.keypoint.y / frame.height.max(1) as f32).clamp(0.0, 1.0),
            ];
            let depth = (point.position[2] - pose.translation[2]).max(0.01);
            let confidence = (track.mean_score * 0.55
                + point.confidence * 0.20
                + point.track_quality * 0.10
                + feature.keypoint.response * 0.15)
                .clamp(0.05, 1.0);
            let bin = (
                observation.frame_index,
                (uv[0] * 24.0).floor() as u32,
                (uv[1] * 24.0).floor() as u32,
            );
            insert_dense_depth_sample(
                &mut samples,
                &mut frame_anchors,
                &mut occupied_bins,
                bin,
                DenseDepthSample {
                    frame_index: observation.frame_index,
                    uv,
                    depth,
                    confidence,
                    color: feature.color,
                    track_index: Some(index),
                    propagated_support_ratio: 0.0,
                },
            );

            let track_density = track_management_score(track).max(point.track_quality);
            maybe_insert_projected_dense_anchor(
                &mut samples,
                &mut frame_anchors,
                &mut occupied_bins,
                observation.frame_index,
                uv,
                point,
                pose,
                confidence,
                feature.color,
                Some(index),
            );
            let spread = (0.018 + (1.0 - feature.keypoint.response) * 0.018).clamp(0.018, 0.045);
            let neighbor_offsets: &[[f32; 2]] = if track_density > 0.72 {
                &[
                    [-spread, 0.0],
                    [spread, 0.0],
                    [0.0, -spread],
                    [0.0, spread],
                    [-spread * 0.72, -spread * 0.72],
                    [spread * 0.72, -spread * 0.72],
                    [-spread * 0.72, spread * 0.72],
                    [spread * 0.72, spread * 0.72],
                ]
            } else {
                &[[-spread, 0.0], [spread, 0.0], [0.0, -spread], [0.0, spread]]
            };
            for offset in neighbor_offsets {
                let neighbor_uv = [
                    (uv[0] + offset[0]).clamp(0.0, 1.0),
                    (uv[1] + offset[1]).clamp(0.0, 1.0),
                ];
                let neighbor_bin = (
                    observation.frame_index,
                    (neighbor_uv[0] * 24.0).floor() as u32,
                    (neighbor_uv[1] * 24.0).floor() as u32,
                );
                insert_dense_depth_sample(
                    &mut samples,
                    &mut frame_anchors,
                    &mut occupied_bins,
                    neighbor_bin,
                    DenseDepthSample {
                        frame_index: observation.frame_index,
                        uv: neighbor_uv,
                        depth: depth * (0.995 + offset[0].abs() * 0.12 + offset[1].abs() * 0.12),
                        confidence: (confidence * (0.76 + track_density * 0.10)).clamp(0.05, 1.0),
                        color: [
                            feature.color[0] * 0.9 + frame.average_color[0] * 0.1,
                            feature.color[1] * 0.9 + frame.average_color[1] * 0.1,
                            feature.color[2] * 0.9 + frame.average_color[2] * 0.1,
                        ],
                        track_index: Some(index),
                        propagated_support_ratio: 0.0,
                    },
                );
            }
        }
    }

    interpolate_dense_depth_anchors(&frame_anchors, &mut samples, &mut occupied_bins);
    samples
}

fn maybe_insert_projected_dense_anchor(
    samples: &mut Vec<DenseDepthSample>,
    frame_anchors: &mut [Vec<DenseDepthSample>],
    occupied_bins: &mut HashSet<(usize, u32, u32)>,
    frame_index: usize,
    observed_uv: [f32; 2],
    point: SparsePoint,
    pose: CameraPose,
    confidence: f32,
    feature_color: [f32; 3],
    track_index: Option<usize>,
) {
    if point.track_quality < 0.82 || point.confidence < 0.68 || point.reprojection_error > 0.10 {
        return;
    }
    let Some(projected_uv) = project_sparse_point_to_dense_uv(point.position, pose) else {
        return;
    };
    let du = projected_uv[0] - observed_uv[0];
    let dv = projected_uv[1] - observed_uv[1];
    let reprojection_gap = (du * du + dv * dv).sqrt();
    if reprojection_gap > 0.035 {
        return;
    }

    let depth = (point.position[2] - pose.translation[2]).max(0.01);
    let bin = (
        frame_index,
        (projected_uv[0] * 24.0).floor() as u32,
        (projected_uv[1] * 24.0).floor() as u32,
    );
    insert_dense_depth_sample(
        samples,
        frame_anchors,
        occupied_bins,
        bin,
        DenseDepthSample {
            frame_index,
            uv: projected_uv,
            depth,
            confidence: (confidence * 0.58).clamp(0.05, 1.0),
            color: [
                feature_color[0] * 0.9 + point.color[0] * 0.1,
                feature_color[1] * 0.9 + point.color[1] * 0.1,
                feature_color[2] * 0.9 + point.color[2] * 0.1,
            ],
            track_index,
            propagated_support_ratio: 0.0,
        },
    );
}

fn project_sparse_point_to_dense_uv(position: [f32; 3], pose: CameraPose) -> Option<[f32; 2]> {
    let uv = [
        (position[0] - pose.translation[0] * 0.35) / 0.85 + 0.5,
        0.5 - (position[1] - pose.translation[1] * 0.35) / 0.85,
    ];
    if uv[0].is_finite()
        && uv[1].is_finite()
        && (0.02..=0.98).contains(&uv[0])
        && (0.02..=0.98).contains(&uv[1])
    {
        Some(uv)
    } else {
        None
    }
}

fn insert_dense_depth_sample(
    samples: &mut Vec<DenseDepthSample>,
    frame_anchors: &mut [Vec<DenseDepthSample>],
    occupied_bins: &mut HashSet<(usize, u32, u32)>,
    bin: (usize, u32, u32),
    sample: DenseDepthSample,
) {
    if occupied_bins.insert(bin) {
        if let Some(anchors) = frame_anchors.get_mut(sample.frame_index) {
            anchors.push(sample);
        }
        samples.push(sample);
    }
}

fn interpolate_dense_depth_anchors(
    frame_anchors: &[Vec<DenseDepthSample>],
    samples: &mut Vec<DenseDepthSample>,
    occupied_bins: &mut HashSet<(usize, u32, u32)>,
) {
    for anchors in frame_anchors {
        let usable = anchors.len().min(72);
        for lhs_index in 0..usable {
            for rhs_index in lhs_index + 1..usable {
                let lhs = anchors[lhs_index];
                let rhs = anchors[rhs_index];
                if lhs.frame_index != rhs.frame_index {
                    continue;
                }

                let du = rhs.uv[0] - lhs.uv[0];
                let dv = rhs.uv[1] - lhs.uv[1];
                let distance = (du * du + dv * dv).sqrt();
                if !(0.035..=0.22).contains(&distance) {
                    continue;
                }

                let depth_gap = (lhs.depth - rhs.depth).abs();
                let smoothness = (1.0 - depth_gap / 0.32).clamp(0.0, 1.0);
                if smoothness < 0.18 {
                    continue;
                }

                for mix in [0.5_f32, 0.33, 0.67] {
                    let uv = [
                        lhs.uv[0] * (1.0 - mix) + rhs.uv[0] * mix,
                        lhs.uv[1] * (1.0 - mix) + rhs.uv[1] * mix,
                    ];
                    let bin = (
                        lhs.frame_index,
                        (uv[0] * 24.0).floor() as u32,
                        (uv[1] * 24.0).floor() as u32,
                    );
                    if occupied_bins.insert(bin) {
                        let confidence =
                            lhs.confidence.min(rhs.confidence) * (0.58 + smoothness * 0.24);
                        samples.push(DenseDepthSample {
                            frame_index: lhs.frame_index,
                            uv,
                            depth: lhs.depth * (1.0 - mix) + rhs.depth * mix,
                            confidence: confidence.clamp(0.05, 1.0),
                            color: [
                                lhs.color[0] * (1.0 - mix) + rhs.color[0] * mix,
                                lhs.color[1] * (1.0 - mix) + rhs.color[1] * mix,
                                lhs.color[2] * (1.0 - mix) + rhs.color[2] * mix,
                            ],
                            track_index: if lhs.track_index == rhs.track_index {
                                lhs.track_index
                            } else {
                                None
                            },
                            propagated_support_ratio: ((lhs.propagated_support_ratio
                                + rhs.propagated_support_ratio)
                                * 0.5)
                                .clamp(0.0, 1.0),
                        });
                    }
                }
            }
        }
    }
}

const DENSE_DEPTH_GRID_SIZE: u32 = 16;

fn build_dense_depth_grid(
    frames: &[FrameInfo],
    samples: &[DenseDepthSample],
    camera_poses: &[CameraPose],
) -> Vec<DenseDepthCell> {
    if frames.is_empty() || samples.is_empty() {
        return Vec::new();
    }

    let cell_count = (frames.len() as u32 * DENSE_DEPTH_GRID_SIZE * DENSE_DEPTH_GRID_SIZE) as usize;
    let mut depth_sum = vec![0.0_f32; cell_count];
    let mut depth_sq_sum = vec![0.0_f32; cell_count];
    let mut color_sum = vec![[0.0_f32; 3]; cell_count];
    let mut weight_sum = vec![0.0_f32; cell_count];
    let mut observed_weight_sum = vec![0.0_f32; cell_count];
    let mut propagated_weight_sum = vec![0.0_f32; cell_count];

    for sample in samples {
        if sample.frame_index >= frames.len() {
            continue;
        }
        let x = (sample.uv[0] * DENSE_DEPTH_GRID_SIZE as f32)
            .floor()
            .clamp(0.0, (DENSE_DEPTH_GRID_SIZE - 1) as f32) as u32;
        let y = (sample.uv[1] * DENSE_DEPTH_GRID_SIZE as f32)
            .floor()
            .clamp(0.0, (DENSE_DEPTH_GRID_SIZE - 1) as f32) as u32;
        let index = dense_depth_cell_index(sample.frame_index, x, y);
        let weight = sample.confidence.clamp(0.05, 1.0);
        depth_sum[index] += sample.depth * weight;
        depth_sq_sum[index] += sample.depth * sample.depth * weight;
        color_sum[index][0] += sample.color[0] * weight;
        color_sum[index][1] += sample.color[1] * weight;
        color_sum[index][2] += sample.color[2] * weight;
        weight_sum[index] += weight;
        observed_weight_sum[index] += weight;
    }

    propagate_track_projected_depth_cells(
        samples,
        camera_poses,
        &mut depth_sum,
        &mut depth_sq_sum,
        &mut color_sum,
        &mut weight_sum,
        &mut propagated_weight_sum,
    );

    for _ in 0..2 {
        let previous_depth = depth_sum.clone();
        let previous_depth_sq = depth_sq_sum.clone();
        let previous_color = color_sum.clone();
        let previous_weight = weight_sum.clone();
        for frame_index in 0..frames.len() {
            for y in 0..DENSE_DEPTH_GRID_SIZE {
                for x in 0..DENSE_DEPTH_GRID_SIZE {
                    let index = dense_depth_cell_index(frame_index, x, y);
                    if previous_weight[index] > 0.0 {
                        continue;
                    }

                    let mut fill_depth = 0.0_f32;
                    let mut fill_depth_sq = 0.0_f32;
                    let mut fill_color = [0.0_f32; 3];
                    let mut fill_weight = 0.0_f32;
                    for oy in -1_i32..=1 {
                        for ox in -1_i32..=1 {
                            if ox == 0 && oy == 0 {
                                continue;
                            }
                            let nx = x as i32 + ox;
                            let ny = y as i32 + oy;
                            if nx < 0
                                || ny < 0
                                || nx >= DENSE_DEPTH_GRID_SIZE as i32
                                || ny >= DENSE_DEPTH_GRID_SIZE as i32
                            {
                                continue;
                            }
                            let neighbor_index =
                                dense_depth_cell_index(frame_index, nx as u32, ny as u32);
                            let neighbor_weight = previous_weight[neighbor_index];
                            if neighbor_weight <= 0.0 {
                                continue;
                            }
                            let distance = ((ox * ox + oy * oy) as f32).sqrt().max(1.0);
                            let weight = neighbor_weight * 0.62 / distance;
                            fill_depth += previous_depth[neighbor_index] * weight;
                            fill_depth_sq += previous_depth_sq[neighbor_index] * weight;
                            fill_color[0] += previous_color[neighbor_index][0] * weight;
                            fill_color[1] += previous_color[neighbor_index][1] * weight;
                            fill_color[2] += previous_color[neighbor_index][2] * weight;
                            fill_weight += weight;
                        }
                    }

                    if fill_weight > 1e-6 {
                        let depth = fill_depth / fill_weight;
                        let depth_sq = fill_depth_sq / fill_weight;
                        let color = [
                            fill_color[0] / fill_weight,
                            fill_color[1] / fill_weight,
                            fill_color[2] / fill_weight,
                        ];
                        let weight = fill_weight.min(0.55);
                        depth_sum[index] = depth * weight;
                        depth_sq_sum[index] = depth_sq * weight;
                        color_sum[index] =
                            [color[0] * weight, color[1] * weight, color[2] * weight];
                        weight_sum[index] = weight;
                    }
                }
            }
        }
    }

    let mut cells = Vec::new();
    for frame_index in 0..frames.len() {
        for y in 0..DENSE_DEPTH_GRID_SIZE {
            for x in 0..DENSE_DEPTH_GRID_SIZE {
                let index = dense_depth_cell_index(frame_index, x, y);
                let weight = weight_sum[index];
                if weight <= 1e-6 {
                    continue;
                }
                let depth = depth_sum[index] / weight;
                let depth_variance = (depth_sq_sum[index] / weight - depth * depth).max(0.0);
                let variance_score = (1.0 - depth_variance / 0.16).clamp(0.0, 1.0);
                cells.push(DenseDepthCell {
                    frame_index,
                    grid_x: x,
                    grid_y: y,
                    depth,
                    confidence: (weight / 2.0).clamp(0.05, 1.0) * (0.72 + variance_score * 0.28),
                    color: [
                        color_sum[index][0] / weight,
                        color_sum[index][1] / weight,
                        color_sum[index][2] / weight,
                    ],
                    observed_weight: observed_weight_sum[index],
                    propagated_weight: propagated_weight_sum[index],
                });
            }
        }
    }

    let cells = regularize_dense_depth_grid(cells);
    filter_dense_depth_grid_consistency(cells, camera_poses)
}

fn dense_depth_cell_index(frame_index: usize, x: u32, y: u32) -> usize {
    frame_index * (DENSE_DEPTH_GRID_SIZE * DENSE_DEPTH_GRID_SIZE) as usize
        + (y * DENSE_DEPTH_GRID_SIZE + x) as usize
}

fn propagate_track_projected_depth_cells(
    samples: &[DenseDepthSample],
    camera_poses: &[CameraPose],
    depth_sum: &mut [f32],
    depth_sq_sum: &mut [f32],
    color_sum: &mut [[f32; 3]],
    weight_sum: &mut [f32],
    propagated_weight_sum: &mut [f32],
) {
    if camera_poses.len() < 2 || samples.is_empty() {
        return;
    }

    let original_weight = weight_sum.to_vec();
    let mut propagated_weight = vec![0.0_f32; weight_sum.len()];

    for sample in samples {
        if sample.track_index.is_none()
            || sample.confidence < 0.45
            || sample.frame_index >= camera_poses.len()
        {
            continue;
        }
        let source_pose = camera_poses[sample.frame_index];
        let position = dense_sample_world_position(*sample, source_pose);

        for (target_frame, target_pose) in camera_poses.iter().copied().enumerate() {
            if target_frame == sample.frame_index {
                continue;
            }
            let Some(projected_uv) = project_sparse_point_to_dense_uv(position, target_pose) else {
                continue;
            };
            let projected_depth = position[2] - target_pose.translation[2];
            if projected_depth <= 0.01 || !projected_depth.is_finite() {
                continue;
            }

            let x = (projected_uv[0] * DENSE_DEPTH_GRID_SIZE as f32)
                .floor()
                .clamp(0.0, (DENSE_DEPTH_GRID_SIZE - 1) as f32) as u32;
            let y = (projected_uv[1] * DENSE_DEPTH_GRID_SIZE as f32)
                .floor()
                .clamp(0.0, (DENSE_DEPTH_GRID_SIZE - 1) as f32) as u32;
            let index = dense_depth_cell_index(target_frame, x, y);
            if original_weight[index] >= 0.42 || propagated_weight[index] >= 0.42 {
                continue;
            }

            let baseline = distance3(source_pose.translation, target_pose.translation);
            let baseline_weight = (baseline / 0.22).clamp(0.35, 1.0);
            let source_weight = sample.confidence.clamp(0.05, 1.0);
            let propagation_weight = (source_weight * baseline_weight * 0.16)
                .min(0.16)
                .min(0.42 - propagated_weight[index]);
            if propagation_weight <= 0.015 {
                continue;
            }

            depth_sum[index] += projected_depth * propagation_weight;
            depth_sq_sum[index] += projected_depth * projected_depth * propagation_weight;
            color_sum[index][0] += sample.color[0] * propagation_weight;
            color_sum[index][1] += sample.color[1] * propagation_weight;
            color_sum[index][2] += sample.color[2] * propagation_weight;
            weight_sum[index] += propagation_weight;
            propagated_weight_sum[index] += propagation_weight;
            propagated_weight[index] += propagation_weight;
        }
    }
}

fn regularize_dense_depth_grid(cells: Vec<DenseDepthCell>) -> Vec<DenseDepthCell> {
    if cells.len() <= 8 {
        return cells;
    }

    let lookup: HashMap<(usize, u32, u32), DenseDepthCell> = cells
        .iter()
        .copied()
        .map(|cell| ((cell.frame_index, cell.grid_x, cell.grid_y), cell))
        .collect();
    let mut regularized = Vec::with_capacity(cells.len());

    for cell in cells {
        let mut depth_sum = 0.0_f32;
        let mut color_sum = [0.0_f32; 3];
        let mut weight_sum = 0.0_f32;
        let mut depth_delta_sum = 0.0_f32;
        let mut neighbor_count = 0_u32;

        for oy in -1_i32..=1 {
            for ox in -1_i32..=1 {
                if ox == 0 && oy == 0 {
                    continue;
                }
                let nx = cell.grid_x as i32 + ox;
                let ny = cell.grid_y as i32 + oy;
                if nx < 0
                    || ny < 0
                    || nx >= DENSE_DEPTH_GRID_SIZE as i32
                    || ny >= DENSE_DEPTH_GRID_SIZE as i32
                {
                    continue;
                }
                let Some(neighbor) = lookup
                    .get(&(cell.frame_index, nx as u32, ny as u32))
                    .copied()
                else {
                    continue;
                };
                let depth_gap = (cell.depth - neighbor.depth).abs();
                let edge_preservation = (1.0 - depth_gap / 0.30).clamp(0.0, 1.0);
                if edge_preservation <= 0.05 {
                    continue;
                }
                let distance = ((ox * ox + oy * oy) as f32).sqrt().max(1.0);
                let weight = neighbor.confidence.clamp(0.05, 1.0) * edge_preservation / distance;
                depth_sum += neighbor.depth * weight;
                color_sum[0] += neighbor.color[0] * weight;
                color_sum[1] += neighbor.color[1] * weight;
                color_sum[2] += neighbor.color[2] * weight;
                depth_delta_sum += depth_gap * weight;
                weight_sum += weight;
                neighbor_count += 1;
            }
        }

        let mut smoothed = cell;
        if neighbor_count >= 2 && weight_sum > 1e-6 {
            let neighbor_depth = depth_sum / weight_sum;
            let mean_depth_delta = depth_delta_sum / weight_sum;
            let smoothness = (1.0 - mean_depth_delta / 0.22).clamp(0.0, 1.0);
            let confidence_gap = (1.0 - cell.confidence).clamp(0.0, 1.0);
            let blend = (0.06 + confidence_gap * 0.18) * smoothness;
            smoothed.depth = cell.depth * (1.0 - blend) + neighbor_depth * blend;
            smoothed.color = [
                cell.color[0] * (1.0 - blend) + (color_sum[0] / weight_sum) * blend,
                cell.color[1] * (1.0 - blend) + (color_sum[1] / weight_sum) * blend,
                cell.color[2] * (1.0 - blend) + (color_sum[2] / weight_sum) * blend,
            ];
            smoothed.confidence = (cell.confidence * 0.88
                + (cell.confidence + smoothness * 0.20) * 0.12)
                .clamp(0.03, 1.0);
            smoothed.observed_weight = cell.observed_weight;
            smoothed.propagated_weight = cell.propagated_weight;
        }

        regularized.push(smoothed);
    }

    regularized
}

fn filter_dense_depth_grid_consistency(
    cells: Vec<DenseDepthCell>,
    camera_poses: &[CameraPose],
) -> Vec<DenseDepthCell> {
    if cells.len() <= 8 || camera_poses.is_empty() {
        return cells;
    }

    let mut scored = Vec::with_capacity(cells.len());
    for (index, cell) in cells.iter().copied().enumerate() {
        let Some(pose) = camera_poses.get(cell.frame_index).copied() else {
            continue;
        };
        let position = dense_sample_world_position(dense_depth_cell_to_sample(cell), pose);
        let consistency =
            dense_depth_cross_view_consistency(cell, position, &cells, camera_poses, index);

        let mut filtered = cell;
        filtered.confidence = (cell.confidence * 0.62 + consistency * 0.38).clamp(0.03, 1.0);
        scored.push((filtered, consistency));
    }

    scored.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1));
    let min_keep = cells.len().min(32);
    let mut kept = Vec::new();
    for (index, (cell, consistency)) in scored.into_iter().enumerate() {
        if index < min_keep || consistency >= 0.18 || cell.confidence >= 0.20 {
            kept.push(cell);
        }
    }
    kept
}

fn dense_depth_cross_view_consistency(
    cell: DenseDepthCell,
    position: [f32; 3],
    cells: &[DenseDepthCell],
    camera_poses: &[CameraPose],
    skip_index: usize,
) -> f32 {
    let Some(pose) = camera_poses.get(cell.frame_index).copied() else {
        return 0.0;
    };
    let mut support = 0.0_f32;
    let mut support_weight = 0.0_f32;
    let mut depth_delta = 0.0_f32;
    let mut color_delta = 0.0_f32;
    let mut baseline_sum = 0.0_f32;
    let mut supporting_views = HashSet::new();

    for (neighbor_index, neighbor) in cells.iter().copied().enumerate() {
        if skip_index == neighbor_index || neighbor.frame_index == cell.frame_index {
            continue;
        }
        let Some(neighbor_pose) = camera_poses.get(neighbor.frame_index).copied() else {
            continue;
        };
        let neighbor_position =
            dense_sample_world_position(dense_depth_cell_to_sample(neighbor), neighbor_pose);
        let dx = position[0] - neighbor_position[0];
        let dy = position[1] - neighbor_position[1];
        let dz = position[2] - neighbor_position[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let spatial_weight = (-(dist_sq) / (2.0 * 0.13 * 0.13)).exp();
        let depth_gap = (cell.depth - neighbor.depth).abs();
        let color_gap = color_distance3(cell.color, neighbor.color);
        let baseline = distance3(pose.translation, neighbor_pose.translation);
        let baseline_weight = (baseline / 0.16).clamp(0.45, 1.0);
        let weight = spatial_weight * baseline_weight * neighbor.confidence;
        if weight <= 1e-4 {
            continue;
        }
        support += weight;
        support_weight += neighbor.confidence.max(1e-4);
        depth_delta += depth_gap * weight;
        color_delta += color_gap * weight;
        baseline_sum += baseline * weight;
        supporting_views.insert(neighbor.frame_index);
    }

    let support_score = if support_weight <= 1e-6 {
        0.0
    } else {
        (support / support_weight).clamp(0.0, 1.0)
    };
    let mean_depth_delta = if support <= 1e-6 {
        0.34
    } else {
        depth_delta / support
    };
    let mean_color_delta = if support <= 1e-6 {
        0.55
    } else {
        color_delta / support
    };
    let mean_baseline = if support <= 1e-6 {
        0.0
    } else {
        baseline_sum / support
    };
    let depth_score = (1.0 - mean_depth_delta / 0.30).clamp(0.0, 1.0);
    let color_score = (1.0 - mean_color_delta / 0.50).clamp(0.0, 1.0);
    let baseline_score = (mean_baseline / 0.22).clamp(0.0, 1.0);
    let view_score = (supporting_views.len() as f32 / 2.0).clamp(0.0, 1.0);

    (support_score * 0.43
        + depth_score * 0.24
        + color_score * 0.10
        + view_score * 0.15
        + baseline_score * 0.08)
        .clamp(0.0, 1.0)
}

fn fuse_dense_depth_samples(
    samples: &[DenseDepthSample],
    depth_grid: &[DenseDepthCell],
    camera_poses: &[CameraPose],
) -> Vec<DensePoint> {
    if (samples.is_empty() && depth_grid.is_empty()) || camera_poses.is_empty() {
        return Vec::new();
    }

    let grouped = dense_sample_fusion_groups(samples, depth_grid, camera_poses);

    let mut dense_points = Vec::new();
    for group in grouped.into_values() {
        let mut supporting_frames = HashSet::new();
        let mut position = [0.0_f32; 3];
        let mut color = [0.0_f32; 3];
        let mut view_center = [0.0_f32; 3];
        let mut depth_sum = 0.0_f32;
        let mut depth_sq_sum = 0.0_f32;
        let mut weight_sum = 0.0_f32;
        let mut propagated_ratio_sum = 0.0_f32;

        for sample in &group {
            let Some(pose) = camera_poses.get(sample.frame_index).copied() else {
                continue;
            };
            let sample_position = dense_sample_world_position(*sample, pose);
            let weight = sample.confidence.clamp(0.05, 1.0);
            position[0] += sample_position[0] * weight;
            position[1] += sample_position[1] * weight;
            position[2] += sample_position[2] * weight;
            color[0] += sample.color[0] * weight;
            color[1] += sample.color[1] * weight;
            color[2] += sample.color[2] * weight;
            view_center[0] += pose.translation[0] * weight;
            view_center[1] += pose.translation[1] * weight;
            view_center[2] += pose.translation[2] * weight;
            depth_sum += sample.depth * weight;
            depth_sq_sum += sample.depth * sample.depth * weight;
            propagated_ratio_sum += sample.propagated_support_ratio.clamp(0.0, 1.0) * weight;
            weight_sum += weight;
            supporting_frames.insert(sample.frame_index);
        }

        if weight_sum <= 1e-6 {
            continue;
        }

        let inv = 1.0 / weight_sum;
        let mean_position = [position[0] * inv, position[1] * inv, position[2] * inv];
        let mean_view = [
            view_center[0] * inv,
            view_center[1] * inv,
            view_center[2] * inv,
        ];
        let mean_depth = depth_sum * inv;
        let depth_variance = (depth_sq_sum * inv - mean_depth * mean_depth).max(0.0);
        dense_points.push(DensePoint {
            position: mean_position,
            confidence: ((weight_sum / group.len().max(1) as f32) * 0.75
                + (supporting_frames.len() as f32 / 4.0).clamp(0.0, 1.0) * 0.25)
                .clamp(0.05, 1.0),
            supporting_views: supporting_frames.len() as u32,
            color: [color[0] * inv, color[1] * inv, color[2] * inv],
            normal_hint: normalize3([
                mean_position[0] - mean_view[0],
                mean_position[1] - mean_view[1],
                mean_position[2] - mean_view[2],
            ]),
            depth_variance: depth_variance.clamp(0.0, 0.35),
            propagated_support_ratio: (propagated_ratio_sum * inv).clamp(0.0, 1.0),
        });
    }

    filter_dense_points(&dense_points)
}

fn estimate_dense_depth_candidate_metrics(
    samples: &[DenseDepthSample],
    camera_poses: &[CameraPose],
) -> DenseDepthCandidateMetrics {
    if samples.is_empty() || camera_poses.is_empty() {
        return DenseDepthCandidateMetrics::default();
    }

    let mut consistency_sum = 0.0_f32;
    let mut cross_view_count = 0_usize;
    let mut weak_count = 0_usize;

    for (index, sample) in samples.iter().copied().enumerate() {
        let consistency =
            dense_depth_sample_candidate_consistency(sample, samples, camera_poses, index);
        if consistency >= 0.34 {
            cross_view_count += 1;
        }
        if consistency < 0.16 {
            weak_count += 1;
        }
        consistency_sum += consistency;
    }

    let candidate_count = samples.len();
    DenseDepthCandidateMetrics {
        candidate_count,
        mean_consistency: consistency_sum / candidate_count as f32,
        cross_view_candidate_ratio: cross_view_count as f32 / candidate_count as f32,
        weak_candidate_ratio: weak_count as f32 / candidate_count as f32,
    }
}

pub(crate) fn dense_depth_sample_candidate_consistency(
    sample: DenseDepthSample,
    samples: &[DenseDepthSample],
    camera_poses: &[CameraPose],
    skip_index: usize,
) -> f32 {
    let Some(pose) = camera_poses.get(sample.frame_index).copied() else {
        return 0.0;
    };
    let position = dense_sample_world_position(sample, pose);
    let mut support = 0.0_f32;
    let mut support_weight = 0.0_f32;
    let mut depth_delta = 0.0_f32;
    let mut color_delta = 0.0_f32;
    let mut baseline_sum = 0.0_f32;
    let mut supporting_views = HashSet::new();

    for (neighbor_index, neighbor) in samples.iter().copied().enumerate() {
        if neighbor_index == skip_index || neighbor.frame_index == sample.frame_index {
            continue;
        }
        let Some(neighbor_pose) = camera_poses.get(neighbor.frame_index).copied() else {
            continue;
        };
        let neighbor_position = dense_sample_world_position(neighbor, neighbor_pose);
        let dx = position[0] - neighbor_position[0];
        let dy = position[1] - neighbor_position[1];
        let dz = position[2] - neighbor_position[2];
        let planar_sq = dx * dx + dy * dy;
        let depth_sq = dz * dz;
        let spatial_weight =
            (-(planar_sq) / (2.0 * 0.11 * 0.11) - depth_sq / (2.0 * 0.15 * 0.15)).exp();
        let baseline = distance3(pose.translation, neighbor_pose.translation);
        let baseline_weight = (baseline / 0.18).clamp(0.35, 1.0);
        let confidence_weight = (sample.confidence * neighbor.confidence)
            .sqrt()
            .clamp(0.05, 1.0);
        let weight = spatial_weight * baseline_weight * confidence_weight;
        if weight <= 1e-4 {
            continue;
        }

        support += weight;
        support_weight += confidence_weight;
        depth_delta += (sample.depth - neighbor.depth).abs() * weight;
        color_delta += color_distance3(sample.color, neighbor.color) * weight;
        baseline_sum += baseline * weight;
        supporting_views.insert(neighbor.frame_index);
    }

    let support_score = if support_weight <= 1e-6 {
        0.0
    } else {
        (support / support_weight).clamp(0.0, 1.0)
    };
    let mean_depth_delta = if support <= 1e-6 {
        0.36
    } else {
        depth_delta / support
    };
    let mean_color_delta = if support <= 1e-6 {
        0.58
    } else {
        color_delta / support
    };
    let mean_baseline = if support <= 1e-6 {
        0.0
    } else {
        baseline_sum / support
    };
    let depth_score = (1.0 - mean_depth_delta / 0.32).clamp(0.0, 1.0);
    let color_score = (1.0 - mean_color_delta / 0.52).clamp(0.0, 1.0);
    let view_score = (supporting_views.len() as f32 / 2.0).clamp(0.0, 1.0);
    let baseline_score = (mean_baseline / 0.22).clamp(0.0, 1.0);

    (support_score * 0.44
        + depth_score * 0.24
        + view_score * 0.16
        + color_score * 0.08
        + baseline_score * 0.08)
        .clamp(0.0, 1.0)
}

fn dense_sample_fusion_groups(
    samples: &[DenseDepthSample],
    depth_grid: &[DenseDepthCell],
    camera_poses: &[CameraPose],
) -> HashMap<(i32, i32, i32), Vec<DenseDepthSample>> {
    let mut grouped: HashMap<(i32, i32, i32), Vec<DenseDepthSample>> = HashMap::new();
    for sample in samples {
        let Some(pose) = camera_poses.get(sample.frame_index).copied() else {
            continue;
        };
        let position = dense_sample_world_position(*sample, pose);
        let key = (
            (position[0] * DENSE_FUSION_BIN_SCALE).round() as i32,
            (position[1] * DENSE_FUSION_BIN_SCALE).round() as i32,
            (position[2] * DENSE_FUSION_BIN_SCALE).round() as i32,
        );
        grouped.entry(key).or_default().push(*sample);
    }
    for cell in depth_grid {
        let Some(pose) = camera_poses.get(cell.frame_index).copied() else {
            continue;
        };
        let sample = dense_depth_cell_to_sample(*cell);
        let position = dense_sample_world_position(sample, pose);
        let key = (
            (position[0] * DENSE_FUSION_BIN_SCALE).round() as i32,
            (position[1] * DENSE_FUSION_BIN_SCALE).round() as i32,
            (position[2] * DENSE_FUSION_BIN_SCALE).round() as i32,
        );
        grouped.entry(key).or_default().push(sample);
    }
    merge_track_aware_dense_fusion_groups(grouped, camera_poses)
}

fn merge_track_aware_dense_fusion_groups(
    grouped: HashMap<(i32, i32, i32), Vec<DenseDepthSample>>,
    camera_poses: &[CameraPose],
) -> HashMap<(i32, i32, i32), Vec<DenseDepthSample>> {
    if grouped.len() <= 1 || camera_poses.is_empty() {
        return grouped;
    }

    let mut track_to_keys: HashMap<usize, Vec<(i32, i32, i32)>> = HashMap::new();
    for (key, group) in &grouped {
        let mut seen = HashSet::new();
        for sample in group {
            if let Some(track_index) = sample.track_index {
                if seen.insert(track_index) {
                    track_to_keys.entry(track_index).or_default().push(*key);
                }
            }
        }
    }

    let mut keys = grouped.keys().copied().collect::<Vec<_>>();
    keys.sort_unstable();
    let key_to_index = keys
        .iter()
        .copied()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect::<HashMap<_, _>>();
    let mut parents = (0..keys.len()).collect::<Vec<_>>();

    for (_track_index, mut track_keys) in track_to_keys {
        track_keys.sort_unstable();
        track_keys.dedup();
        if !(2..=24).contains(&track_keys.len()) {
            continue;
        }

        for lhs_offset in 0..track_keys.len() {
            for rhs_offset in lhs_offset + 1..track_keys.len() {
                let lhs_key = track_keys[lhs_offset];
                let rhs_key = track_keys[rhs_offset];
                let key_delta = (lhs_key.0 - rhs_key.0)
                    .abs()
                    .max((lhs_key.1 - rhs_key.1).abs())
                    .max((lhs_key.2 - rhs_key.2).abs());
                if key_delta > 2 {
                    continue;
                }
                let Some(&lhs_index) = key_to_index.get(&lhs_key) else {
                    continue;
                };
                let Some(&rhs_index) = key_to_index.get(&rhs_key) else {
                    continue;
                };
                let lhs_root = dense_fusion_find_parent(&mut parents, lhs_index);
                let rhs_root = dense_fusion_find_parent(&mut parents, rhs_index);
                if lhs_root == rhs_root {
                    continue;
                }
                let Some(lhs_group) = grouped.get(&lhs_key) else {
                    continue;
                };
                let Some(rhs_group) = grouped.get(&rhs_key) else {
                    continue;
                };
                if should_merge_track_aware_dense_fusion_groups(lhs_group, rhs_group, camera_poses)
                {
                    parents[rhs_root] = lhs_root;
                }
            }
        }
    }

    let mut merged = HashMap::<(i32, i32, i32), Vec<DenseDepthSample>>::new();
    for (index, key) in keys.iter().copied().enumerate() {
        let root = dense_fusion_find_parent(&mut parents, index);
        let root_key = keys[root];
        if let Some(group) = grouped.get(&key) {
            merged
                .entry(root_key)
                .or_default()
                .extend(group.iter().copied());
        }
    }
    merged
}

fn should_merge_track_aware_dense_fusion_groups(
    lhs: &[DenseDepthSample],
    rhs: &[DenseDepthSample],
    camera_poses: &[CameraPose],
) -> bool {
    let shared_track = lhs.iter().any(|lhs_sample| {
        let Some(track) = lhs_sample.track_index else {
            return false;
        };
        rhs.iter().any(|rhs_sample| {
            rhs_sample.track_index == Some(track)
                && rhs_sample.frame_index != lhs_sample.frame_index
        })
    });
    if !shared_track {
        return false;
    }

    let combined_len = lhs.len() + rhs.len();
    if !(2..=16).contains(&combined_len) {
        return false;
    }

    let Some(lhs_summary) = dense_fusion_group_summary(lhs, camera_poses) else {
        return false;
    };
    let Some(rhs_summary) = dense_fusion_group_summary(rhs, camera_poses) else {
        return false;
    };
    if distance3(lhs_summary.position, rhs_summary.position) > 0.055 {
        return false;
    }
    if (lhs_summary.depth - rhs_summary.depth).abs() > 0.055 {
        return false;
    }
    if color_distance3(lhs_summary.color, rhs_summary.color) > 0.24 {
        return false;
    }

    let mut combined = Vec::with_capacity(combined_len);
    combined.extend_from_slice(lhs);
    combined.extend_from_slice(rhs);
    dense_sample_group_consistency(&combined, camera_poses) >= 0.62
}

#[cfg(test)]
fn view_aware_dense_fusion_key(
    position: [f32; 3],
    sample: DenseDepthSample,
    camera_poses: &[CameraPose],
) -> (i32, i32, i32, i32, i32, i32) {
    let world_key = (
        (position[0] * DENSE_FUSION_BIN_SCALE).round() as i32,
        (position[1] * DENSE_FUSION_BIN_SCALE).round() as i32,
        (position[2] * DENSE_FUSION_BIN_SCALE).round() as i32,
    );
    let (projected_uv, projected_depth) =
        view_aware_reference_projection(position, sample.frame_index, camera_poses)
            .unwrap_or((sample.uv, sample.depth));
    (
        world_key.0,
        world_key.1,
        world_key.2,
        (projected_uv[0] * 18.0).round() as i32,
        (projected_uv[1] * 18.0).round() as i32,
        (projected_depth * 18.0).round() as i32,
    )
}

#[cfg(test)]
fn view_aware_reference_projection(
    position: [f32; 3],
    source_frame: usize,
    camera_poses: &[CameraPose],
) -> Option<([f32; 2], f32)> {
    let mut best = None;
    let mut best_baseline = 0.0_f32;
    let source_pose = camera_poses.get(source_frame)?;
    for (frame_index, pose) in camera_poses.iter().copied().enumerate() {
        if frame_index == source_frame {
            continue;
        }
        let baseline = distance3(source_pose.translation, pose.translation);
        if baseline < best_baseline {
            continue;
        }
        let Some(uv) = project_sparse_point_to_dense_uv(position, pose) else {
            continue;
        };
        let depth = (position[2] - pose.translation[2]).max(0.01);
        best = Some((uv, depth));
        best_baseline = baseline;
    }
    best
}

#[cfg(test)]
fn merge_neighboring_dense_fusion_groups(
    grouped: HashMap<(i32, i32, i32), Vec<DenseDepthSample>>,
    camera_poses: &[CameraPose],
) -> HashMap<(i32, i32, i32), Vec<DenseDepthSample>> {
    if grouped.len() <= 1 || camera_poses.is_empty() {
        return grouped;
    }

    let mut keys = grouped.keys().copied().collect::<Vec<_>>();
    keys.sort_unstable();
    let key_to_index = keys
        .iter()
        .copied()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect::<HashMap<_, _>>();
    let mut parents = (0..keys.len()).collect::<Vec<_>>();

    for (index, key) in keys.iter().copied().enumerate() {
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let neighbor_key = (key.0 + dx, key.1 + dy, key.2 + dz);
                    if neighbor_key <= key {
                        continue;
                    }
                    let Some(&neighbor_index) = key_to_index.get(&neighbor_key) else {
                        continue;
                    };
                    let root = dense_fusion_find_parent(&mut parents, index);
                    let neighbor_root = dense_fusion_find_parent(&mut parents, neighbor_index);
                    if root == neighbor_root {
                        continue;
                    }
                    let Some(lhs) = grouped.get(&key) else {
                        continue;
                    };
                    let Some(rhs) = grouped.get(&neighbor_key) else {
                        continue;
                    };
                    if should_merge_dense_fusion_groups(lhs, rhs, camera_poses) {
                        parents[neighbor_root] = root;
                    }
                }
            }
        }
    }

    let mut merged = HashMap::<(i32, i32, i32), Vec<DenseDepthSample>>::new();
    for (index, key) in keys.iter().copied().enumerate() {
        let root = dense_fusion_find_parent(&mut parents, index);
        let root_key = keys[root];
        if let Some(group) = grouped.get(&key) {
            merged
                .entry(root_key)
                .or_default()
                .extend(group.iter().copied());
        }
    }
    merged
}

fn dense_fusion_find_parent(parents: &mut [usize], index: usize) -> usize {
    let parent = parents[index];
    if parent == index {
        index
    } else {
        let root = dense_fusion_find_parent(parents, parent);
        parents[index] = root;
        root
    }
}

#[cfg(test)]
fn should_merge_dense_fusion_groups(
    lhs: &[DenseDepthSample],
    rhs: &[DenseDepthSample],
    camera_poses: &[CameraPose],
) -> bool {
    let combined_len = lhs.len() + rhs.len();
    if combined_len < 2 || combined_len > 10 || !dense_fusion_groups_have_cross_view(lhs, rhs) {
        return false;
    }

    let Some(lhs_summary) = dense_fusion_group_summary(lhs, camera_poses) else {
        return false;
    };
    let Some(rhs_summary) = dense_fusion_group_summary(rhs, camera_poses) else {
        return false;
    };
    if distance3(lhs_summary.position, rhs_summary.position) > 0.075 {
        return false;
    }
    if (lhs_summary.depth - rhs_summary.depth).abs() > 0.080 {
        return false;
    }
    if color_distance3(lhs_summary.color, rhs_summary.color) > 0.30 {
        return false;
    }

    let mut combined = Vec::with_capacity(combined_len);
    combined.extend_from_slice(lhs);
    combined.extend_from_slice(rhs);
    dense_sample_group_consistency(&combined, camera_poses) >= 0.58
}

#[cfg(test)]
fn dense_fusion_groups_have_cross_view(lhs: &[DenseDepthSample], rhs: &[DenseDepthSample]) -> bool {
    lhs.iter().any(|lhs_sample| {
        rhs.iter()
            .any(|rhs_sample| lhs_sample.frame_index != rhs_sample.frame_index)
    })
}

#[derive(Debug, Clone, Copy)]
struct DenseFusionGroupSummary {
    position: [f32; 3],
    depth: f32,
    color: [f32; 3],
}

fn dense_fusion_group_summary(
    group: &[DenseDepthSample],
    camera_poses: &[CameraPose],
) -> Option<DenseFusionGroupSummary> {
    let mut position = [0.0_f32; 3];
    let mut color = [0.0_f32; 3];
    let mut depth = 0.0_f32;
    let mut weight_sum = 0.0_f32;

    for sample in group {
        let pose = camera_poses.get(sample.frame_index).copied()?;
        let sample_position = dense_sample_world_position(*sample, pose);
        let weight = sample.confidence.clamp(0.05, 1.0);
        position[0] += sample_position[0] * weight;
        position[1] += sample_position[1] * weight;
        position[2] += sample_position[2] * weight;
        color[0] += sample.color[0] * weight;
        color[1] += sample.color[1] * weight;
        color[2] += sample.color[2] * weight;
        depth += sample.depth * weight;
        weight_sum += weight;
    }

    if weight_sum <= 1e-6 {
        return None;
    }
    let inv = 1.0 / weight_sum;
    Some(DenseFusionGroupSummary {
        position: [position[0] * inv, position[1] * inv, position[2] * inv],
        depth: depth * inv,
        color: [color[0] * inv, color[1] * inv, color[2] * inv],
    })
}

fn estimate_dense_fusion_metrics(
    samples: &[DenseDepthSample],
    depth_grid: &[DenseDepthCell],
    camera_poses: &[CameraPose],
) -> DenseFusionMetrics {
    if camera_poses.is_empty() {
        return DenseFusionMetrics::default();
    }

    let groups = dense_sample_fusion_groups(samples, depth_grid, camera_poses);
    if groups.is_empty() {
        return DenseFusionMetrics::default();
    }

    let mut consistency_sum = 0.0_f32;
    let mut cross_view_groups = 0_usize;
    let mut weak_groups = 0_usize;
    for group in groups.values() {
        let consistency = dense_sample_group_consistency(group, camera_poses);
        consistency_sum += consistency;
        let unique_views = group
            .iter()
            .map(|sample| sample.frame_index)
            .collect::<HashSet<_>>()
            .len();
        if unique_views >= 2 {
            cross_view_groups += 1;
        }
        if consistency < 0.35 {
            weak_groups += 1;
        }
    }

    let group_count = groups.len();
    DenseFusionMetrics {
        group_count,
        cross_view_group_ratio: cross_view_groups as f32 / group_count as f32,
        mean_group_consistency: consistency_sum / group_count as f32,
        weak_group_ratio: weak_groups as f32 / group_count as f32,
    }
}

fn dense_sample_group_consistency(group: &[DenseDepthSample], camera_poses: &[CameraPose]) -> f32 {
    if group.len() < 2 {
        return 0.35;
    }

    let mut score_sum = 0.0_f32;
    let mut weight_sum = 0.0_f32;
    for lhs_index in 0..group.len() {
        for rhs_index in lhs_index + 1..group.len() {
            let lhs = group[lhs_index];
            let rhs = group[rhs_index];
            if lhs.frame_index == rhs.frame_index {
                continue;
            }
            let Some(lhs_pose) = camera_poses.get(lhs.frame_index).copied() else {
                continue;
            };
            let Some(rhs_pose) = camera_poses.get(rhs.frame_index).copied() else {
                continue;
            };
            let lhs_position = dense_sample_world_position(lhs, lhs_pose);
            let rhs_position = dense_sample_world_position(rhs, rhs_pose);
            let spatial_gap = distance3(lhs_position, rhs_position);
            let spatial_score = (1.0 - spatial_gap / 0.18).clamp(0.0, 1.0);
            let world_depth_gap = (lhs_position[2] - rhs_position[2]).abs();
            let depth_score = (1.0 - world_depth_gap / 0.16).clamp(0.0, 1.0);
            let color_score = (1.0 - color_distance3(lhs.color, rhs.color) / 0.50).clamp(0.0, 1.0);
            let baseline = distance3(lhs_pose.translation, rhs_pose.translation);
            let baseline_score = (baseline / 0.20).clamp(0.0, 1.0);
            let pair_score = (spatial_score * 0.38
                + depth_score * 0.24
                + color_score * 0.18
                + baseline_score * 0.20)
                .clamp(0.0, 1.0);
            let pair_weight = lhs.confidence.min(rhs.confidence).clamp(0.05, 1.0);
            score_sum += pair_score * pair_weight;
            weight_sum += pair_weight;
        }
    }

    if weight_sum <= 1e-6 {
        0.35
    } else {
        (score_sum / weight_sum).clamp(0.0, 1.0)
    }
}

fn dense_depth_cell_to_sample(cell: DenseDepthCell) -> DenseDepthSample {
    DenseDepthSample {
        frame_index: cell.frame_index,
        uv: [
            (cell.grid_x as f32 + 0.5) / DENSE_DEPTH_GRID_SIZE as f32,
            (cell.grid_y as f32 + 0.5) / DENSE_DEPTH_GRID_SIZE as f32,
        ],
        depth: cell.depth,
        confidence: cell.confidence,
        color: cell.color,
        track_index: None,
        propagated_support_ratio: if cell.observed_weight + cell.propagated_weight <= 1e-6 {
            0.0
        } else {
            (cell.propagated_weight / (cell.observed_weight + cell.propagated_weight))
                .clamp(0.0, 1.0)
        },
    }
}

fn dense_sample_world_position(sample: DenseDepthSample, pose: CameraPose) -> [f32; 3] {
    [
        (sample.uv[0] - 0.5) * 0.85 + pose.translation[0] * 0.35,
        (0.5 - sample.uv[1]) * 0.85 + pose.translation[1] * 0.35,
        pose.translation[2] + sample.depth,
    ]
}

fn filter_dense_points(points: &[DensePoint]) -> Vec<DensePoint> {
    if points.len() <= 8 {
        return points.to_vec();
    }

    let mut scored = Vec::with_capacity(points.len());
    for (index, point) in points.iter().copied().enumerate() {
        let mut support = 0.0_f32;
        let mut support_weight = 0.0_f32;
        let mut normal = [0.0_f32; 3];
        for (neighbor_index, neighbor) in points.iter().copied().enumerate() {
            if index == neighbor_index {
                continue;
            }
            let dx = point.position[0] - neighbor.position[0];
            let dy = point.position[1] - neighbor.position[1];
            let dz = point.position[2] - neighbor.position[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let sigma = 0.10 + point.depth_variance.max(neighbor.depth_variance) * 0.15;
            let weight = (-(dist_sq) / (2.0 * sigma * sigma)).exp() * neighbor.confidence;
            support += weight;
            support_weight += neighbor.confidence.max(1e-4);
            normal[0] += neighbor.normal_hint[0] * weight;
            normal[1] += neighbor.normal_hint[1] * weight;
            normal[2] += neighbor.normal_hint[2] * weight;
        }

        let local_support = if support_weight <= 1e-6 {
            0.0
        } else {
            (support / support_weight).clamp(0.0, 1.0)
        };
        let mut filtered = point;
        let mut normal_alignment = 0.5_f32;
        if support > 1e-6 {
            let neighbor_normal = normalize3(normal);
            normal_alignment = dot3(point.normal_hint, neighbor_normal)
                .abs()
                .clamp(0.0, 1.0);
            filtered.normal_hint = normalize3([
                point.normal_hint[0] * 0.72 + neighbor_normal[0] * 0.28,
                point.normal_hint[1] * 0.72 + neighbor_normal[1] * 0.28,
                point.normal_hint[2] * 0.72 + neighbor_normal[2] * 0.28,
            ]);
        }
        let score = dense_point_quality_score(point, local_support, normal_alignment);
        filtered.confidence = (point.confidence * 0.70 + score * 0.30).clamp(0.05, 1.0);
        filtered.depth_variance = (point.depth_variance
            * (0.94 + (1.0 - local_support) * 0.04 + (1.0 - normal_alignment) * 0.03))
            .clamp(0.0, 0.35);
        scored.push((filtered, score, local_support));
    }

    scored.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1));
    let min_keep = points.len().min(24);
    let mut kept = Vec::new();
    for (index, (point, score, support)) in scored.into_iter().enumerate() {
        if index < min_keep
            || score >= 0.30
            || support >= 0.28
            || point.supporting_views >= 2
            || (point.confidence >= 0.52 && point.depth_variance <= 0.12)
        {
            kept.push(point);
        }
    }
    kept
}

fn dense_point_quality_score(point: DensePoint, local_support: f32, normal_alignment: f32) -> f32 {
    let variance_score = (1.0 - point.depth_variance / 0.18).clamp(0.0, 1.0);
    let view_score = (point.supporting_views as f32 / 3.0).clamp(0.0, 1.0);
    (point.confidence * 0.34
        + local_support * 0.26
        + variance_score * 0.18
        + view_score * 0.14
        + normal_alignment * 0.08)
        .clamp(0.0, 1.0)
}

fn estimate_dense_depth_coverage(frames: &[FrameInfo], cells: &[DenseDepthCell]) -> f32 {
    if frames.is_empty() {
        return 0.0;
    }

    let total_cells = frames.len() as f32 * (DENSE_DEPTH_GRID_SIZE * DENSE_DEPTH_GRID_SIZE) as f32;
    if total_cells <= 0.0 {
        return 0.0;
    }
    (cells.len() as f32 / total_cells).clamp(0.0, 1.0)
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

fn compute_reconstruction_bounds(
    sparse_points: &[SparsePoint],
    dense_points: &[DensePoint],
) -> BoundingBox {
    if dense_points.is_empty() {
        return compute_bounds(sparse_points);
    }

    let mut bounds = compute_bounds(sparse_points);
    for point in dense_points {
        for axis in 0..3 {
            bounds.min[axis] = bounds.min[axis].min(point.position[axis]);
            bounds.max[axis] = bounds.max[axis].max(point.position[axis]);
        }
    }

    for axis in 0..3 {
        if (bounds.max[axis] - bounds.min[axis]).abs() < 1e-4 {
            bounds.min[axis] -= 0.25;
            bounds.max[axis] += 0.25;
        }
    }

    bounds
}

fn rgb_to_luma(r: u8, g: u8, b: u8) -> f32 {
    (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0
}

fn average_rgb(image: &image::RgbImage) -> [f32; 3] {
    let mut sum = [0.0_f32; 3];
    let count = (image.width() * image.height()).max(1) as f32;
    for pixel in image.pixels() {
        sum[0] += pixel[0] as f32 / 255.0;
        sum[1] += pixel[1] as f32 / 255.0;
        sum[2] += pixel[2] as f32 / 255.0;
    }
    [sum[0] / count, sum[1] / count, sum[2] / count]
}

fn track_color(track: &FeatureTrack, frames: &[FrameInfo]) -> [f32; 3] {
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

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-6 {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CameraPose, DENSE_DEPTH_GRID_SIZE, DenseDepthCell, DenseDepthSample, DensePoint,
        Descriptor, Feature, FeatureObservation, FeatureTrack, FrameInfo, FramePairMatch, Keypoint,
        Match, ObservationRay, SparsePoint, analyze_frame, augment_spatially_consistent_matches,
        build_dense_depth_grid, build_feature_tracks, camera_reprojection_error,
        dense_depth_cell_index, dense_depth_cell_to_sample, dense_depth_cross_view_consistency,
        dense_depth_sample_candidate_consistency, dense_point_quality_score,
        dense_sample_group_consistency, dense_sample_world_position, descriptor_similarity,
        epipolar_geometry_inliers, essential_matrix_ransac_inliers, estimate_camera_poses,
        estimate_default_intrinsics, estimate_dense_depth_candidate_metrics,
        estimate_dense_depth_coverage, estimate_dense_depth_samples, estimate_pair_motion_model,
        estimate_pose_graph_metrics, estimate_pose_stability, estimate_track_consistency,
        estimate_track_graph_metrics, filter_dense_depth_grid_consistency, filter_feature_tracks,
        filter_pair_matches, filter_sparse_points, fuse_dense_depth_samples, huber_weight,
        jointly_refine_geometry, loop_closure_consistency_score, match_frames,
        maybe_insert_projected_dense_anchor, merge_neighboring_dense_fusion_groups,
        merge_track_aware_dense_fusion_groups, normalize3, optimize_sparse_points, pair_confidence,
        pair_motion_model_residual, project_sparse_point_to_dense_uv,
        propagate_track_projected_depth_cells, refine_camera_pose_by_numeric_search,
        refine_camera_poses, refine_point_by_numeric_gradient, regularize_dense_depth_grid,
        run_global_bundle_adjustment, track_management_score, track_reprojection_error,
        triangulate_rays_least_squares, triangulate_sparse_points, view_aware_dense_fusion_key,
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

        let frame = analyze_frame(&path, 0).expect("analysis should succeed");
        assert_eq!(frame.width, 16);
        assert_eq!(frame.height, 16);
        assert_eq!(frame.intrinsics.principal_x, 8.0);
        assert_eq!(frame.intrinsics.principal_y, 8.0);
        assert!(frame.intrinsics.focal_x > 16.0);
        assert!(frame.contrast > 0.0);
        assert!(!frame.features.is_empty());

        let _ = std::fs::remove_file(PathBuf::from(path));
    }

    #[test]
    fn default_intrinsics_use_centered_pinhole_model() {
        let intrinsics = estimate_default_intrinsics(80, 40);

        assert_eq!(intrinsics.principal_x, 40.0);
        assert_eq!(intrinsics.principal_y, 20.0);
        assert_eq!(intrinsics.focal_x, intrinsics.focal_y);
        assert!(intrinsics.focal_x > 80.0);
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

        let frame_a = analyze_frame(&path_a, 0).expect("frame a");
        let frame_b = analyze_frame(&path_b, 1).expect("frame b");
        assert!(!frame_a.features.is_empty());
        assert!(!frame_b.features.is_empty());

        let similarity = descriptor_similarity(
            &frame_a.features[0].descriptor,
            &frame_a.features[0].descriptor,
        );
        assert!(similarity > 0.9);

        let frames = vec![frame_a, frame_b];
        let raw_pairs = match_frames(&frames);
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

        let pairs = match_frames(&frames);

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
        let coverage = estimate_dense_depth_coverage(&frames, &depth_grid);

        assert!(!dense_samples.is_empty());
        assert!(!depth_grid.is_empty());
        assert!(!dense_points.is_empty());
        assert!(coverage > 0.0);
        assert!(dense_points.iter().all(|point| point.supporting_views >= 1));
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
