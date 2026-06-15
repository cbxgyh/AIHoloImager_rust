use crate::error::{Error, Result};
use crate::pipeline::dense::dense_depth_sample_candidate_consistency;
use crate::pipeline::mesh_generator::MeshGenerationReport;
use crate::pipeline::sfm::{
    BoundingBox, BundleAdjustmentMetrics, CameraIntrinsics, CameraIntrinsicsSource, CameraPose,
    DenseDepthCandidateMetrics, DenseDepthCell, DenseDepthSample, DenseFusionMetrics, DensePoint,
    Descriptor, Feature, FeatureObservation, FeatureTrack, FrameInfo, FramePairMatch, Keypoint,
    Match, PoseGraphMetrics, SfmResult, SparsePoint, TrackGraphMetrics,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub fn save_reconstruction_artifacts(
    output_mesh_path: &Path,
    sfm_result: &SfmResult,
) -> Result<()> {
    save_reconstruction_artifacts_with_mesh_report(output_mesh_path, sfm_result, None)
}

pub fn save_reconstruction_artifacts_with_mesh_report(
    output_mesh_path: &Path,
    sfm_result: &SfmResult,
    mesh_report: Option<&MeshGenerationReport>,
) -> Result<()> {
    save_reconstruction_artifacts_with_metadata(output_mesh_path, sfm_result, mesh_report, None)
}

#[derive(Debug, Clone)]
pub struct PipelineRunMetadata {
    pub input_path: String,
    pub texture_size: u32,
    pub delight_enabled: bool,
    pub device: String,
    pub api: String,
    pub camera_focal_length_mm: Option<f32>,
    pub camera_equivalent_focal_length_mm: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct PipelineCacheInputFrame {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fingerprint: u64,
}

pub fn pipeline_cache_key(
    metadata: Option<&PipelineRunMetadata>,
    frames: &[PipelineCacheInputFrame],
) -> String {
    let mut hash = 0xcbf29ce484222325_u64;
    if let Some(metadata) = metadata {
        hash = hash_string(hash, &metadata.input_path);
        hash = hash_u64(hash, metadata.texture_size as u64);
        hash = hash_u64(hash, metadata.delight_enabled as u64);
        hash = hash_string(hash, &metadata.device);
        hash = hash_string(hash, &metadata.api);
        hash = hash_optional_f32(hash, metadata.camera_focal_length_mm);
        hash = hash_optional_f32(hash, metadata.camera_equivalent_focal_length_mm);
    }
    hash = hash_u64(hash, frames.len() as u64);
    for frame in frames {
        hash = hash_string(hash, &frame.path.display().to_string());
        hash = hash_u64(hash, frame.width as u64);
        hash = hash_u64(hash, frame.height as u64);
        hash = hash_u64(hash, frame.fingerprint);
    }
    format!("{hash:016x}")
}

#[derive(Debug, Clone)]
pub struct DenseGeometryCheckpoint {
    pub dense_depth_samples: Vec<DenseDepthSample>,
    pub dense_depth_grid: Vec<DenseDepthCell>,
    pub dense_points: Vec<DensePoint>,
    pub dense_depth_coverage: f32,
    pub dense_depth_candidate_metrics: DenseDepthCandidateMetrics,
    pub dense_fusion_metrics: DenseFusionMetrics,
}

pub fn save_reconstruction_artifacts_with_metadata(
    output_mesh_path: &Path,
    sfm_result: &SfmResult,
    mesh_report: Option<&MeshGenerationReport>,
    metadata: Option<&PipelineRunMetadata>,
) -> Result<()> {
    let output_dir = output_mesh_path.parent().unwrap_or_else(|| Path::new("."));
    write_reconstruction_report(
        &output_dir.join("ReconstructionReport.json"),
        output_mesh_path,
        sfm_result,
        mesh_report,
    )?;
    write_sparse_points_ply(&output_dir.join("SparsePoints.ply"), sfm_result)?;
    write_sfm_features_csv(&output_dir.join("SfmFeatures.csv"), sfm_result)?;
    write_sfm_matches_csv(&output_dir.join("SfmMatches.csv"), sfm_result)?;
    write_sfm_tracks_csv(&output_dir.join("SfmTracks.csv"), sfm_result)?;
    write_sfm_summary_json(&output_dir.join("SfmSummary.json"), sfm_result)?;
    write_dense_points_ply(&output_dir.join("DensePoints.ply"), sfm_result)?;
    write_dense_depth_candidates_csv(&output_dir.join("DenseDepthCandidates.csv"), sfm_result)?;
    write_dense_depth_grid_csv(&output_dir.join("DenseDepthGrid.csv"), sfm_result)?;
    write_dense_tsdf_voxels_csv(&output_dir.join("DenseTsdfVoxels.csv"), sfm_result)?;
    write_dense_tsdf_surface_ply(&output_dir.join("DenseTsdfSurface.ply"), sfm_result)?;
    write_dense_tsdf_mesh_ply(&output_dir.join("DenseTsdfMesh.ply"), sfm_result)?;
    write_dataset_regression_summary(
        &output_dir.join("DatasetRegressionSummary.json"),
        sfm_result,
        mesh_report,
    )?;
    write_camera_poses_csv(&output_dir.join("CameraPoses.csv"), sfm_result)?;
    let full_cache_key = pipeline_cache_key_for_sfm_result(metadata, sfm_result);
    write_sfm_checkpoint_json(
        &output_dir.join("SfmCheckpoint.json"),
        sfm_result,
        &full_cache_key,
    )?;
    write_dense_geometry_checkpoint_json(
        &output_dir.join("DenseGeometryCheckpoint.json"),
        sfm_result,
        &full_cache_key,
    )?;
    write_texture_diagnostic_maps(output_dir, mesh_report)?;
    write_pipeline_stage_manifest(
        &output_dir.join("PipelineStageManifest.json"),
        output_mesh_path,
        sfm_result,
        mesh_report,
        metadata,
    )?;
    Ok(())
}

fn write_reconstruction_report(
    path: &Path,
    output_mesh_path: &Path,
    sfm_result: &SfmResult,
    mesh_report: Option<&MeshGenerationReport>,
) -> Result<()> {
    let mut report = String::new();
    report.push_str("{\n");
    push_json_field(
        "output_mesh",
        &path_to_json_string(output_mesh_path),
        false,
        &mut report,
    );
    push_json_number("frame_count", sfm_result.frames.len(), false, &mut report);
    push_json_number(
        "pair_match_count",
        sfm_result.pair_matches.len(),
        false,
        &mut report,
    );
    push_json_number(
        "feature_track_count",
        sfm_result.feature_tracks.len(),
        false,
        &mut report,
    );
    push_json_number(
        "sparse_point_count",
        sfm_result.sparse_points.len(),
        false,
        &mut report,
    );
    push_json_number(
        "dense_depth_sample_count",
        sfm_result.dense_depth_samples.len(),
        false,
        &mut report,
    );
    push_json_number(
        "dense_depth_cell_count",
        sfm_result.dense_depth_grid.len(),
        false,
        &mut report,
    );
    push_json_number(
        "dense_point_count",
        sfm_result.dense_points.len(),
        false,
        &mut report,
    );
    push_json_number("point_budget", sfm_result.point_count, false, &mut report);
    push_json_number(
        "dense_point_budget",
        sfm_result.dense_point_count,
        false,
        &mut report,
    );
    push_json_number(
        "dense_depth_cell_budget",
        sfm_result.dense_depth_cell_count,
        false,
        &mut report,
    );
    push_json_float(
        "estimated_radius",
        sfm_result.estimated_radius,
        false,
        &mut report,
    );
    push_json_float(
        "reconstruction_quality",
        sfm_result.reconstruction_quality,
        false,
        &mut report,
    );
    push_json_float(
        "optimized_match_ratio",
        sfm_result.optimized_match_ratio,
        false,
        &mut report,
    );
    push_json_float(
        "mean_track_views",
        sfm_result.mean_track_views,
        false,
        &mut report,
    );
    push_json_float(
        "pose_stability",
        sfm_result.pose_stability,
        false,
        &mut report,
    );
    push_json_float(
        "track_consistency",
        sfm_result.track_consistency,
        false,
        &mut report,
    );
    push_json_float(
        "dense_depth_coverage",
        sfm_result.dense_depth_coverage,
        false,
        &mut report,
    );
    push_json_field(
        "dense_depth_candidate_summary",
        &json_dense_depth_candidate_summary(sfm_result),
        false,
        &mut report,
    );
    push_json_field(
        "dense_fusion_summary",
        &json_dense_fusion_summary(sfm_result),
        false,
        &mut report,
    );
    push_json_field(
        "bundle_adjustment_summary",
        &json_bundle_adjustment_summary(sfm_result),
        false,
        &mut report,
    );
    push_json_field(
        "pose_graph_summary",
        &json_pose_graph_summary(sfm_result),
        false,
        &mut report,
    );
    push_json_field(
        "track_graph_summary",
        &json_track_graph_summary(sfm_result),
        false,
        &mut report,
    );
    push_json_float(
        "average_aspect_ratio",
        sfm_result.average_aspect_ratio,
        false,
        &mut report,
    );
    push_json_float(
        "average_brightness",
        sfm_result.average_brightness,
        false,
        &mut report,
    );
    push_json_float(
        "feature_strength",
        sfm_result.feature_strength,
        false,
        &mut report,
    );
    push_json_field(
        "center_offset",
        &json_vec3(sfm_result.center_offset),
        false,
        &mut report,
    );
    push_json_field(
        "sparse_bounds",
        &format!(
            "{{\"min\":{},\"max\":{}}}",
            json_vec3(sfm_result.sparse_bounds.min),
            json_vec3(sfm_result.sparse_bounds.max)
        ),
        false,
        &mut report,
    );
    push_json_field(
        "dense_tsdf_summary",
        &json_dense_tsdf_summary(sfm_result),
        false,
        &mut report,
    );
    push_json_field(
        "dense_tsdf_mesh_summary",
        &json_dense_tsdf_mesh_summary(sfm_result),
        false,
        &mut report,
    );
    push_json_field(
        "runtime_mesh_summary",
        &json_runtime_mesh_summary(mesh_report),
        false,
        &mut report,
    );
    push_json_field(
        "mesh_prior_summary",
        &json_mesh_prior_summary(mesh_report),
        false,
        &mut report,
    );
    push_json_field(
        "dataset_regression_summary",
        &json_dataset_regression_summary(sfm_result, mesh_report),
        false,
        &mut report,
    );
    push_json_field(
        "dense_points",
        &json_dense_points(sfm_result),
        false,
        &mut report,
    );
    push_json_field("frames", &json_frames(sfm_result), false, &mut report);
    push_json_field(
        "camera_poses",
        &json_camera_poses(sfm_result),
        true,
        &mut report,
    );
    report.push_str("}\n");

    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(report.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn write_dataset_regression_summary(
    path: &Path,
    sfm_result: &SfmResult,
    mesh_report: Option<&MeshGenerationReport>,
) -> Result<()> {
    let summary = json_dataset_regression_summary(sfm_result, mesh_report);
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(summary.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn write_texture_diagnostic_maps(
    output_dir: &Path,
    mesh_report: Option<&MeshGenerationReport>,
) -> Result<()> {
    let Some(report) = mesh_report else {
        return Ok(());
    };
    if report.texture_width == 0 || report.texture_height == 0 {
        return Ok(());
    }
    write_pgm_luma8(
        &output_dir.join("TextureConfidenceMap.pgm"),
        report.texture_width,
        report.texture_height,
        &report.texture_confidence_map_luma8,
    )?;
    write_pgm_luma8(
        &output_dir.join("TextureVisibilityMap.pgm"),
        report.texture_width,
        report.texture_height,
        &report.texture_visibility_map_luma8,
    )?;
    write_texture_chart_stats_csv(&output_dir.join("TextureChartStats.csv"), report)?;
    Ok(())
}

fn write_texture_chart_stats_csv(path: &Path, report: &MeshGenerationReport) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "chart_id,texel_count,coverage_ratio,mean_luma,mean_confidence,mean_visibility"
    )?;
    for chart in &report.texture_chart_stats {
        writeln!(
            writer,
            "{},{},{:.6},{:.6},{:.6},{:.6}",
            chart.chart_id,
            chart.texel_count,
            chart.coverage_ratio,
            chart.mean_luma,
            chart.mean_confidence,
            chart.mean_visibility
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn write_pgm_luma8(path: &Path, width: u32, height: u32, data: &[u8]) -> Result<()> {
    let expected_len = (width as usize).saturating_mul(height as usize);
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "P5")?;
    writeln!(writer, "# AIHoloImager_rust texture diagnostic map")?;
    writeln!(writer, "{} {}", width, height)?;
    writeln!(writer, "255")?;
    if data.len() == expected_len {
        writer.write_all(data)?;
    } else {
        let fallback = vec![0_u8; expected_len];
        writer.write_all(&fallback)?;
    }
    writer.flush()?;
    Ok(())
}

fn write_pipeline_stage_manifest(
    path: &Path,
    output_mesh_path: &Path,
    sfm_result: &SfmResult,
    mesh_report: Option<&MeshGenerationReport>,
    metadata: Option<&PipelineRunMetadata>,
) -> Result<()> {
    let summary = compute_dataset_regression_summary(sfm_result, mesh_report);
    let output_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let full_cache_key = pipeline_cache_key_for_sfm_result(metadata, sfm_result);
    let sfm_stage = json_stage_manifest_entry(
        output_dir,
        "sfm",
        summary.sfm_status.as_str(),
        summary.sfm_score,
        &[
            ("frame_count", sfm_result.frames.len()),
            ("pair_match_count", sfm_result.pair_matches.len()),
            ("feature_track_count", sfm_result.feature_tracks.len()),
            ("sparse_point_count", sfm_result.sparse_points.len()),
        ],
        &[
            "SparsePoints.ply",
            "SfmFeatures.csv",
            "SfmMatches.csv",
            "SfmTracks.csv",
            "SfmSummary.json",
            "CameraPoses.csv",
            "SfmCheckpoint.json",
        ],
    );
    let dense_stage = json_stage_manifest_entry(
        output_dir,
        "dense_geometry",
        summary.dense_status.as_str(),
        summary.dense_score,
        &[
            (
                "dense_depth_sample_count",
                sfm_result.dense_depth_samples.len(),
            ),
            ("dense_depth_cell_count", sfm_result.dense_depth_grid.len()),
            ("dense_point_count", sfm_result.dense_points.len()),
        ],
        &[
            "DenseDepthCandidates.csv",
            "DenseDepthGrid.csv",
            "DensePoints.ply",
            "DenseGeometryCheckpoint.json",
            "DenseTsdfVoxels.csv",
        ],
    );
    let mesh_stage = json_stage_manifest_entry(
        output_dir,
        "surface_mesh",
        summary.mesh_status.as_str(),
        summary.mesh_score,
        &[
            ("tsdf_mesh_faces", summary.tsdf_mesh_faces),
            ("runtime_mesh_triangles", summary.runtime_mesh_triangles),
            (
                "runtime_mesh_final_component_count",
                summary.runtime_mesh_final_component_count,
            ),
        ],
        &["DenseTsdfSurface.ply", "DenseTsdfMesh.ply"],
    );
    let texture_stage = json_stage_manifest_entry(
        output_dir,
        "texture",
        summary.texture_status.as_str(),
        summary.texture_score,
        &[
            ("texture_width", summary.texture_width),
            ("texture_height", summary.texture_height),
        ],
        &[
            "Mesh.glb",
            "TextureConfidenceMap.pgm",
            "TextureVisibilityMap.pgm",
            "TextureChartStats.csv",
        ],
    );
    let reporting_stage = json_stage_manifest_entry(
        output_dir,
        "reporting",
        summary.overall_status.as_str(),
        summary.overall_score,
        &[
            ("failure_count", summary.failures.len()),
            ("warning_count", summary.warnings.len()),
        ],
        &["ReconstructionReport.json", "DatasetRegressionSummary.json"],
    );
    let resume_ready = sfm_stage.complete
        && dense_stage.complete
        && mesh_stage.complete
        && texture_stage.complete
        && reporting_stage.complete;
    let manifest = format!(
        "{{\"schema\":\"aiholoimager_rust.pipeline_stage_manifest.v1\",\"cache_key_ready\":true,\"resume_ready\":{},\"cache_key\":{},\"run_metadata\":{},\"input_frames\":{},\"output_mesh\":{},\"stages\":[{},{},{},{},{}]}}",
        resume_ready,
        json_cache_string(&full_cache_key),
        json_run_metadata(metadata),
        json_manifest_input_frames(sfm_result),
        path_to_json_string(output_mesh_path),
        sfm_stage.json,
        dense_stage.json,
        mesh_stage.json,
        texture_stage.json,
        reporting_stage.json,
    );
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(manifest.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    write_pipeline_stage_cache_plan(
        &output_dir.join("PipelineStageCachePlan.json"),
        output_mesh_path,
        metadata,
        &full_cache_key,
        &[
            (&sfm_stage, &[][..]),
            (&dense_stage, &["sfm"][..]),
            (&mesh_stage, &["sfm", "dense_geometry"][..]),
            (
                &texture_stage,
                &["sfm", "dense_geometry", "surface_mesh"][..],
            ),
            (
                &reporting_stage,
                &["sfm", "dense_geometry", "surface_mesh", "texture"][..],
            ),
        ],
        resume_ready,
    )?;
    Ok(())
}

fn write_pipeline_stage_cache_plan(
    path: &Path,
    output_mesh_path: &Path,
    metadata: Option<&PipelineRunMetadata>,
    full_cache_key: &str,
    stages: &[(&StageManifestEntry, &[&str])],
    full_resume_ready: bool,
) -> Result<()> {
    let base_cache_key = metadata
        .map(|metadata| {
            let empty_frames = Vec::new();
            pipeline_cache_key(Some(metadata), &empty_frames)
        })
        .unwrap_or_else(|| "metadata-unavailable".to_string());
    let mut json = format!(
        "{{\"schema\":\"aiholoimager_rust.pipeline_stage_cache_plan.v1\",\"cache_strategy\":\"full_pipeline_safe_skip_then_stage_checkpoints\",\"full_resume_ready\":{},\"output_mesh\":{},\"base_parameter_key\":\"{}\",\"stages\":[",
        full_resume_ready,
        path_to_json_string(output_mesh_path),
        escape_json(&base_cache_key)
    );
    for (index, (stage, dependencies)) in stages.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let stage_cache_key = stage_cache_key(&base_cache_key, stage);
        let checkpoint_ready = stage.complete;
        let reload_status = stage_reload_status(path, stage, full_cache_key);
        let reload_supported =
            matches!(reload_status, "restore_supported" | "validated_export_only");
        let _ = write!(
            json,
            "{{\"name\":\"{}\",\"cache_key\":\"{}\",\"dependencies\":{},\"complete\":{},\"checkpoint_ready\":{},\"reload_supported\":{},\"reload_status\":\"{}\",\"artifact_count\":{},\"missing_artifact_count\":{},\"stage_fingerprint\":\"{:016x}\"}}",
            escape_json(&stage.name),
            escape_json(&stage_cache_key),
            json_string_array(dependencies),
            stage.complete,
            checkpoint_ready,
            reload_supported,
            escape_json(reload_status),
            stage.artifact_count,
            stage.missing_count,
            stage.stage_fingerprint
        );
    }
    json.push_str("]}\n");
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(json.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn stage_reload_status(
    cache_plan_path: &Path,
    stage: &StageManifestEntry,
    full_cache_key: &str,
) -> &'static str {
    let output_dir = cache_plan_path.parent().unwrap_or_else(|| Path::new("."));
    match stage.name.as_str() {
        "sfm" => {
            let checkpoint_path = output_dir.join("SfmCheckpoint.json");
            if validate_sfm_checkpoint_export(&checkpoint_path, full_cache_key) {
                "restore_supported"
            } else {
                "checkpoint_invalid"
            }
        }
        "dense_geometry" => {
            let checkpoint_path = output_dir.join("DenseGeometryCheckpoint.json");
            if validate_dense_geometry_checkpoint_export(&checkpoint_path, full_cache_key) {
                "restore_supported"
            } else {
                "checkpoint_invalid"
            }
        }
        _ => "diagnostic_only",
    }
}

fn validate_sfm_checkpoint_export(path: &Path, full_cache_key: &str) -> bool {
    let Ok(checkpoint) = fs::read_to_string(path) else {
        return false;
    };
    checkpoint.contains("\"schema\": \"aiholoimager_rust.sfm_checkpoint.v1\"")
        && checkpoint.contains(&format!(
            "\"cache_key\": \"{}\"",
            escape_json(full_cache_key)
        ))
        && checkpoint.contains("\"frames\":")
        && checkpoint.contains("\"pair_matches\":")
        && checkpoint.contains("\"feature_tracks\":")
        && checkpoint.contains("\"camera_poses\":")
        && checkpoint.contains("\"metrics\":")
        && checkpoint.contains("\"restore_frames\":")
        && checkpoint.contains("\"restore_pair_matches\":")
        && checkpoint.contains("\"restore_feature_tracks\":")
        && checkpoint.contains("\"restore_sparse_points\":")
        && checkpoint.contains("\"restore_dense_depth_samples\":")
        && checkpoint.contains("\"restore_dense_depth_grid\":")
        && checkpoint.contains("\"restore_dense_points\":")
}

fn validate_dense_geometry_checkpoint_export(path: &Path, full_cache_key: &str) -> bool {
    let Ok(checkpoint) = fs::read_to_string(path) else {
        return false;
    };
    checkpoint.contains("\"schema\": \"aiholoimager_rust.dense_geometry_checkpoint.v1\"")
        && checkpoint.contains(&format!(
            "\"cache_key\": \"{}\"",
            escape_json(full_cache_key)
        ))
        && checkpoint.contains("\"dense_depth_samples\":")
        && checkpoint.contains("\"dense_depth_grid\":")
        && checkpoint.contains("\"dense_points\":")
        && checkpoint.contains("\"metrics\":")
}

#[derive(Debug, Clone)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self, label: &str) -> Result<&BTreeMap<String, JsonValue>> {
        self.as_object_ref()
            .ok_or_else(|| Error::Argument(format!("{label} must be a JSON object.")))
    }

    fn as_object_ref(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(value) => Some(value),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(value) => Some(value),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        let value = self.as_f64()?;
        if !value.is_finite() || value < 0.0 || value.fract().abs() > 1e-6 {
            return None;
        }
        Some(value as usize)
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    input: &'a [u8],
    cursor: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input: input.as_bytes(),
            cursor: 0,
        }
    }

    fn parse(mut self) -> Result<JsonValue> {
        let value = self.parse_value()?;
        self.skip_ws();
        if self.cursor != self.input.len() {
            return Err(self.error("Unexpected trailing JSON data."));
        }
        Ok(value)
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonValue::Number),
            _ => Err(self.error("Expected a JSON value.")),
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.expect_byte(b'{')?;
        let mut object = BTreeMap::new();
        self.skip_ws();
        if self.consume_byte(b'}') {
            return Ok(JsonValue::Object(object));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let value = self.parse_value()?;
            object.insert(key, value);
            self.skip_ws();
            if self.consume_byte(b'}') {
                break;
            }
            self.expect_byte(b',')?;
        }
        Ok(JsonValue::Object(object))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.expect_byte(b'[')?;
        let mut values = Vec::new();
        self.skip_ws();
        if self.consume_byte(b']') {
            return Ok(JsonValue::Array(values));
        }
        loop {
            values.push(self.parse_value()?);
            self.skip_ws();
            if self.consume_byte(b']') {
                break;
            }
            self.expect_byte(b',')?;
        }
        Ok(JsonValue::Array(values))
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect_byte(b'"')?;
        let mut bytes = Vec::new();
        loop {
            let start = self.cursor;
            while let Some(byte) = self.peek() {
                if byte == b'"' || byte == b'\\' {
                    break;
                }
                self.cursor += 1;
            }
            bytes.extend_from_slice(&self.input[start..self.cursor]);
            let Some(byte) = self.next() else {
                return Err(self.error("Unterminated JSON string."));
            };
            match byte {
                b'"' => {
                    return String::from_utf8(bytes)
                        .map_err(|_| self.error("Invalid UTF-8 JSON string."));
                }
                b'\\' => {
                    let escaped = self
                        .next()
                        .ok_or_else(|| self.error("Unterminated JSON escape."))?;
                    match escaped {
                        b'"' => bytes.push(b'"'),
                        b'\\' => bytes.push(b'\\'),
                        b'/' => bytes.push(b'/'),
                        b'b' => bytes.push(0x08),
                        b'f' => bytes.push(0x0c),
                        b'n' => bytes.push(b'\n'),
                        b'r' => bytes.push(b'\r'),
                        b't' => bytes.push(b'\t'),
                        b'u' => {
                            let mut encoded = [0_u8; 4];
                            let encoded = self.parse_unicode_escape()?.encode_utf8(&mut encoded);
                            bytes.extend_from_slice(encoded.as_bytes());
                        }
                        _ => return Err(self.error("Unsupported JSON escape.")),
                    }
                }
                _ => unreachable!("string scanner should stop only on quote or escape"),
            }
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char> {
        let mut code = 0_u32;
        for _ in 0..4 {
            let byte = self
                .next()
                .ok_or_else(|| self.error("Unterminated unicode escape."))?;
            code = (code << 4)
                | match byte {
                    b'0'..=b'9' => (byte - b'0') as u32,
                    b'a'..=b'f' => (byte - b'a' + 10) as u32,
                    b'A'..=b'F' => (byte - b'A' + 10) as u32,
                    _ => return Err(self.error("Invalid unicode escape.")),
                };
        }
        char::from_u32(code).ok_or_else(|| self.error("Invalid unicode scalar."))
    }

    fn parse_number(&mut self) -> Result<f64> {
        let start = self.cursor;
        if self.peek() == Some(b'-') {
            self.cursor += 1;
        }
        self.consume_digits();
        if self.peek() == Some(b'.') {
            self.cursor += 1;
            self.consume_digits();
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.cursor += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.cursor += 1;
            }
            self.consume_digits();
        }
        let raw = std::str::from_utf8(&self.input[start..self.cursor])
            .map_err(|_| self.error("Invalid number encoding."))?;
        raw.parse::<f64>()
            .map_err(|_| self.error("Invalid JSON number."))
    }

    fn consume_digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.cursor += 1;
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<()> {
        if self.input.get(self.cursor..self.cursor + literal.len()) == Some(literal) {
            self.cursor += literal.len();
            Ok(())
        } else {
            Err(self.error("Unexpected JSON literal."))
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        if self.consume_byte(expected) {
            Ok(())
        } else {
            Err(self.error(&format!("Expected '{}'.", expected as char)))
        }
    }

    fn consume_byte(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.cursor += 1;
            true
        } else {
            false
        }
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.cursor += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.cursor).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.cursor += 1;
        Some(byte)
    }

    fn error(&self, message: &str) -> Error {
        Error::Argument(format!("{message} at byte {}", self.cursor))
    }
}

pub fn load_sfm_checkpoint_json(
    path: &Path,
    expected_cache_key: &str,
    delight_enabled: bool,
) -> Result<SfmResult> {
    let checkpoint = fs::read_to_string(path)?;
    let root = JsonParser::new(&checkpoint).parse()?;
    let root = root.as_object("SfmCheckpoint root")?;
    let schema = root
        .get("schema")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| Error::Argument("SfmCheckpoint.json is missing schema.".to_string()))?;
    if schema != "aiholoimager_rust.sfm_checkpoint.v1" {
        return Err(Error::Argument(format!(
            "Unsupported SfmCheckpoint schema {schema}."
        )));
    }
    let cache_key = root
        .get("cache_key")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| Error::Argument("SfmCheckpoint.json is missing cache_key.".to_string()))?;
    if cache_key != expected_cache_key {
        return Err(Error::Argument(format!(
            "SfmCheckpoint cache key mismatch: expected {expected_cache_key}, got {cache_key}."
        )));
    }

    let frames = parse_restore_frames(required_array(root, "restore_frames")?)?;
    let pair_matches = parse_restore_pair_matches(required_array(root, "restore_pair_matches")?)?;
    let feature_tracks =
        parse_restore_feature_tracks(required_array(root, "restore_feature_tracks")?)?;
    let camera_poses = parse_camera_poses(required_array(root, "camera_poses")?)?;
    let sparse_points =
        parse_restore_sparse_points(required_array(root, "restore_sparse_points")?)?;
    let dense_depth_samples =
        parse_restore_dense_depth_samples(required_array(root, "restore_dense_depth_samples")?)?;
    let dense_depth_grid =
        parse_restore_dense_depth_grid(required_array(root, "restore_dense_depth_grid")?)?;
    let dense_points = parse_restore_dense_points(required_array(root, "restore_dense_points")?)?;
    let metrics = root
        .get("metrics")
        .and_then(JsonValue::as_object_ref)
        .ok_or_else(|| Error::Argument("SfmCheckpoint.json is missing metrics.".to_string()))?;
    let sparse_bounds = parse_sparse_bounds(root.get("sparse_bounds"))?;

    Ok(build_restored_sfm_result(
        frames,
        pair_matches,
        feature_tracks,
        camera_poses,
        sparse_points,
        dense_depth_samples,
        dense_depth_grid,
        dense_points,
        sparse_bounds,
        metrics,
        delight_enabled,
    ))
}

pub fn load_dense_geometry_checkpoint_json(
    path: &Path,
    expected_cache_key: &str,
) -> Result<DenseGeometryCheckpoint> {
    let checkpoint = fs::read_to_string(path)?;
    let root = JsonParser::new(&checkpoint).parse()?;
    let root = root.as_object("DenseGeometryCheckpoint root")?;
    let schema = root
        .get("schema")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            Error::Argument("DenseGeometryCheckpoint.json is missing schema.".to_string())
        })?;
    if schema != "aiholoimager_rust.dense_geometry_checkpoint.v1" {
        return Err(Error::Argument(format!(
            "Unsupported DenseGeometryCheckpoint schema {schema}."
        )));
    }
    let cache_key = root
        .get("cache_key")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            Error::Argument("DenseGeometryCheckpoint.json is missing cache_key.".to_string())
        })?;
    if cache_key != expected_cache_key {
        return Err(Error::Argument(format!(
            "DenseGeometryCheckpoint cache key mismatch: expected {expected_cache_key}, got {cache_key}."
        )));
    }

    let dense_depth_samples =
        parse_restore_dense_depth_samples(required_array(root, "dense_depth_samples")?)?;
    let dense_depth_grid =
        parse_restore_dense_depth_grid(required_array(root, "dense_depth_grid")?)?;
    let dense_points = parse_restore_dense_points(required_array(root, "dense_points")?)?;
    let metrics = root
        .get("metrics")
        .and_then(JsonValue::as_object_ref)
        .ok_or_else(|| {
            Error::Argument("DenseGeometryCheckpoint.json is missing metrics.".to_string())
        })?;

    Ok(DenseGeometryCheckpoint {
        dense_depth_samples,
        dense_depth_grid,
        dense_points,
        dense_depth_coverage: json_metric(metrics, "dense_depth_coverage").unwrap_or(0.0),
        dense_depth_candidate_metrics: DenseDepthCandidateMetrics {
            candidate_count: json_metric_usize(metrics, "dense_candidate_count").unwrap_or(0),
            mean_consistency: json_metric(metrics, "dense_candidate_mean_consistency")
                .unwrap_or(0.0),
            cross_view_candidate_ratio: json_metric(metrics, "dense_candidate_cross_view_ratio")
                .unwrap_or(0.0),
            weak_candidate_ratio: json_metric(metrics, "dense_candidate_weak_ratio").unwrap_or(0.0),
        },
        dense_fusion_metrics: DenseFusionMetrics {
            group_count: json_metric_usize(metrics, "dense_fusion_group_count").unwrap_or(0),
            cross_view_group_ratio: json_metric(metrics, "dense_fusion_cross_view_ratio")
                .unwrap_or(0.0),
            track_aware_group_ratio: json_metric(metrics, "dense_fusion_track_aware_ratio")
                .unwrap_or(0.0),
            mean_group_consistency: json_metric(metrics, "dense_fusion_mean_consistency")
                .unwrap_or(0.0),
            weak_group_ratio: json_metric(metrics, "dense_fusion_weak_group_ratio").unwrap_or(0.0),
        },
    })
}

pub fn apply_dense_geometry_checkpoint(
    sfm_result: &mut SfmResult,
    checkpoint: DenseGeometryCheckpoint,
) {
    sfm_result.dense_depth_samples = checkpoint.dense_depth_samples;
    sfm_result.dense_depth_grid = checkpoint.dense_depth_grid;
    sfm_result.dense_points = checkpoint.dense_points;
    sfm_result.dense_depth_coverage = checkpoint.dense_depth_coverage;
    sfm_result.dense_depth_candidate_metrics = checkpoint.dense_depth_candidate_metrics;
    sfm_result.dense_fusion_metrics = checkpoint.dense_fusion_metrics;
    sfm_result.dense_point_count = sfm_result.dense_points.len().min(262_144);
    sfm_result.dense_depth_cell_count = sfm_result.dense_depth_grid.len().min(262_144);
}

fn required_array<'a>(
    object: &'a BTreeMap<String, JsonValue>,
    field: &str,
) -> Result<&'a [JsonValue]> {
    object
        .get(field)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| Error::Argument(format!("SfmCheckpoint.json is missing array {field}.")))
}

fn required_object<'a>(
    object: &'a BTreeMap<String, JsonValue>,
    field: &str,
) -> Result<&'a BTreeMap<String, JsonValue>> {
    object
        .get(field)
        .and_then(JsonValue::as_object_ref)
        .ok_or_else(|| Error::Argument(format!("SfmCheckpoint object is missing {field}.")))
}

fn required_string(object: &BTreeMap<String, JsonValue>, field: &str) -> Result<String> {
    object
        .get(field)
        .and_then(JsonValue::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| Error::Argument(format!("SfmCheckpoint object is missing string {field}.")))
}

fn required_f32(object: &BTreeMap<String, JsonValue>, field: &str) -> Result<f32> {
    object
        .get(field)
        .and_then(JsonValue::as_f64)
        .map(|value| value as f32)
        .ok_or_else(|| Error::Argument(format!("SfmCheckpoint object is missing number {field}.")))
}

fn optional_f32(object: &BTreeMap<String, JsonValue>, field: &str) -> Option<f32> {
    object
        .get(field)
        .and_then(JsonValue::as_f64)
        .map(|value| value as f32)
}

fn optional_bool(object: &BTreeMap<String, JsonValue>, field: &str) -> Option<bool> {
    object.get(field).and_then(JsonValue::as_bool)
}

fn required_usize(object: &BTreeMap<String, JsonValue>, field: &str) -> Result<usize> {
    object
        .get(field)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| Error::Argument(format!("SfmCheckpoint object is missing integer {field}.")))
}

fn required_u32(object: &BTreeMap<String, JsonValue>, field: &str) -> Result<u32> {
    let value = required_usize(object, field)?;
    u32::try_from(value)
        .map_err(|_| Error::Argument(format!("SfmCheckpoint integer {field} exceeds u32.")))
}

fn optional_usize(object: &BTreeMap<String, JsonValue>, field: &str) -> Result<Option<usize>> {
    match object.get(field) {
        Some(JsonValue::Null) | None => Ok(None),
        Some(value) => value.as_usize().map(Some).ok_or_else(|| {
            Error::Argument(format!(
                "SfmCheckpoint field {field} must be integer or null."
            ))
        }),
    }
}

fn optional_string(object: &BTreeMap<String, JsonValue>, field: &str) -> Option<String> {
    object
        .get(field)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
}

fn optional_static_string(
    object: &BTreeMap<String, JsonValue>,
    field: &str,
) -> Option<&'static str> {
    optional_string(object, field).map(|value| String::leak(value) as &'static str)
}

fn required_vec2(object: &BTreeMap<String, JsonValue>, field: &str) -> Result<[f32; 2]> {
    let values = object
        .get(field)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| Error::Argument(format!("SfmCheckpoint object is missing vec2 {field}.")))?;
    parse_vec2(values, field)
}

fn required_vec3(object: &BTreeMap<String, JsonValue>, field: &str) -> Result<[f32; 3]> {
    let values = object
        .get(field)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| Error::Argument(format!("SfmCheckpoint object is missing vec3 {field}.")))?;
    parse_vec3(values, field)
}

fn parse_vec2(values: &[JsonValue], label: &str) -> Result<[f32; 2]> {
    if values.len() != 2 {
        return Err(Error::Argument(format!("{label} must contain 2 numbers.")));
    }
    Ok([
        values[0]
            .as_f64()
            .ok_or_else(|| Error::Argument(format!("{label}[0] must be numeric.")))? as f32,
        values[1]
            .as_f64()
            .ok_or_else(|| Error::Argument(format!("{label}[1] must be numeric.")))? as f32,
    ])
}

fn parse_vec3(values: &[JsonValue], label: &str) -> Result<[f32; 3]> {
    if values.len() != 3 {
        return Err(Error::Argument(format!("{label} must contain 3 numbers.")));
    }
    Ok([
        values[0]
            .as_f64()
            .ok_or_else(|| Error::Argument(format!("{label}[0] must be numeric.")))? as f32,
        values[1]
            .as_f64()
            .ok_or_else(|| Error::Argument(format!("{label}[1] must be numeric.")))? as f32,
        values[2]
            .as_f64()
            .ok_or_else(|| Error::Argument(format!("{label}[2] must be numeric.")))? as f32,
    ])
}

fn parse_descriptor(values: &[JsonValue]) -> Result<Descriptor> {
    if values.len() != 25 {
        return Err(Error::Argument(
            "SfmCheckpoint descriptor must contain 25 numbers.".to_string(),
        ));
    }
    let mut descriptor = [0.0_f32; 25];
    for (index, value) in values.iter().enumerate() {
        descriptor[index] = value
            .as_f64()
            .ok_or_else(|| Error::Argument(format!("Descriptor value {index} must be numeric.")))?
            as f32;
    }
    Ok(Descriptor { values: descriptor })
}

fn parse_restore_frames(values: &[JsonValue]) -> Result<Vec<FrameInfo>> {
    let mut frames = Vec::with_capacity(values.len());
    for value in values {
        let frame = value.as_object("restore_frames[]")?;
        let intrinsics = required_object(frame, "intrinsics")?;
        let features = frame
            .get("features")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| Error::Argument("restore frame is missing features.".to_string()))?;
        let mut parsed_features = Vec::with_capacity(features.len());
        for feature in features {
            let feature = feature.as_object("feature")?;
            let keypoint = required_object(feature, "keypoint")?;
            let descriptor_values = feature
                .get("descriptor")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| Error::Argument("feature is missing descriptor.".to_string()))?;
            parsed_features.push(Feature {
                keypoint: Keypoint {
                    x: required_f32(keypoint, "x")?,
                    y: required_f32(keypoint, "y")?,
                    response: required_f32(keypoint, "response")?,
                },
                descriptor: parse_descriptor(descriptor_values)?,
                color: required_vec3(feature, "color")?,
            });
        }
        frames.push(FrameInfo {
            path: PathBuf::from(required_string(frame, "path")?),
            frame_index: required_usize(frame, "frame_index")?,
            width: required_u32(frame, "width")?,
            height: required_u32(frame, "height")?,
            intrinsics: CameraIntrinsics {
                focal_x: required_f32(intrinsics, "focal_x")?,
                focal_y: required_f32(intrinsics, "focal_y")?,
                principal_x: required_f32(intrinsics, "principal_x")?,
                principal_y: required_f32(intrinsics, "principal_y")?,
                source: parse_camera_intrinsics_source(intrinsics)?,
                confidence: optional_f32(intrinsics, "confidence").unwrap_or(0.35),
                sensor_diagonal_mm: optional_f32(intrinsics, "sensor_diagonal_mm"),
                camera_make: optional_static_string(intrinsics, "camera_make"),
                camera_model: optional_static_string(intrinsics, "camera_model"),
                radial_k1: optional_f32(intrinsics, "radial_k1").unwrap_or(0.0),
                radial_k2: optional_f32(intrinsics, "radial_k2").unwrap_or(0.0),
            },
            used_external_features: optional_bool(frame, "used_external_features").unwrap_or(false),
            average_luma: required_f32(frame, "average_luma")?,
            contrast: required_f32(frame, "contrast")?,
            edge_density: required_f32(frame, "edge_density")?,
            average_color: required_vec3(frame, "average_color")?,
            features: parsed_features,
        });
    }
    Ok(frames)
}

fn parse_camera_intrinsics_source(
    intrinsics: &BTreeMap<String, JsonValue>,
) -> Result<CameraIntrinsicsSource> {
    let Some(source) = optional_string(intrinsics, "source") else {
        return Ok(CameraIntrinsicsSource::DefaultEstimate);
    };
    CameraIntrinsicsSource::from_str(&source).ok_or_else(|| {
        Error::Argument(format!(
            "Unsupported camera intrinsics source '{source}' in checkpoint."
        ))
    })
}

fn parse_restore_pair_matches(values: &[JsonValue]) -> Result<Vec<FramePairMatch>> {
    let mut pairs = Vec::with_capacity(values.len());
    for value in values {
        let pair = value.as_object("restore_pair_matches[]")?;
        let matches = pair
            .get("matches")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| Error::Argument("pair match is missing matches.".to_string()))?;
        let mut parsed_matches = Vec::with_capacity(matches.len());
        for matched in matches {
            let matched = matched.as_object("match")?;
            parsed_matches.push(Match {
                source_feature: required_usize(matched, "source_feature")?,
                target_feature: required_usize(matched, "target_feature")?,
                score: required_f32(matched, "score")?,
            });
        }
        pairs.push(FramePairMatch {
            source_frame: required_usize(pair, "source_frame")?,
            target_frame: required_usize(pair, "target_frame")?,
            matches: parsed_matches,
            mean_score: required_f32(pair, "mean_score")?,
            inlier_ratio: required_f32(pair, "inlier_ratio")?,
            mean_motion: required_vec2(pair, "mean_motion")?,
            used_external_matches: optional_bool(pair, "used_external_matches").unwrap_or(false),
        });
    }
    Ok(pairs)
}

fn parse_restore_feature_tracks(values: &[JsonValue]) -> Result<Vec<FeatureTrack>> {
    let mut tracks = Vec::with_capacity(values.len());
    for value in values {
        let track = value.as_object("restore_feature_tracks[]")?;
        let observations = track
            .get("observations")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| Error::Argument("feature track is missing observations.".to_string()))?;
        let mut parsed_observations = Vec::with_capacity(observations.len());
        for observation in observations {
            let observation = observation.as_object("observation")?;
            parsed_observations.push(FeatureObservation {
                frame_index: required_usize(observation, "frame_index")?,
                feature_index: required_usize(observation, "feature_index")?,
            });
        }
        tracks.push(FeatureTrack {
            observations: parsed_observations,
            mean_score: required_f32(track, "mean_score")?,
        });
    }
    Ok(tracks)
}

fn parse_camera_poses(values: &[JsonValue]) -> Result<Vec<CameraPose>> {
    let mut poses = Vec::with_capacity(values.len());
    for value in values {
        let pose = value.as_object("camera_poses[]")?;
        poses.push(CameraPose {
            translation: required_vec3(pose, "translation")?,
            yaw_radians: required_f32(pose, "yaw_radians")?,
        });
    }
    Ok(poses)
}

fn parse_restore_sparse_points(values: &[JsonValue]) -> Result<Vec<SparsePoint>> {
    let mut points = Vec::with_capacity(values.len());
    for value in values {
        let point = value.as_object("restore_sparse_points[]")?;
        points.push(SparsePoint {
            position: required_vec3(point, "position")?,
            confidence: required_f32(point, "confidence")?,
            view_count: required_u32(point, "view_count")?,
            color: required_vec3(point, "color")?,
            view_direction: required_vec3(point, "view_direction")?,
            depth_hint: required_f32(point, "depth_hint")?,
            depth_tolerance: required_f32(point, "depth_tolerance")?,
            reprojection_error: required_f32(point, "reprojection_error")?,
            track_quality: required_f32(point, "track_quality")?,
        });
    }
    Ok(points)
}

fn parse_restore_dense_depth_samples(values: &[JsonValue]) -> Result<Vec<DenseDepthSample>> {
    let mut samples = Vec::with_capacity(values.len());
    for value in values {
        let sample = value.as_object("restore_dense_depth_samples[]")?;
        samples.push(DenseDepthSample {
            frame_index: required_usize(sample, "frame_index")?,
            uv: required_vec2(sample, "uv")?,
            depth: required_f32(sample, "depth")?,
            confidence: required_f32(sample, "confidence")?,
            color: required_vec3(sample, "color")?,
            track_index: optional_usize(sample, "track_index")?,
            propagated_support_ratio: required_f32(sample, "propagated_support_ratio")?,
        });
    }
    Ok(samples)
}

fn parse_restore_dense_depth_grid(values: &[JsonValue]) -> Result<Vec<DenseDepthCell>> {
    let mut cells = Vec::with_capacity(values.len());
    for value in values {
        let cell = value.as_object("restore_dense_depth_grid[]")?;
        cells.push(DenseDepthCell {
            frame_index: required_usize(cell, "frame_index")?,
            grid_x: required_u32(cell, "grid_x")?,
            grid_y: required_u32(cell, "grid_y")?,
            depth: required_f32(cell, "depth")?,
            confidence: required_f32(cell, "confidence")?,
            color: required_vec3(cell, "color")?,
            observed_weight: required_f32(cell, "observed_weight")?,
            propagated_weight: required_f32(cell, "propagated_weight")?,
        });
    }
    Ok(cells)
}

fn parse_restore_dense_points(values: &[JsonValue]) -> Result<Vec<DensePoint>> {
    let mut points = Vec::with_capacity(values.len());
    for value in values {
        let point = value.as_object("restore_dense_points[]")?;
        points.push(DensePoint {
            position: required_vec3(point, "position")?,
            confidence: required_f32(point, "confidence")?,
            supporting_views: required_u32(point, "supporting_views")?,
            color: required_vec3(point, "color")?,
            normal_hint: required_vec3(point, "normal_hint")?,
            depth_variance: required_f32(point, "depth_variance")?,
            propagated_support_ratio: required_f32(point, "propagated_support_ratio")?,
        });
    }
    Ok(points)
}

fn parse_sparse_bounds(value: Option<&JsonValue>) -> Result<BoundingBox> {
    let Some(value) = value else {
        return Ok(BoundingBox {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        });
    };
    let bounds = value.as_object("sparse_bounds")?;
    Ok(BoundingBox {
        min: required_vec3(bounds, "min")?,
        max: required_vec3(bounds, "max")?,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_restored_sfm_result(
    frames: Vec<FrameInfo>,
    pair_matches: Vec<FramePairMatch>,
    feature_tracks: Vec<FeatureTrack>,
    camera_poses: Vec<CameraPose>,
    sparse_points: Vec<SparsePoint>,
    dense_depth_samples: Vec<DenseDepthSample>,
    dense_depth_grid: Vec<DenseDepthCell>,
    dense_points: Vec<DensePoint>,
    sparse_bounds: BoundingBox,
    metrics: &BTreeMap<String, JsonValue>,
    delight_enabled: bool,
) -> SfmResult {
    let frame_count = frames.len().max(1);
    let total_keypoints: usize = frames.iter().map(|frame| frame.features.len()).sum();
    let average_aspect_ratio = frames
        .iter()
        .map(|frame| frame.width as f32 / frame.height.max(1) as f32)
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
    let optimized_match_ratio =
        json_metric(metrics, "optimized_match_ratio").unwrap_or_else(|| {
            if pair_matches.is_empty() {
                0.0
            } else {
                pair_matches
                    .iter()
                    .map(|pair| pair.inlier_ratio)
                    .sum::<f32>()
                    / pair_matches.len() as f32
            }
        });
    let mean_track_views = json_metric(metrics, "mean_track_views").unwrap_or_else(|| {
        if sparse_points.is_empty() {
            0.0
        } else {
            sparse_points
                .iter()
                .map(|point| point.view_count as f32)
                .sum::<f32>()
                / sparse_points.len() as f32
        }
    });
    let pose_stability = json_metric(metrics, "pose_stability").unwrap_or_else(|| {
        if camera_poses.len() <= 1 {
            1.0
        } else {
            let span = camera_poses
                .windows(2)
                .map(|pair| {
                    let delta = [
                        pair[1].translation[0] - pair[0].translation[0],
                        pair[1].translation[1] - pair[0].translation[1],
                        pair[1].translation[2] - pair[0].translation[2],
                    ];
                    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
                })
                .sum::<f32>()
                / (camera_poses.len() - 1) as f32;
            (1.0 - span / 1.5).clamp(0.0, 1.0)
        }
    });
    let track_consistency = json_metric(metrics, "track_consistency").unwrap_or_else(|| {
        if feature_tracks.is_empty() {
            0.0
        } else {
            feature_tracks
                .iter()
                .map(|track| {
                    (track.mean_score * 0.65 + (track.observations.len() as f32 / 4.0) * 0.35)
                        .clamp(0.0, 1.0)
                })
                .sum::<f32>()
                / feature_tracks.len() as f32
        }
    });
    let dense_depth_coverage = if frames.is_empty() {
        0.0
    } else {
        (dense_depth_grid.len() as f32 / (frames.len() as f32 * 64.0 * 64.0)).clamp(0.0, 1.0)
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
    let reconstruction_quality =
        json_metric(metrics, "reconstruction_quality").unwrap_or_else(|| {
            ((sparse_points.len() as f32 / 512.0) * 0.28
                + (dense_points.len() as f32 / 4096.0).clamp(0.0, 1.0) * 0.12
                + mean_match_score * 0.35
                + optimized_match_ratio * 0.16
                + (mean_track_views / 4.0).clamp(0.0, 1.0) * 0.05
                + dense_depth_coverage * 0.03
                + pose_stability * 0.025
                + track_consistency * 0.025)
                .clamp(0.0, 1.0)
        });

    let pose_graph_loop_edge_count = pair_matches
        .iter()
        .filter(|pair| pair.target_frame.saturating_sub(pair.source_frame) > 1)
        .count();
    let track_graph_track_count = feature_tracks.len();
    let track_graph_mean_observation_count = if feature_tracks.is_empty() {
        0.0
    } else {
        feature_tracks
            .iter()
            .map(|track| track.observations.len() as f32)
            .sum::<f32>()
            / feature_tracks.len() as f32
    };
    let track_graph_long_track_ratio = if feature_tracks.is_empty() {
        0.0
    } else {
        feature_tracks
            .iter()
            .filter(|track| track.observations.len() >= 4)
            .count() as f32
            / feature_tracks.len() as f32
    };
    let track_graph_mean_track_score = if feature_tracks.is_empty() {
        0.0
    } else {
        feature_tracks
            .iter()
            .map(|track| track.mean_score)
            .sum::<f32>()
            / feature_tracks.len() as f32
    };

    SfmResult {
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
        dense_depth_candidate_metrics: DenseDepthCandidateMetrics {
            candidate_count: 0,
            mean_consistency: 0.0,
            cross_view_candidate_ratio: 0.0,
            weak_candidate_ratio: 0.0,
        },
        dense_fusion_metrics: DenseFusionMetrics {
            group_count: 0,
            cross_view_group_ratio: 0.0,
            track_aware_group_ratio: 0.0,
            mean_group_consistency: 0.0,
            weak_group_ratio: 0.0,
        },
        pose_graph_metrics: PoseGraphMetrics {
            edge_count: 0,
            sequential_edge_count: 0,
            loop_edge_count: pose_graph_loop_edge_count,
            weak_loop_edge_ratio: 0.0,
            cycle_count: 0,
            weak_cycle_ratio: 0.0,
            mean_cycle_residual: 0.0,
            mean_constraint_confidence: 0.0,
            mean_constraint_residual: 0.0,
            max_constraint_residual: 0.0,
            frame_coverage_ratio: 0.0,
        },
        track_graph_metrics: TrackGraphMetrics {
            track_count: track_graph_track_count,
            mean_observation_count: track_graph_mean_observation_count,
            long_track_ratio: track_graph_long_track_ratio,
            weak_track_ratio: 0.0,
            mean_track_score: track_graph_mean_track_score,
            mean_management_score: 0.0,
            frame_coverage_ratio: 0.0,
        },
        ba_metrics: BundleAdjustmentMetrics {
            before_mean_reprojection_error: json_metric(metrics, "ba_before_error").unwrap_or(0.0),
            after_mean_reprojection_error: json_metric(metrics, "ba_after_error").unwrap_or(0.0),
            before_mean_track_quality: 0.0,
            after_mean_track_quality: 0.0,
            before_mean_depth_tolerance: 0.0,
            after_mean_depth_tolerance: 0.0,
            point_count_before: point_count,
            point_count_after: point_count,
            reprojection_improvement: 0.0,
            track_quality_improvement: 0.0,
        },
    }
}

fn json_metric(metrics: &BTreeMap<String, JsonValue>, field: &str) -> Option<f32> {
    metrics
        .get(field)
        .and_then(JsonValue::as_f64)
        .map(|value| value as f32)
}

fn json_metric_usize(metrics: &BTreeMap<String, JsonValue>, field: &str) -> Option<usize> {
    metrics.get(field).and_then(JsonValue::as_usize)
}

fn write_sparse_points_ply(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "ply")?;
    writeln!(writer, "format ascii 1.0")?;
    writeln!(writer, "comment AIHoloImager_rust sparse points")?;
    writeln!(writer, "element vertex {}", sfm_result.sparse_points.len())?;
    writeln!(writer, "property float x")?;
    writeln!(writer, "property float y")?;
    writeln!(writer, "property float z")?;
    writeln!(writer, "property uchar red")?;
    writeln!(writer, "property uchar green")?;
    writeln!(writer, "property uchar blue")?;
    writeln!(writer, "property float confidence")?;
    writeln!(writer, "property uchar view_count")?;
    writeln!(writer, "property float reprojection_error")?;
    writeln!(writer, "property float track_quality")?;
    writeln!(writer, "end_header")?;

    for point in &sfm_result.sparse_points {
        writeln!(
            writer,
            "{:.6} {:.6} {:.6} {} {} {} {:.6} {} {:.6} {:.6}",
            point.position[0],
            point.position[1],
            point.position[2],
            to_color_u8(point.color[0]),
            to_color_u8(point.color[1]),
            to_color_u8(point.color[2]),
            point.confidence,
            point.view_count.min(u8::MAX as u32),
            point.reprojection_error,
            point.track_quality
        )?;
    }

    writer.flush()?;
    Ok(())
}

fn write_dense_points_ply(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "ply")?;
    writeln!(writer, "format ascii 1.0")?;
    writeln!(
        writer,
        "comment AIHoloImager_rust fused dense support points"
    )?;
    writeln!(writer, "element vertex {}", sfm_result.dense_points.len())?;
    writeln!(writer, "property float x")?;
    writeln!(writer, "property float y")?;
    writeln!(writer, "property float z")?;
    writeln!(writer, "property uchar red")?;
    writeln!(writer, "property uchar green")?;
    writeln!(writer, "property uchar blue")?;
    writeln!(writer, "property float confidence")?;
    writeln!(writer, "property uchar supporting_views")?;
    writeln!(writer, "property float depth_variance")?;
    writeln!(writer, "property float propagated_support_ratio")?;
    writeln!(writer, "property float normal_x")?;
    writeln!(writer, "property float normal_y")?;
    writeln!(writer, "property float normal_z")?;
    writeln!(writer, "end_header")?;

    for point in &sfm_result.dense_points {
        writeln!(
            writer,
            "{:.6} {:.6} {:.6} {} {} {} {:.6} {} {:.6} {:.6} {:.6} {:.6} {:.6}",
            point.position[0],
            point.position[1],
            point.position[2],
            to_color_u8(point.color[0]),
            to_color_u8(point.color[1]),
            to_color_u8(point.color[2]),
            point.confidence,
            point.supporting_views.min(u8::MAX as u32),
            point.depth_variance,
            point.propagated_support_ratio,
            point.normal_hint[0],
            point.normal_hint[1],
            point.normal_hint[2]
        )?;
    }

    writer.flush()?;
    Ok(())
}

fn write_camera_poses_csv(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "frame_index,tx,ty,tz,yaw_radians")?;
    for (frame, pose) in sfm_result.frames.iter().zip(sfm_result.camera_poses.iter()) {
        writeln!(
            writer,
            "{},{:.6},{:.6},{:.6},{:.6}",
            frame.frame_index,
            pose.translation[0],
            pose.translation[1],
            pose.translation[2],
            pose.yaw_radians
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn write_sfm_features_csv(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    write!(
        writer,
        "frame_index,feature_index,used_external_features,x,y,response,r,g,b"
    )?;
    for descriptor_index in 0..25 {
        write!(writer, ",d{descriptor_index}")?;
    }
    writeln!(writer)?;

    for frame in &sfm_result.frames {
        for (feature_index, feature) in frame.features.iter().enumerate() {
            write!(
                writer,
                "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                frame.frame_index,
                feature_index,
                frame.used_external_features,
                feature.keypoint.x,
                feature.keypoint.y,
                feature.keypoint.response,
                feature.color[0],
                feature.color[1],
                feature.color[2]
            )?;
            for value in feature.descriptor.values {
                write!(writer, ",{value:.6}")?;
            }
            writeln!(writer)?;
        }
    }

    writer.flush()?;
    Ok(())
}

fn write_sfm_matches_csv(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "source_frame,target_frame,source_feature,target_feature,used_external_matches,score,pair_mean_score,inlier_ratio,mean_motion_x,mean_motion_y"
    )?;
    for pair in &sfm_result.pair_matches {
        for matched in &pair.matches {
            writeln!(
                writer,
                "{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6}",
                pair.source_frame,
                pair.target_frame,
                matched.source_feature,
                matched.target_feature,
                pair.used_external_matches,
                matched.score,
                pair.mean_score,
                pair.inlier_ratio,
                pair.mean_motion[0],
                pair.mean_motion[1]
            )?;
        }
    }

    writer.flush()?;
    Ok(())
}

fn write_sfm_tracks_csv(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "track_index,observation_index,frame_index,feature_index,track_observation_count,track_mean_score"
    )?;
    for (track_index, track) in sfm_result.feature_tracks.iter().enumerate() {
        for (observation_index, observation) in track.observations.iter().enumerate() {
            writeln!(
                writer,
                "{},{},{},{},{},{:.6}",
                track_index,
                observation_index,
                observation.frame_index,
                observation.feature_index,
                track.observations.len(),
                track.mean_score
            )?;
        }
    }

    writer.flush()?;
    Ok(())
}

fn write_sfm_summary_json(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut summary = String::new();
    summary.push_str("{\n");
    push_json_field(
        "schema",
        "\"aiholoimager_rust.sfm_summary.v1\"",
        false,
        &mut summary,
    );
    push_json_number("frame_count", sfm_result.frames.len(), false, &mut summary);
    push_json_number(
        "feature_count",
        sfm_result
            .frames
            .iter()
            .map(|frame| frame.features.len())
            .sum::<usize>(),
        false,
        &mut summary,
    );
    push_json_number(
        "pair_match_count",
        sfm_result.pair_matches.len(),
        false,
        &mut summary,
    );
    push_json_number(
        "feature_track_count",
        sfm_result.feature_tracks.len(),
        false,
        &mut summary,
    );
    push_json_float(
        "mean_features_per_frame",
        mean_features_per_frame(sfm_result),
        false,
        &mut summary,
    );
    push_json_float(
        "mean_matches_per_pair",
        mean_matches_per_pair(sfm_result),
        false,
        &mut summary,
    );
    push_json_number(
        "external_feature_frame_count",
        external_feature_frame_count(sfm_result),
        false,
        &mut summary,
    );
    push_json_float(
        "external_feature_frame_ratio",
        external_feature_frame_ratio(sfm_result),
        false,
        &mut summary,
    );
    push_json_number(
        "external_match_pair_count",
        external_match_pair_count(sfm_result),
        false,
        &mut summary,
    );
    push_json_float(
        "external_match_pair_ratio",
        external_match_pair_ratio(sfm_result),
        false,
        &mut summary,
    );
    push_json_float(
        "mean_track_observations",
        sfm_result.track_graph_metrics.mean_observation_count,
        false,
        &mut summary,
    );
    push_json_float(
        "long_track_ratio",
        sfm_result.track_graph_metrics.long_track_ratio,
        false,
        &mut summary,
    );
    push_json_float(
        "weak_track_ratio",
        sfm_result.track_graph_metrics.weak_track_ratio,
        false,
        &mut summary,
    );
    push_json_field(
        "track_length_histogram",
        &json_track_length_histogram(sfm_result),
        false,
        &mut summary,
    );
    push_json_field(
        "frames",
        &json_sfm_summary_frames(sfm_result),
        false,
        &mut summary,
    );
    push_json_field(
        "pairs",
        &json_sfm_summary_pairs(sfm_result),
        true,
        &mut summary,
    );
    summary.push_str("}\n");

    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(summary.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn write_sfm_checkpoint_json(
    path: &Path,
    sfm_result: &SfmResult,
    full_cache_key: &str,
) -> Result<()> {
    let mut checkpoint = String::new();
    checkpoint.push_str("{\n");
    push_json_field(
        "schema",
        "\"aiholoimager_rust.sfm_checkpoint.v1\"",
        false,
        &mut checkpoint,
    );
    push_json_field(
        "cache_key",
        &json_cache_string(full_cache_key),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "frames",
        &json_sfm_checkpoint_frames(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "pair_matches",
        &json_sfm_checkpoint_pair_matches(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "feature_tracks",
        &json_sfm_checkpoint_tracks(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "camera_poses",
        &json_camera_poses(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "sparse_bounds",
        &format!(
            "{{\"min\":{},\"max\":{}}}",
            json_vec3(sfm_result.sparse_bounds.min),
            json_vec3(sfm_result.sparse_bounds.max)
        ),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "restore_frames",
        &json_sfm_restore_frames(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "restore_pair_matches",
        &json_sfm_restore_pair_matches(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "restore_feature_tracks",
        &json_sfm_restore_tracks(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "restore_sparse_points",
        &json_sfm_restore_sparse_points(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "restore_dense_depth_samples",
        &json_sfm_restore_dense_depth_samples(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "restore_dense_depth_grid",
        &json_sfm_restore_dense_depth_grid(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "restore_dense_points",
        &json_sfm_restore_dense_points(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "metrics",
        &format!(
            "{{\"reconstruction_quality\":{:.6},\"optimized_match_ratio\":{:.6},\"mean_track_views\":{:.6},\"pose_stability\":{:.6},\"track_consistency\":{:.6},\"ba_before_error\":{:.6},\"ba_after_error\":{:.6}}}",
            sfm_result.reconstruction_quality,
            sfm_result.optimized_match_ratio,
            sfm_result.mean_track_views,
            sfm_result.pose_stability,
            sfm_result.track_consistency,
            sfm_result.ba_metrics.before_mean_reprojection_error,
            sfm_result.ba_metrics.after_mean_reprojection_error
        ),
        true,
        &mut checkpoint,
    );
    checkpoint.push_str("}\n");
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(checkpoint.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn write_dense_geometry_checkpoint_json(
    path: &Path,
    sfm_result: &SfmResult,
    full_cache_key: &str,
) -> Result<()> {
    let mut checkpoint = String::new();
    checkpoint.push_str("{\n");
    push_json_field(
        "schema",
        "\"aiholoimager_rust.dense_geometry_checkpoint.v1\"",
        false,
        &mut checkpoint,
    );
    push_json_field(
        "cache_key",
        &json_cache_string(full_cache_key),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "dense_depth_samples",
        &json_sfm_restore_dense_depth_samples(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "dense_depth_grid",
        &json_sfm_restore_dense_depth_grid(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "dense_points",
        &json_sfm_restore_dense_points(sfm_result),
        false,
        &mut checkpoint,
    );
    push_json_field(
        "metrics",
        &format!(
            "{{\"dense_depth_sample_count\":{},\"dense_depth_cell_count\":{},\"dense_point_count\":{},\"dense_depth_coverage\":{:.6},\"dense_candidate_count\":{},\"dense_candidate_mean_consistency\":{:.6},\"dense_candidate_cross_view_ratio\":{:.6},\"dense_candidate_weak_ratio\":{:.6},\"dense_fusion_group_count\":{},\"dense_fusion_cross_view_ratio\":{:.6},\"dense_fusion_track_aware_ratio\":{:.6},\"dense_fusion_mean_consistency\":{:.6},\"dense_fusion_weak_group_ratio\":{:.6}}}",
            sfm_result.dense_depth_samples.len(),
            sfm_result.dense_depth_grid.len(),
            sfm_result.dense_points.len(),
            sfm_result.dense_depth_coverage,
            sfm_result.dense_depth_candidate_metrics.candidate_count,
            sfm_result.dense_depth_candidate_metrics.mean_consistency,
            sfm_result
                .dense_depth_candidate_metrics
                .cross_view_candidate_ratio,
            sfm_result
                .dense_depth_candidate_metrics
                .weak_candidate_ratio,
            sfm_result.dense_fusion_metrics.group_count,
            sfm_result.dense_fusion_metrics.cross_view_group_ratio,
            sfm_result.dense_fusion_metrics.track_aware_group_ratio,
            sfm_result.dense_fusion_metrics.mean_group_consistency,
            sfm_result.dense_fusion_metrics.weak_group_ratio
        ),
        true,
        &mut checkpoint,
    );
    checkpoint.push_str("}\n");
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(checkpoint.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn write_dense_depth_candidates_csv(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "sample_index,frame_index,u,v,depth,confidence,red,green,blue,candidate_consistency"
    )?;
    for (index, sample) in sfm_result.dense_depth_samples.iter().copied().enumerate() {
        let consistency = dense_depth_sample_candidate_consistency(
            sample,
            &sfm_result.dense_depth_samples,
            &sfm_result.camera_poses,
            index,
        );
        writeln!(
            writer,
            "{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            index,
            sample.frame_index,
            sample.uv[0],
            sample.uv[1],
            sample.depth,
            sample.confidence,
            sample.color[0].clamp(0.0, 1.0),
            sample.color[1].clamp(0.0, 1.0),
            sample.color[2].clamp(0.0, 1.0),
            consistency
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn write_dense_depth_grid_csv(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "frame_index,grid_x,grid_y,depth,confidence,observed_weight,propagated_weight,red,green,blue"
    )?;
    for cell in &sfm_result.dense_depth_grid {
        writeln!(
            writer,
            "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            cell.frame_index,
            cell.grid_x,
            cell.grid_y,
            cell.depth,
            cell.confidence,
            cell.observed_weight,
            cell.propagated_weight,
            cell.color[0].clamp(0.0, 1.0),
            cell.color[1].clamp(0.0, 1.0),
            cell.color[2].clamp(0.0, 1.0)
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn write_dense_tsdf_voxels_csv(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "x,y,z,tsdf,weight,confidence,supporting_views,depth_variance,is_surface"
    )?;
    let Some(grid) = build_dense_tsdf_grid(sfm_result) else {
        writer.flush()?;
        return Ok(());
    };

    for z in 0..grid.resolution {
        for y in 0..grid.resolution {
            for x in 0..grid.resolution {
                let voxel = grid.voxels[voxel_index(grid.resolution, x, y, z)];
                if voxel.weight_sum <= 1e-6 {
                    continue;
                }
                let center = voxel_center(x, y, z, grid.resolution, grid.min, grid.extent);
                let tsdf = (voxel.weighted_tsdf_sum / voxel.weight_sum).clamp(-1.0, 1.0);
                let confidence = voxel.confidence_sum / voxel.weight_sum;
                let supporting_views = voxel.supporting_view_sum / voxel.weight_sum;
                let depth_variance = voxel.variance_sum / voxel.weight_sum;
                let is_surface = usize::from(tsdf.abs() <= 0.32);
                writeln!(
                    writer,
                    "{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
                    center[0],
                    center[1],
                    center[2],
                    tsdf,
                    voxel.weight_sum,
                    confidence,
                    supporting_views,
                    depth_variance,
                    is_surface
                )?;
            }
        }
    }

    writer.flush()?;
    Ok(())
}

fn write_dense_tsdf_surface_ply(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    let Some(grid) = build_dense_tsdf_grid(sfm_result) else {
        writeln!(writer, "ply")?;
        writeln!(writer, "format ascii 1.0")?;
        writeln!(
            writer,
            "comment AIHoloImager_rust dense TSDF surface voxels"
        )?;
        writeln!(writer, "element vertex 0")?;
        write_dense_tsdf_surface_ply_properties(&mut writer)?;
        writer.flush()?;
        return Ok(());
    };

    let mut surface_voxels = Vec::new();
    for z in 0..grid.resolution {
        for y in 0..grid.resolution {
            for x in 0..grid.resolution {
                let voxel = grid.voxels[voxel_index(grid.resolution, x, y, z)];
                if voxel.weight_sum <= 1e-6 {
                    continue;
                }
                let tsdf = (voxel.weighted_tsdf_sum / voxel.weight_sum).clamp(-1.0, 1.0);
                if tsdf.abs() <= 0.32 {
                    surface_voxels.push((x, y, z, voxel, tsdf));
                }
            }
        }
    }

    writeln!(writer, "ply")?;
    writeln!(writer, "format ascii 1.0")?;
    writeln!(
        writer,
        "comment AIHoloImager_rust dense TSDF surface voxels"
    )?;
    writeln!(writer, "element vertex {}", surface_voxels.len())?;
    write_dense_tsdf_surface_ply_properties(&mut writer)?;

    for (x, y, z, voxel, tsdf) in surface_voxels {
        let center = voxel_center(x, y, z, grid.resolution, grid.min, grid.extent);
        let confidence = voxel.confidence_sum / voxel.weight_sum;
        let supporting_views = voxel.supporting_view_sum / voxel.weight_sum;
        let depth_variance = voxel.variance_sum / voxel.weight_sum;
        let color = [
            voxel.color_sum[0] / voxel.weight_sum,
            voxel.color_sum[1] / voxel.weight_sum,
            voxel.color_sum[2] / voxel.weight_sum,
        ];
        writeln!(
            writer,
            "{:.6} {:.6} {:.6} {} {} {} {:.6} {:.6} {:.6} {:.6} {:.6}",
            center[0],
            center[1],
            center[2],
            to_color_u8(color[0]),
            to_color_u8(color[1]),
            to_color_u8(color[2]),
            tsdf,
            voxel.weight_sum,
            confidence,
            supporting_views,
            depth_variance
        )?;
    }

    writer.flush()?;
    Ok(())
}

fn write_dense_tsdf_mesh_ply(path: &Path, sfm_result: &SfmResult) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    let mesh = build_dense_tsdf_mesh_artifact(sfm_result);

    writeln!(writer, "ply")?;
    writeln!(writer, "format ascii 1.0")?;
    writeln!(
        writer,
        "comment AIHoloImager_rust dense TSDF zero-crossing mesh"
    )?;
    writeln!(writer, "element vertex {}", mesh.vertices.len())?;
    writeln!(writer, "property float x")?;
    writeln!(writer, "property float y")?;
    writeln!(writer, "property float z")?;
    writeln!(writer, "property float normal_x")?;
    writeln!(writer, "property float normal_y")?;
    writeln!(writer, "property float normal_z")?;
    writeln!(writer, "property uchar red")?;
    writeln!(writer, "property uchar green")?;
    writeln!(writer, "property uchar blue")?;
    writeln!(writer, "property float support")?;
    writeln!(writer, "element face {}", mesh.faces.len())?;
    writeln!(writer, "property list uchar int vertex_indices")?;
    writeln!(writer, "end_header")?;

    for vertex in &mesh.vertices {
        writeln!(
            writer,
            "{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {} {} {} {:.6}",
            vertex.position[0],
            vertex.position[1],
            vertex.position[2],
            vertex.normal[0],
            vertex.normal[1],
            vertex.normal[2],
            to_color_u8(vertex.color[0]),
            to_color_u8(vertex.color[1]),
            to_color_u8(vertex.color[2]),
            vertex.support
        )?;
    }
    for face in &mesh.faces {
        writeln!(writer, "3 {} {} {}", face[0], face[1], face[2])?;
    }

    writer.flush()?;
    Ok(())
}

fn write_dense_tsdf_surface_ply_properties<W: Write>(writer: &mut W) -> Result<()> {
    writeln!(writer, "property float x")?;
    writeln!(writer, "property float y")?;
    writeln!(writer, "property float z")?;
    writeln!(writer, "property uchar red")?;
    writeln!(writer, "property uchar green")?;
    writeln!(writer, "property uchar blue")?;
    writeln!(writer, "property float tsdf")?;
    writeln!(writer, "property float weight")?;
    writeln!(writer, "property float confidence")?;
    writeln!(writer, "property float supporting_views")?;
    writeln!(writer, "property float depth_variance")?;
    writeln!(writer, "end_header")?;
    Ok(())
}

fn json_frames(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, frame) in sfm_result.frames.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"index\":{},\"path\":{},\"width\":{},\"height\":{},\"feature_count\":{},\"average_luma\":{:.6},\"contrast\":{:.6},\"edge_density\":{:.6}}}",
            frame.frame_index,
            path_to_json_string(&frame.path),
            frame.width,
            frame.height,
            frame.features.len(),
            frame.average_luma,
            frame.contrast,
            frame.edge_density
        );
    }
    json.push(']');
    json
}

fn json_sfm_checkpoint_frames(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, frame) in sfm_result.frames.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"index\":{},\"path\":{},\"width\":{},\"height\":{},\"feature_count\":{},\"used_external_features\":{},\"average_luma\":{:.6},\"contrast\":{:.6},\"edge_density\":{:.6},\"average_color\":{}}}",
            frame.frame_index,
            path_to_json_string(&frame.path),
            frame.width,
            frame.height,
            frame.features.len(),
            frame.used_external_features,
            frame.average_luma,
            frame.contrast,
            frame.edge_density,
            json_color3(frame.average_color)
        );
    }
    json.push(']');
    json
}

fn json_sfm_checkpoint_pair_matches(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, pair) in sfm_result.pair_matches.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"source_frame\":{},\"target_frame\":{},\"match_count\":{},\"used_external_matches\":{},\"mean_score\":{:.6},\"inlier_ratio\":{:.6},\"mean_motion\":{}}}",
            pair.source_frame,
            pair.target_frame,
            pair.matches.len(),
            pair.used_external_matches,
            pair.mean_score,
            pair.inlier_ratio,
            json_vec2(pair.mean_motion)
        );
    }
    json.push(']');
    json
}

fn json_sfm_checkpoint_tracks(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, track) in sfm_result.feature_tracks.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"index\":{},\"observation_count\":{},\"mean_score\":{:.6}}}",
            index,
            track.observations.len(),
            track.mean_score
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_frames(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, frame) in sfm_result.frames.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"path\":{},\"frame_index\":{},\"width\":{},\"height\":{},\"intrinsics\":{{\"focal_x\":{:.6},\"focal_y\":{:.6},\"principal_x\":{:.6},\"principal_y\":{:.6},\"source\":\"{}\",\"confidence\":{:.6},\"sensor_diagonal_mm\":{},\"camera_make\":{},\"camera_model\":{},\"radial_k1\":{:.6},\"radial_k2\":{:.6}}},\"used_external_features\":{},\"average_luma\":{:.6},\"contrast\":{:.6},\"edge_density\":{:.6},\"average_color\":{},\"features\":{}}}",
            path_to_json_string(&frame.path),
            frame.frame_index,
            frame.width,
            frame.height,
            frame.intrinsics.focal_x,
            frame.intrinsics.focal_y,
            frame.intrinsics.principal_x,
            frame.intrinsics.principal_y,
            escape_json(frame.intrinsics.source.as_str()),
            frame.intrinsics.confidence,
            json_optional_f32(frame.intrinsics.sensor_diagonal_mm),
            json_optional_str(frame.intrinsics.camera_make),
            json_optional_str(frame.intrinsics.camera_model),
            frame.intrinsics.radial_k1,
            frame.intrinsics.radial_k2,
            frame.used_external_features,
            frame.average_luma,
            frame.contrast,
            frame.edge_density,
            json_color3(frame.average_color),
            json_sfm_restore_features(frame)
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_features(frame: &crate::pipeline::sfm::FrameInfo) -> String {
    let mut json = String::from("[");
    for (index, feature) in frame.features.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"keypoint\":{{\"x\":{:.6},\"y\":{:.6},\"response\":{:.6}}},\"descriptor\":{},\"color\":{}}}",
            feature.keypoint.x,
            feature.keypoint.y,
            feature.keypoint.response,
            json_descriptor(&feature.descriptor.values),
            json_color3(feature.color)
        );
    }
    json.push(']');
    json
}

fn json_descriptor(values: &[f32; 25]) -> String {
    let mut json = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(json, "{value:.6}");
    }
    json.push(']');
    json
}

fn json_sfm_restore_pair_matches(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, pair) in sfm_result.pair_matches.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"source_frame\":{},\"target_frame\":{},\"used_external_matches\":{},\"mean_score\":{:.6},\"inlier_ratio\":{:.6},\"mean_motion\":{},\"matches\":{}}}",
            pair.source_frame,
            pair.target_frame,
            pair.used_external_matches,
            pair.mean_score,
            pair.inlier_ratio,
            json_vec2(pair.mean_motion),
            json_sfm_restore_matches(pair)
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_matches(pair: &crate::pipeline::sfm::FramePairMatch) -> String {
    let mut json = String::from("[");
    for (index, matched) in pair.matches.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"source_feature\":{},\"target_feature\":{},\"score\":{:.6}}}",
            matched.source_feature, matched.target_feature, matched.score
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_tracks(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, track) in sfm_result.feature_tracks.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"mean_score\":{:.6},\"observations\":{}}}",
            track.mean_score,
            json_sfm_restore_observations(track)
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_observations(track: &crate::pipeline::sfm::FeatureTrack) -> String {
    let mut json = String::from("[");
    for (index, observation) in track.observations.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"frame_index\":{},\"feature_index\":{}}}",
            observation.frame_index, observation.feature_index
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_sparse_points(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, point) in sfm_result.sparse_points.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"position\":{},\"confidence\":{:.6},\"view_count\":{},\"color\":{},\"view_direction\":{},\"depth_hint\":{:.6},\"depth_tolerance\":{:.6},\"reprojection_error\":{:.6},\"track_quality\":{:.6}}}",
            json_vec3(point.position),
            point.confidence,
            point.view_count,
            json_color3(point.color),
            json_vec3(point.view_direction),
            point.depth_hint,
            point.depth_tolerance,
            point.reprojection_error,
            point.track_quality
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_dense_depth_samples(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, sample) in sfm_result.dense_depth_samples.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let track_index = sample
            .track_index
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_string());
        let _ = write!(
            json,
            "{{\"frame_index\":{},\"uv\":{},\"depth\":{:.6},\"confidence\":{:.6},\"color\":{},\"track_index\":{},\"propagated_support_ratio\":{:.6}}}",
            sample.frame_index,
            json_vec2(sample.uv),
            sample.depth,
            sample.confidence,
            json_color3(sample.color),
            track_index,
            sample.propagated_support_ratio
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_dense_depth_grid(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, cell) in sfm_result.dense_depth_grid.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"frame_index\":{},\"grid_x\":{},\"grid_y\":{},\"depth\":{:.6},\"confidence\":{:.6},\"color\":{},\"observed_weight\":{:.6},\"propagated_weight\":{:.6}}}",
            cell.frame_index,
            cell.grid_x,
            cell.grid_y,
            cell.depth,
            cell.confidence,
            json_color3(cell.color),
            cell.observed_weight,
            cell.propagated_weight
        );
    }
    json.push(']');
    json
}

fn json_sfm_restore_dense_points(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, point) in sfm_result.dense_points.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"position\":{},\"confidence\":{:.6},\"supporting_views\":{},\"color\":{},\"normal_hint\":{},\"depth_variance\":{:.6},\"propagated_support_ratio\":{:.6}}}",
            json_vec3(point.position),
            point.confidence,
            point.supporting_views,
            json_color3(point.color),
            json_vec3(point.normal_hint),
            point.depth_variance,
            point.propagated_support_ratio
        );
    }
    json.push(']');
    json
}

fn json_camera_poses(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, pose) in sfm_result.camera_poses.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"index\":{},\"translation\":{},\"yaw_radians\":{:.6}}}",
            index,
            json_vec3(pose.translation),
            pose.yaw_radians
        );
    }
    json.push(']');
    json
}

fn mean_features_per_frame(sfm_result: &SfmResult) -> f32 {
    if sfm_result.frames.is_empty() {
        return 0.0;
    }
    sfm_result
        .frames
        .iter()
        .map(|frame| frame.features.len() as f32)
        .sum::<f32>()
        / sfm_result.frames.len() as f32
}

fn mean_matches_per_pair(sfm_result: &SfmResult) -> f32 {
    if sfm_result.pair_matches.is_empty() {
        return 0.0;
    }
    sfm_result
        .pair_matches
        .iter()
        .map(|pair| pair.matches.len() as f32)
        .sum::<f32>()
        / sfm_result.pair_matches.len() as f32
}

fn external_feature_frame_count(sfm_result: &SfmResult) -> usize {
    sfm_result
        .frames
        .iter()
        .filter(|frame| frame.used_external_features)
        .count()
}

fn external_feature_frame_ratio(sfm_result: &SfmResult) -> f32 {
    if sfm_result.frames.is_empty() {
        0.0
    } else {
        external_feature_frame_count(sfm_result) as f32 / sfm_result.frames.len() as f32
    }
}

fn external_match_pair_count(sfm_result: &SfmResult) -> usize {
    sfm_result
        .pair_matches
        .iter()
        .filter(|pair| pair.used_external_matches)
        .count()
}

fn external_match_pair_ratio(sfm_result: &SfmResult) -> f32 {
    if sfm_result.pair_matches.is_empty() {
        0.0
    } else {
        external_match_pair_count(sfm_result) as f32 / sfm_result.pair_matches.len() as f32
    }
}

fn json_track_length_histogram(sfm_result: &SfmResult) -> String {
    let mut histogram = BTreeMap::<usize, usize>::new();
    for track in &sfm_result.feature_tracks {
        *histogram.entry(track.observations.len()).or_default() += 1;
    }

    let mut json = String::from("[");
    for (index, (length, count)) in histogram.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(json, "{{\"length\":{},\"count\":{}}}", length, count);
    }
    json.push(']');
    json
}

fn json_sfm_summary_frames(sfm_result: &SfmResult) -> String {
    let mut matched_feature_counts = vec![0_usize; sfm_result.frames.len()];
    for pair in &sfm_result.pair_matches {
        for matched in &pair.matches {
            if let (Some(count), Some(frame)) = (
                matched_feature_counts.get_mut(pair.source_frame),
                sfm_result.frames.get(pair.source_frame),
            ) {
                *count += usize::from(matched.source_feature < frame.features.len());
            }
            if let (Some(count), Some(frame)) = (
                matched_feature_counts.get_mut(pair.target_frame),
                sfm_result.frames.get(pair.target_frame),
            ) {
                *count += usize::from(matched.target_feature < frame.features.len());
            }
        }
    }

    let mut json = String::from("[");
    for (index, frame) in sfm_result.frames.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"frame_index\":{},\"path\":{},\"width\":{},\"height\":{},\"feature_count\":{},\"used_external_features\":{},\"matched_feature_observations\":{},\"average_luma\":{:.6},\"contrast\":{:.6},\"edge_density\":{:.6},\"focal_x\":{:.6},\"focal_y\":{:.6},\"principal_x\":{:.6},\"principal_y\":{:.6},\"intrinsics_source\":\"{}\",\"intrinsics_confidence\":{:.6},\"sensor_diagonal_mm\":{},\"camera_make\":{},\"camera_model\":{},\"radial_k1\":{:.6},\"radial_k2\":{:.6}}}",
            frame.frame_index,
            path_to_json_string(&frame.path),
            frame.width,
            frame.height,
            frame.features.len(),
            frame.used_external_features,
            matched_feature_counts
                .get(index)
                .copied()
                .unwrap_or_default(),
            frame.average_luma,
            frame.contrast,
            frame.edge_density,
            frame.intrinsics.focal_x,
            frame.intrinsics.focal_y,
            frame.intrinsics.principal_x,
            frame.intrinsics.principal_y,
            escape_json(frame.intrinsics.source.as_str()),
            frame.intrinsics.confidence,
            json_optional_f32(frame.intrinsics.sensor_diagonal_mm),
            json_optional_str(frame.intrinsics.camera_make),
            json_optional_str(frame.intrinsics.camera_model),
            frame.intrinsics.radial_k1,
            frame.intrinsics.radial_k2
        );
    }
    json.push(']');
    json
}

fn json_sfm_summary_pairs(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, pair) in sfm_result.pair_matches.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"source_frame\":{},\"target_frame\":{},\"match_count\":{},\"used_external_matches\":{},\"mean_score\":{:.6},\"inlier_ratio\":{:.6},\"mean_motion\":{}}}",
            pair.source_frame,
            pair.target_frame,
            pair.matches.len(),
            pair.used_external_matches,
            pair.mean_score,
            pair.inlier_ratio,
            json_vec2(pair.mean_motion)
        );
    }
    json.push(']');
    json
}

fn json_dense_points(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, point) in sfm_result.dense_points.iter().take(64).enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"position\":{},\"confidence\":{:.6},\"supporting_views\":{},\"color\":{},\"normal_hint\":{},\"depth_variance\":{:.6},\"propagated_support_ratio\":{:.6}}}",
            json_vec3(point.position),
            point.confidence,
            point.supporting_views,
            json_color3(point.color),
            json_vec3(point.normal_hint),
            point.depth_variance,
            point.propagated_support_ratio
        );
    }
    json.push(']');
    json
}

#[derive(Debug, Clone, Copy)]
struct DenseTsdfSummary {
    resolution: usize,
    occupied_voxels: usize,
    surface_voxels: usize,
    mean_abs_tsdf: f32,
    support_score: f32,
    mean_confidence: f32,
    mean_supporting_views: f32,
    mean_depth_variance: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct TsdfVoxel {
    weighted_tsdf_sum: f32,
    weight_sum: f32,
    confidence_sum: f32,
    supporting_view_sum: f32,
    variance_sum: f32,
    color_sum: [f32; 3],
}

#[derive(Debug, Clone)]
struct DenseTsdfGrid {
    resolution: usize,
    min: [f32; 3],
    extent: [f32; 3],
    voxels: Vec<TsdfVoxel>,
}

#[derive(Debug, Clone, Copy)]
struct DenseTsdfTriangle {
    vertices: [[f32; 3]; 3],
    color: [f32; 3],
    support: f32,
}

#[derive(Debug, Clone, Default)]
struct DenseTsdfMeshArtifact {
    vertices: Vec<DenseTsdfMeshVertex>,
    faces: Vec<[usize; 3]>,
    metrics: DenseTsdfMeshMetrics,
}

#[derive(Debug, Clone, Copy, Default)]
struct DenseTsdfMeshMetrics {
    raw_triangle_count: usize,
    pre_filter_vertex_count: usize,
    pre_filter_face_count: usize,
    vertex_count: usize,
    face_count: usize,
    component_count: usize,
    kept_component_count: usize,
    largest_component_faces: usize,
    removed_face_count: usize,
    largest_component_ratio: f32,
    filter_min_faces: usize,
    filter_min_ratio: f32,
    tsdf_support_score: f32,
}

#[derive(Debug, Clone, Copy)]
struct DenseTsdfMeshVertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    support: f32,
}

const TSDF_TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 5, 1, 6],
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
];

fn json_dense_tsdf_summary(sfm_result: &SfmResult) -> String {
    let summary = compute_dense_tsdf_summary(sfm_result);
    format!(
        "{{\"resolution\":{},\"occupied_voxels\":{},\"surface_voxels\":{},\"mean_abs_tsdf\":{:.6},\"support_score\":{:.6},\"mean_confidence\":{:.6},\"mean_supporting_views\":{:.6},\"mean_depth_variance\":{:.6}}}",
        summary.resolution,
        summary.occupied_voxels,
        summary.surface_voxels,
        summary.mean_abs_tsdf,
        summary.support_score,
        summary.mean_confidence,
        summary.mean_supporting_views,
        summary.mean_depth_variance
    )
}

fn json_dense_tsdf_mesh_summary(sfm_result: &SfmResult) -> String {
    let metrics = build_dense_tsdf_mesh_artifact(sfm_result).metrics;
    format!(
        "{{\"raw_triangle_count\":{},\"pre_filter_vertex_count\":{},\"pre_filter_face_count\":{},\"vertex_count\":{},\"face_count\":{},\"component_count\":{},\"kept_component_count\":{},\"largest_component_faces\":{},\"removed_face_count\":{},\"largest_component_ratio\":{:.6},\"filter_min_faces\":{},\"filter_min_ratio\":{:.6},\"tsdf_support_score\":{:.6}}}",
        metrics.raw_triangle_count,
        metrics.pre_filter_vertex_count,
        metrics.pre_filter_face_count,
        metrics.vertex_count,
        metrics.face_count,
        metrics.component_count,
        metrics.kept_component_count,
        metrics.largest_component_faces,
        metrics.removed_face_count,
        metrics.largest_component_ratio,
        metrics.filter_min_faces,
        metrics.filter_min_ratio,
        metrics.tsdf_support_score
    )
}

fn json_runtime_mesh_summary(mesh_report: Option<&MeshGenerationReport>) -> String {
    let Some(report) = mesh_report else {
        return "{\"available\":false}".to_string();
    };

    format!(
        "{{\"available\":true,\"used_field_surface\":{},\"runtime_vertices\":{},\"runtime_triangles\":{},\"texture_width\":{},\"texture_height\":{},\"texture_projection_coverage_ratio\":{:.6},\"texture_mean_visibility\":{:.6},\"texture_low_visibility_ratio\":{:.6},\"texture_seam_color_delta\":{:.6},\"texture_chart_exposure_variance\":{:.6},\"texture_chart_coverage_ratio\":{:.6},\"boundary_filled_loops\":{},\"early_component_count_before\":{},\"early_component_count_after\":{},\"final_component_count_before\":{},\"final_component_count_after\":{},\"tsdf_zero_crossing_triangles\":{},\"tsdf_zero_crossing_overlap_skipped\":{},\"tsdf_zero_crossing_candidate_cubes\":{},\"tsdf_zero_crossing_total_candidate_cubes\":{},\"tsdf_zero_crossing_hit_budget\":{},\"bridge_triangles\":{},\"bridge_accepted_pairs\":{},\"bridge_pair_checks\":{},\"bridge_candidate_pairs\":{},\"bridge_support_rejected\":{},\"bridge_geometry_rejected\":{},\"bridge_quality_rejected\":{},\"bridge_near_boundary_edges_after_bridge\":{},\"bridge_near_boundary_edges_after_repair\":{},\"bridge_boundary_pressure_score\":{:.6},\"bridge_hit_budget\":{}}}",
        report.used_field_surface,
        report.runtime_vertices,
        report.runtime_triangles,
        report.texture_width,
        report.texture_height,
        report.texture_projection_coverage_ratio,
        report.texture_mean_visibility,
        report.texture_low_visibility_ratio,
        report.texture_seam_color_delta,
        report.texture_chart_exposure_variance,
        report.texture_chart_coverage_ratio,
        report.boundary_filled_loops,
        report.early_component_count_before,
        report.early_component_count_after,
        report.final_component_count_before,
        report.final_component_count_after,
        report.tsdf_zero_crossing_triangles,
        report.tsdf_zero_crossing_overlap_skipped,
        report.tsdf_zero_crossing_candidate_cubes,
        report.tsdf_zero_crossing_total_candidate_cubes,
        report.tsdf_zero_crossing_hit_budget,
        report.bridge_triangles,
        report.bridge_accepted_pairs,
        report.bridge_pair_checks,
        report.bridge_candidate_pairs,
        report.bridge_support_rejected,
        report.bridge_geometry_rejected,
        report.bridge_quality_rejected,
        report.bridge_near_boundary_edges_after_bridge,
        report.bridge_near_boundary_edges_after_repair,
        report.bridge_boundary_pressure_score,
        report.bridge_hit_budget
    )
}

fn json_mesh_prior_summary(mesh_report: Option<&MeshGenerationReport>) -> String {
    let Some(report) = mesh_report else {
        return "{\"available\":false,\"ai_prior_enabled\":false,\"implicit_tsdf_prior_enabled\":false}".to_string();
    };

    let bridge_acceptance_ratio = if report.bridge_candidate_pairs == 0 {
        0.0
    } else {
        (report.bridge_accepted_pairs as f32 / report.bridge_candidate_pairs as f32).clamp(0.0, 1.0)
    };
    let completion_triangle_ratio = if report.runtime_triangles == 0 {
        0.0
    } else {
        ((report.tsdf_zero_crossing_triangles + report.bridge_triangles) as f32
            / report.runtime_triangles as f32)
            .clamp(0.0, 1.0)
    };
    let implicit_tsdf_prior_enabled =
        report.tsdf_zero_crossing_triangles > 0 || report.bridge_triangles > 0;

    format!(
        "{{\"available\":true,\"ai_prior_enabled\":false,\"ai_prior_source\":\"none\",\"implicit_tsdf_prior_enabled\":{},\"tsdf_zero_crossing_triangles\":{},\"bridge_triangles\":{},\"bridge_accepted_pairs\":{},\"bridge_candidate_pairs\":{},\"bridge_acceptance_ratio\":{:.6},\"completion_triangle_ratio\":{:.6},\"boundary_pressure_score\":{:.6},\"runtime_final_component_count\":{}}}",
        implicit_tsdf_prior_enabled,
        report.tsdf_zero_crossing_triangles,
        report.bridge_triangles,
        report.bridge_accepted_pairs,
        report.bridge_candidate_pairs,
        bridge_acceptance_ratio,
        completion_triangle_ratio,
        report.bridge_boundary_pressure_score,
        report.final_component_count_after
    )
}

fn json_bundle_adjustment_summary(sfm_result: &SfmResult) -> String {
    let metrics = sfm_result.ba_metrics;
    format!(
        "{{\"point_count_before\":{},\"point_count_after\":{},\"before_mean_reprojection_error\":{:.6},\"after_mean_reprojection_error\":{:.6},\"reprojection_improvement\":{:.6},\"before_mean_track_quality\":{:.6},\"after_mean_track_quality\":{:.6},\"track_quality_improvement\":{:.6},\"before_mean_depth_tolerance\":{:.6},\"after_mean_depth_tolerance\":{:.6}}}",
        metrics.point_count_before,
        metrics.point_count_after,
        metrics.before_mean_reprojection_error,
        metrics.after_mean_reprojection_error,
        metrics.reprojection_improvement,
        metrics.before_mean_track_quality,
        metrics.after_mean_track_quality,
        metrics.track_quality_improvement,
        metrics.before_mean_depth_tolerance,
        metrics.after_mean_depth_tolerance
    )
}

fn json_pose_graph_summary(sfm_result: &SfmResult) -> String {
    let metrics = sfm_result.pose_graph_metrics;
    format!(
        "{{\"edge_count\":{},\"sequential_edge_count\":{},\"loop_edge_count\":{},\"weak_loop_edge_ratio\":{:.6},\"cycle_count\":{},\"weak_cycle_ratio\":{:.6},\"mean_cycle_residual\":{:.6},\"mean_constraint_confidence\":{:.6},\"mean_constraint_residual\":{:.6},\"max_constraint_residual\":{:.6},\"frame_coverage_ratio\":{:.6}}}",
        metrics.edge_count,
        metrics.sequential_edge_count,
        metrics.loop_edge_count,
        metrics.weak_loop_edge_ratio,
        metrics.cycle_count,
        metrics.weak_cycle_ratio,
        metrics.mean_cycle_residual,
        metrics.mean_constraint_confidence,
        metrics.mean_constraint_residual,
        metrics.max_constraint_residual,
        metrics.frame_coverage_ratio
    )
}

fn json_track_graph_summary(sfm_result: &SfmResult) -> String {
    let metrics = sfm_result.track_graph_metrics;
    format!(
        "{{\"track_count\":{},\"mean_observation_count\":{:.6},\"long_track_ratio\":{:.6},\"weak_track_ratio\":{:.6},\"mean_track_score\":{:.6},\"mean_management_score\":{:.6},\"frame_coverage_ratio\":{:.6}}}",
        metrics.track_count,
        metrics.mean_observation_count,
        metrics.long_track_ratio,
        metrics.weak_track_ratio,
        metrics.mean_track_score,
        metrics.mean_management_score,
        metrics.frame_coverage_ratio
    )
}

fn json_dense_fusion_summary(sfm_result: &SfmResult) -> String {
    let metrics = sfm_result.dense_fusion_metrics;
    format!(
        "{{\"group_count\":{},\"cross_view_group_ratio\":{:.6},\"track_aware_group_ratio\":{:.6},\"mean_group_consistency\":{:.6},\"weak_group_ratio\":{:.6}}}",
        metrics.group_count,
        metrics.cross_view_group_ratio,
        metrics.track_aware_group_ratio,
        metrics.mean_group_consistency,
        metrics.weak_group_ratio
    )
}

fn json_dense_depth_candidate_summary(sfm_result: &SfmResult) -> String {
    let metrics = sfm_result.dense_depth_candidate_metrics;
    format!(
        "{{\"candidate_count\":{},\"mean_consistency\":{:.6},\"cross_view_candidate_ratio\":{:.6},\"weak_candidate_ratio\":{:.6}}}",
        metrics.candidate_count,
        metrics.mean_consistency,
        metrics.cross_view_candidate_ratio,
        metrics.weak_candidate_ratio
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegressionStatus {
    Pass,
    Warn,
    Fail,
}

impl RegressionStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Fail, _) | (_, Self::Fail) => Self::Fail,
            (Self::Warn, _) | (_, Self::Warn) => Self::Warn,
            _ => Self::Pass,
        }
    }
}

#[derive(Debug, Clone)]
struct DatasetRegressionSummary {
    overall_status: RegressionStatus,
    sfm_status: RegressionStatus,
    dense_status: RegressionStatus,
    mesh_status: RegressionStatus,
    texture_status: RegressionStatus,
    sfm_score: f32,
    dense_score: f32,
    mesh_score: f32,
    texture_score: f32,
    overall_score: f32,
    frame_count: usize,
    pair_match_count: usize,
    feature_track_count: usize,
    sparse_point_count: usize,
    dense_point_count: usize,
    dense_depth_sample_count: usize,
    dense_depth_cell_count: usize,
    dense_depth_coverage: f32,
    dense_depth_candidate_count: usize,
    dense_depth_candidate_mean_consistency: f32,
    dense_depth_candidate_cross_view_ratio: f32,
    dense_depth_candidate_weak_ratio: f32,
    dense_fusion_group_count: usize,
    dense_fusion_cross_view_ratio: f32,
    dense_fusion_track_aware_ratio: f32,
    dense_fusion_mean_consistency: f32,
    dense_fusion_weak_group_ratio: f32,
    reconstruction_quality: f32,
    optimized_match_ratio: f32,
    mean_track_views: f32,
    pose_stability: f32,
    track_consistency: f32,
    track_graph_mean_observation_count: f32,
    track_graph_long_track_ratio: f32,
    track_graph_weak_track_ratio: f32,
    track_graph_mean_management_score: f32,
    track_graph_frame_coverage_ratio: f32,
    pose_graph_edge_count: usize,
    pose_graph_loop_edge_count: usize,
    pose_graph_weak_loop_edge_ratio: f32,
    pose_graph_cycle_count: usize,
    pose_graph_weak_cycle_ratio: f32,
    pose_graph_mean_cycle_residual: f32,
    pose_graph_mean_constraint_confidence: f32,
    pose_graph_mean_constraint_residual: f32,
    pose_graph_frame_coverage_ratio: f32,
    tsdf_support_score: f32,
    tsdf_mesh_faces: usize,
    tsdf_mesh_largest_component_ratio: f32,
    runtime_mesh_triangles: usize,
    runtime_mesh_boundary_filled_loops: usize,
    runtime_mesh_bridge_triangles: usize,
    runtime_mesh_bridge_accepted_pairs: usize,
    runtime_mesh_bridge_pair_checks: usize,
    runtime_mesh_bridge_candidate_pairs: usize,
    runtime_mesh_bridge_support_rejected: usize,
    runtime_mesh_bridge_geometry_rejected: usize,
    runtime_mesh_bridge_quality_rejected: usize,
    runtime_mesh_bridge_near_boundary_edges_after_bridge: usize,
    runtime_mesh_bridge_near_boundary_edges_after_repair: usize,
    runtime_mesh_bridge_boundary_pressure_score: f32,
    runtime_mesh_final_component_count: usize,
    texture_readiness_score: f32,
    texture_width: usize,
    texture_height: usize,
    texture_projection_coverage_ratio: f32,
    texture_mean_visibility: f32,
    texture_low_visibility_ratio: f32,
    texture_seam_color_delta: f32,
    texture_chart_exposure_variance: f32,
    texture_chart_coverage_ratio: f32,
    ba_before_error: f32,
    ba_after_error: f32,
    ba_reprojection_improvement: f32,
    ba_track_quality_improvement: f32,
    failures: Vec<&'static str>,
    warnings: Vec<&'static str>,
}

fn json_dataset_regression_summary(
    sfm_result: &SfmResult,
    mesh_report: Option<&MeshGenerationReport>,
) -> String {
    let summary = compute_dataset_regression_summary(sfm_result, mesh_report);
    format!(
        "{{\"schema\":\"aiholoimager_rust.dataset_regression.v1\",\"overall_status\":\"{}\",\"overall_score\":{:.6},\"stages\":{{\"sfm\":{{\"status\":\"{}\",\"score\":{:.6}}},\"dense_geometry\":{{\"status\":\"{}\",\"score\":{:.6}}},\"surface_mesh\":{{\"status\":\"{}\",\"score\":{:.6}}},\"texture\":{{\"status\":\"{}\",\"score\":{:.6}}}}},\"metrics\":{{\"frame_count\":{},\"pair_match_count\":{},\"feature_track_count\":{},\"sparse_point_count\":{},\"dense_point_count\":{},\"dense_depth_sample_count\":{},\"dense_depth_cell_count\":{},\"dense_depth_coverage\":{:.6},\"dense_depth_candidate_count\":{},\"dense_depth_candidate_mean_consistency\":{:.6},\"dense_depth_candidate_cross_view_ratio\":{:.6},\"dense_depth_candidate_weak_ratio\":{:.6},\"dense_fusion_group_count\":{},\"dense_fusion_cross_view_ratio\":{:.6},\"dense_fusion_track_aware_ratio\":{:.6},\"dense_fusion_mean_consistency\":{:.6},\"dense_fusion_weak_group_ratio\":{:.6},\"reconstruction_quality\":{:.6},\"optimized_match_ratio\":{:.6},\"mean_track_views\":{:.6},\"pose_stability\":{:.6},\"track_consistency\":{:.6},\"track_graph_mean_observation_count\":{:.6},\"track_graph_long_track_ratio\":{:.6},\"track_graph_weak_track_ratio\":{:.6},\"track_graph_mean_management_score\":{:.6},\"track_graph_frame_coverage_ratio\":{:.6},\"pose_graph_edge_count\":{},\"pose_graph_loop_edge_count\":{},\"pose_graph_weak_loop_edge_ratio\":{:.6},\"pose_graph_cycle_count\":{},\"pose_graph_weak_cycle_ratio\":{:.6},\"pose_graph_mean_cycle_residual\":{:.6},\"pose_graph_mean_constraint_confidence\":{:.6},\"pose_graph_mean_constraint_residual\":{:.6},\"pose_graph_frame_coverage_ratio\":{:.6},\"ba_before_error\":{:.6},\"ba_after_error\":{:.6},\"ba_reprojection_improvement\":{:.6},\"ba_track_quality_improvement\":{:.6},\"tsdf_support_score\":{:.6},\"tsdf_mesh_faces\":{},\"tsdf_mesh_largest_component_ratio\":{:.6},\"runtime_mesh_triangles\":{},\"runtime_mesh_boundary_filled_loops\":{},\"runtime_mesh_bridge_triangles\":{},\"runtime_mesh_bridge_accepted_pairs\":{},\"runtime_mesh_bridge_pair_checks\":{},\"runtime_mesh_bridge_candidate_pairs\":{},\"runtime_mesh_bridge_support_rejected\":{},\"runtime_mesh_bridge_geometry_rejected\":{},\"runtime_mesh_bridge_quality_rejected\":{},\"runtime_mesh_bridge_near_boundary_edges_after_bridge\":{},\"runtime_mesh_bridge_near_boundary_edges_after_repair\":{},\"runtime_mesh_bridge_boundary_pressure_score\":{:.6},\"runtime_mesh_final_component_count\":{},\"texture_readiness_score\":{:.6},\"texture_width\":{},\"texture_height\":{},\"texture_projection_coverage_ratio\":{:.6},\"texture_mean_visibility\":{:.6},\"texture_low_visibility_ratio\":{:.6},\"texture_seam_color_delta\":{:.6},\"texture_chart_exposure_variance\":{:.6},\"texture_chart_coverage_ratio\":{:.6}}},\"failures\":{},\"warnings\":{}}}",
        summary.overall_status.as_str(),
        summary.overall_score,
        summary.sfm_status.as_str(),
        summary.sfm_score,
        summary.dense_status.as_str(),
        summary.dense_score,
        summary.mesh_status.as_str(),
        summary.mesh_score,
        summary.texture_status.as_str(),
        summary.texture_score,
        summary.frame_count,
        summary.pair_match_count,
        summary.feature_track_count,
        summary.sparse_point_count,
        summary.dense_point_count,
        summary.dense_depth_sample_count,
        summary.dense_depth_cell_count,
        summary.dense_depth_coverage,
        summary.dense_depth_candidate_count,
        summary.dense_depth_candidate_mean_consistency,
        summary.dense_depth_candidate_cross_view_ratio,
        summary.dense_depth_candidate_weak_ratio,
        summary.dense_fusion_group_count,
        summary.dense_fusion_cross_view_ratio,
        summary.dense_fusion_track_aware_ratio,
        summary.dense_fusion_mean_consistency,
        summary.dense_fusion_weak_group_ratio,
        summary.reconstruction_quality,
        summary.optimized_match_ratio,
        summary.mean_track_views,
        summary.pose_stability,
        summary.track_consistency,
        summary.track_graph_mean_observation_count,
        summary.track_graph_long_track_ratio,
        summary.track_graph_weak_track_ratio,
        summary.track_graph_mean_management_score,
        summary.track_graph_frame_coverage_ratio,
        summary.pose_graph_edge_count,
        summary.pose_graph_loop_edge_count,
        summary.pose_graph_weak_loop_edge_ratio,
        summary.pose_graph_cycle_count,
        summary.pose_graph_weak_cycle_ratio,
        summary.pose_graph_mean_cycle_residual,
        summary.pose_graph_mean_constraint_confidence,
        summary.pose_graph_mean_constraint_residual,
        summary.pose_graph_frame_coverage_ratio,
        summary.ba_before_error,
        summary.ba_after_error,
        summary.ba_reprojection_improvement,
        summary.ba_track_quality_improvement,
        summary.tsdf_support_score,
        summary.tsdf_mesh_faces,
        summary.tsdf_mesh_largest_component_ratio,
        summary.runtime_mesh_triangles,
        summary.runtime_mesh_boundary_filled_loops,
        summary.runtime_mesh_bridge_triangles,
        summary.runtime_mesh_bridge_accepted_pairs,
        summary.runtime_mesh_bridge_pair_checks,
        summary.runtime_mesh_bridge_candidate_pairs,
        summary.runtime_mesh_bridge_support_rejected,
        summary.runtime_mesh_bridge_geometry_rejected,
        summary.runtime_mesh_bridge_quality_rejected,
        summary.runtime_mesh_bridge_near_boundary_edges_after_bridge,
        summary.runtime_mesh_bridge_near_boundary_edges_after_repair,
        summary.runtime_mesh_bridge_boundary_pressure_score,
        summary.runtime_mesh_final_component_count,
        summary.texture_readiness_score,
        summary.texture_width,
        summary.texture_height,
        summary.texture_projection_coverage_ratio,
        summary.texture_mean_visibility,
        summary.texture_low_visibility_ratio,
        summary.texture_seam_color_delta,
        summary.texture_chart_exposure_variance,
        summary.texture_chart_coverage_ratio,
        json_string_array(&summary.failures),
        json_string_array(&summary.warnings)
    )
}

fn compute_dataset_regression_summary(
    sfm_result: &SfmResult,
    mesh_report: Option<&MeshGenerationReport>,
) -> DatasetRegressionSummary {
    let tsdf_summary = compute_dense_tsdf_summary(sfm_result);
    let tsdf_mesh_metrics = build_dense_tsdf_mesh_artifact(sfm_result).metrics;
    let frame_count = sfm_result.frames.len();
    let pair_match_count = sfm_result.pair_matches.len();
    let feature_track_count = sfm_result.feature_tracks.len();
    let sparse_point_count = sfm_result.sparse_points.len();
    let dense_point_count = sfm_result.dense_points.len();
    let dense_depth_sample_count = sfm_result.dense_depth_samples.len();
    let dense_depth_cell_count = sfm_result.dense_depth_grid.len();
    let dense_candidate_metrics = sfm_result.dense_depth_candidate_metrics;
    let pose_graph_metrics = sfm_result.pose_graph_metrics;
    let track_graph_metrics = sfm_result.track_graph_metrics;

    let pair_score = coverage_score(
        pair_match_count as f32,
        frame_count.saturating_sub(1) as f32,
    );
    let track_score = coverage_score(feature_track_count as f32, frame_count.max(1) as f32 * 2.0);
    let sparse_score = coverage_score(sparse_point_count as f32, frame_count.max(1) as f32 * 2.0);
    let sfm_score = (sfm_result.reconstruction_quality * 0.30
        + sfm_result.optimized_match_ratio * 0.18
        + sfm_result.pose_stability * 0.18
        + sfm_result.track_consistency * 0.14
        + pair_score * 0.08
        + track_score * 0.06
        + sparse_score * 0.06)
        .clamp(0.0, 1.0);

    let dense_point_score = coverage_score(
        dense_point_count as f32,
        sparse_point_count.max(1) as f32 * 8.0,
    );
    let dense_cell_score = coverage_score(
        dense_depth_cell_count as f32,
        frame_count.max(1) as f32 * 24.0,
    );
    let dense_candidate_score = (dense_candidate_metrics.mean_consistency * 0.58
        + dense_candidate_metrics.cross_view_candidate_ratio * 0.32
        + (1.0 - dense_candidate_metrics.weak_candidate_ratio).clamp(0.0, 1.0) * 0.10)
        .clamp(0.0, 1.0);
    let dense_score = (sfm_result.dense_depth_coverage * 0.27
        + dense_point_score * 0.22
        + dense_cell_score * 0.15
        + tsdf_summary.support_score * 0.19
        + dense_candidate_score * 0.07
        + (1.0 - tsdf_summary.mean_depth_variance).clamp(0.0, 1.0) * 0.10)
        .clamp(0.0, 1.0);

    let mesh_face_score = coverage_score(tsdf_mesh_metrics.face_count as f32, 480.0);
    let mesh_component_score = if tsdf_mesh_metrics.face_count == 0 {
        0.0
    } else {
        tsdf_mesh_metrics.largest_component_ratio.clamp(0.0, 1.0)
    };
    let mesh_score = (mesh_face_score * 0.30
        + mesh_component_score * 0.25
        + tsdf_mesh_metrics.tsdf_support_score * 0.25
        + tsdf_summary.support_score * 0.20)
        .clamp(0.0, 1.0);

    let texture_readiness_score = (sfm_score * 0.35
        + dense_score * 0.25
        + sfm_result.mean_track_views.min(4.0) / 4.0 * 0.20
        + sfm_result.dense_depth_coverage * 0.20)
        .clamp(0.0, 1.0);
    let texture_score = texture_readiness_score;
    let ba_error_score =
        (1.0 - sfm_result.ba_metrics.after_mean_reprojection_error / 0.30).clamp(0.0, 1.0);
    let ba_improvement_score =
        (sfm_result.ba_metrics.reprojection_improvement * 4.0).clamp(-0.08, 0.08);

    let sfm_score =
        (sfm_score * 0.94 + ba_error_score * 0.06 + ba_improvement_score).clamp(0.0, 1.0);

    let sfm_status = status_for_score(sfm_score, 0.28, 0.45);
    let dense_status = status_for_score(dense_score, 0.22, 0.38);
    let mesh_status = status_for_score(mesh_score, 0.20, 0.36);
    let texture_status = status_for_score(texture_score, 0.24, 0.40);
    let mut overall_status = RegressionStatus::Pass;
    for status in [sfm_status, dense_status, mesh_status, texture_status] {
        overall_status = overall_status.merge(status);
    }
    let overall_score =
        (sfm_score * 0.34 + dense_score * 0.28 + mesh_score * 0.24 + texture_score * 0.14)
            .clamp(0.0, 1.0);

    let mut failures = Vec::new();
    let mut warnings = Vec::new();
    push_gate_message(
        sfm_status,
        "sfm_score_below_minimum",
        "sfm_score_below_target",
        &mut failures,
        &mut warnings,
    );
    push_gate_message(
        dense_status,
        "dense_geometry_score_below_minimum",
        "dense_geometry_score_below_target",
        &mut failures,
        &mut warnings,
    );
    push_gate_message(
        mesh_status,
        "surface_mesh_score_below_minimum",
        "surface_mesh_score_below_target",
        &mut failures,
        &mut warnings,
    );
    push_gate_message(
        texture_status,
        "texture_readiness_below_minimum",
        "texture_readiness_below_target",
        &mut failures,
        &mut warnings,
    );
    if frame_count < 2 {
        failures.push("dataset_has_fewer_than_two_frames");
    } else if frame_count < 4 {
        warnings.push("dataset_has_limited_view_count");
    }
    if sfm_result.mean_track_views < 2.0 && feature_track_count > 0 {
        warnings.push("mean_track_views_below_two");
    }
    if tsdf_mesh_metrics.face_count == 0 && dense_point_count > 0 {
        warnings.push("dense_points_did_not_form_tsdf_mesh");
    }

    DatasetRegressionSummary {
        overall_status,
        sfm_status,
        dense_status,
        mesh_status,
        texture_status,
        sfm_score,
        dense_score,
        mesh_score,
        texture_score,
        overall_score,
        frame_count,
        pair_match_count,
        feature_track_count,
        sparse_point_count,
        dense_point_count,
        dense_depth_sample_count,
        dense_depth_cell_count,
        dense_depth_coverage: sfm_result.dense_depth_coverage,
        dense_depth_candidate_count: dense_candidate_metrics.candidate_count,
        dense_depth_candidate_mean_consistency: dense_candidate_metrics.mean_consistency,
        dense_depth_candidate_cross_view_ratio: dense_candidate_metrics.cross_view_candidate_ratio,
        dense_depth_candidate_weak_ratio: dense_candidate_metrics.weak_candidate_ratio,
        dense_fusion_group_count: sfm_result.dense_fusion_metrics.group_count,
        dense_fusion_cross_view_ratio: sfm_result.dense_fusion_metrics.cross_view_group_ratio,
        dense_fusion_track_aware_ratio: sfm_result.dense_fusion_metrics.track_aware_group_ratio,
        dense_fusion_mean_consistency: sfm_result.dense_fusion_metrics.mean_group_consistency,
        dense_fusion_weak_group_ratio: sfm_result.dense_fusion_metrics.weak_group_ratio,
        reconstruction_quality: sfm_result.reconstruction_quality,
        optimized_match_ratio: sfm_result.optimized_match_ratio,
        mean_track_views: sfm_result.mean_track_views,
        pose_stability: sfm_result.pose_stability,
        track_consistency: sfm_result.track_consistency,
        track_graph_mean_observation_count: track_graph_metrics.mean_observation_count,
        track_graph_long_track_ratio: track_graph_metrics.long_track_ratio,
        track_graph_weak_track_ratio: track_graph_metrics.weak_track_ratio,
        track_graph_mean_management_score: track_graph_metrics.mean_management_score,
        track_graph_frame_coverage_ratio: track_graph_metrics.frame_coverage_ratio,
        pose_graph_edge_count: pose_graph_metrics.edge_count,
        pose_graph_loop_edge_count: pose_graph_metrics.loop_edge_count,
        pose_graph_weak_loop_edge_ratio: pose_graph_metrics.weak_loop_edge_ratio,
        pose_graph_cycle_count: pose_graph_metrics.cycle_count,
        pose_graph_weak_cycle_ratio: pose_graph_metrics.weak_cycle_ratio,
        pose_graph_mean_cycle_residual: pose_graph_metrics.mean_cycle_residual,
        pose_graph_mean_constraint_confidence: pose_graph_metrics.mean_constraint_confidence,
        pose_graph_mean_constraint_residual: pose_graph_metrics.mean_constraint_residual,
        pose_graph_frame_coverage_ratio: pose_graph_metrics.frame_coverage_ratio,
        tsdf_support_score: tsdf_summary.support_score,
        tsdf_mesh_faces: tsdf_mesh_metrics.face_count,
        tsdf_mesh_largest_component_ratio: tsdf_mesh_metrics.largest_component_ratio,
        runtime_mesh_triangles: mesh_report
            .map(|report| report.runtime_triangles)
            .unwrap_or_default(),
        runtime_mesh_boundary_filled_loops: mesh_report
            .map(|report| report.boundary_filled_loops)
            .unwrap_or_default(),
        runtime_mesh_bridge_triangles: mesh_report
            .map(|report| report.bridge_triangles)
            .unwrap_or_default(),
        runtime_mesh_bridge_accepted_pairs: mesh_report
            .map(|report| report.bridge_accepted_pairs)
            .unwrap_or_default(),
        runtime_mesh_bridge_pair_checks: mesh_report
            .map(|report| report.bridge_pair_checks)
            .unwrap_or_default(),
        runtime_mesh_bridge_candidate_pairs: mesh_report
            .map(|report| report.bridge_candidate_pairs)
            .unwrap_or_default(),
        runtime_mesh_bridge_support_rejected: mesh_report
            .map(|report| report.bridge_support_rejected)
            .unwrap_or_default(),
        runtime_mesh_bridge_geometry_rejected: mesh_report
            .map(|report| report.bridge_geometry_rejected)
            .unwrap_or_default(),
        runtime_mesh_bridge_quality_rejected: mesh_report
            .map(|report| report.bridge_quality_rejected)
            .unwrap_or_default(),
        runtime_mesh_bridge_near_boundary_edges_after_bridge: mesh_report
            .map(|report| report.bridge_near_boundary_edges_after_bridge)
            .unwrap_or_default(),
        runtime_mesh_bridge_near_boundary_edges_after_repair: mesh_report
            .map(|report| report.bridge_near_boundary_edges_after_repair)
            .unwrap_or_default(),
        runtime_mesh_bridge_boundary_pressure_score: mesh_report
            .map(|report| report.bridge_boundary_pressure_score)
            .unwrap_or_default(),
        runtime_mesh_final_component_count: mesh_report
            .map(|report| report.final_component_count_after)
            .unwrap_or_default(),
        texture_readiness_score,
        texture_width: mesh_report
            .map(|report| report.texture_width as usize)
            .unwrap_or_default(),
        texture_height: mesh_report
            .map(|report| report.texture_height as usize)
            .unwrap_or_default(),
        texture_projection_coverage_ratio: mesh_report
            .map(|report| report.texture_projection_coverage_ratio)
            .unwrap_or_default(),
        texture_mean_visibility: mesh_report
            .map(|report| report.texture_mean_visibility)
            .unwrap_or_default(),
        texture_low_visibility_ratio: mesh_report
            .map(|report| report.texture_low_visibility_ratio)
            .unwrap_or_default(),
        texture_seam_color_delta: mesh_report
            .map(|report| report.texture_seam_color_delta)
            .unwrap_or_default(),
        texture_chart_exposure_variance: mesh_report
            .map(|report| report.texture_chart_exposure_variance)
            .unwrap_or_default(),
        texture_chart_coverage_ratio: mesh_report
            .map(|report| report.texture_chart_coverage_ratio)
            .unwrap_or_default(),
        ba_before_error: sfm_result.ba_metrics.before_mean_reprojection_error,
        ba_after_error: sfm_result.ba_metrics.after_mean_reprojection_error,
        ba_reprojection_improvement: sfm_result.ba_metrics.reprojection_improvement,
        ba_track_quality_improvement: sfm_result.ba_metrics.track_quality_improvement,
        failures,
        warnings,
    }
}

fn coverage_score(value: f32, target: f32) -> f32 {
    if target <= 1e-6 {
        1.0
    } else {
        (value / target).clamp(0.0, 1.0)
    }
}

fn status_for_score(score: f32, fail_threshold: f32, warn_threshold: f32) -> RegressionStatus {
    if score < fail_threshold {
        RegressionStatus::Fail
    } else if score < warn_threshold {
        RegressionStatus::Warn
    } else {
        RegressionStatus::Pass
    }
}

fn push_gate_message(
    status: RegressionStatus,
    fail_message: &'static str,
    warn_message: &'static str,
    failures: &mut Vec<&'static str>,
    warnings: &mut Vec<&'static str>,
) {
    match status {
        RegressionStatus::Fail => failures.push(fail_message),
        RegressionStatus::Warn => warnings.push(warn_message),
        RegressionStatus::Pass => {}
    }
}

fn build_dense_tsdf_mesh_triangles(sfm_result: &SfmResult) -> Vec<DenseTsdfTriangle> {
    const MAX_TSDF_MESH_TRIANGLES: usize = 1800;
    let Some(grid) = build_dense_tsdf_grid(sfm_result) else {
        return Vec::new();
    };

    let mut triangles = Vec::new();
    for z in 0..grid.resolution - 1 {
        for y in 0..grid.resolution - 1 {
            for x in 0..grid.resolution - 1 {
                let cube = collect_tsdf_mesh_cube(&grid, x, y, z);
                if cube.weights.iter().filter(|weight| **weight > 1e-5).count() < 4 {
                    continue;
                }
                if cube.values.iter().all(|value| *value < 0.0)
                    || cube.values.iter().all(|value| *value >= 0.0)
                {
                    continue;
                }
                let support = cube.weights.iter().sum::<f32>() / cube.weights.len() as f32;
                let min_abs_tsdf = cube
                    .values
                    .iter()
                    .map(|value| value.abs())
                    .fold(f32::INFINITY, f32::min);
                if support < 0.34 || min_abs_tsdf > 0.62 {
                    continue;
                }
                let continuity = tsdf_mesh_cube_continuity_score(&grid, x, y, z);
                if continuity < 0.06 && support < 0.58 {
                    continue;
                }
                let ranked_support =
                    support * (1.0 - min_abs_tsdf).clamp(0.0, 1.0) * (0.76 + continuity * 0.36);

                for tetra in TSDF_TETRAHEDRA {
                    let positions = [
                        cube.positions[tetra[0]],
                        cube.positions[tetra[1]],
                        cube.positions[tetra[2]],
                        cube.positions[tetra[3]],
                    ];
                    let values = [
                        cube.values[tetra[0]],
                        cube.values[tetra[1]],
                        cube.values[tetra[2]],
                        cube.values[tetra[3]],
                    ];
                    let weights = [
                        cube.weights[tetra[0]],
                        cube.weights[tetra[1]],
                        cube.weights[tetra[2]],
                        cube.weights[tetra[3]],
                    ];
                    if weights.iter().filter(|weight| **weight > 1e-5).count() < 3 {
                        continue;
                    }
                    for vertices in tsdf_tetrahedron_triangles(positions, values) {
                        triangles.push(DenseTsdfTriangle {
                            vertices,
                            color: cube.color,
                            support: ranked_support,
                        });
                    }
                }
            }
        }
    }

    triangles.sort_by(|lhs, rhs| rhs.support.total_cmp(&lhs.support));
    triangles.truncate(MAX_TSDF_MESH_TRIANGLES);
    triangles
}

fn tsdf_mesh_cube_continuity_score(grid: &DenseTsdfGrid, x: usize, y: usize, z: usize) -> f32 {
    let mut continuity_sum = 0.0_f32;
    let mut neighbor_count = 0.0_f32;

    for oz in -1_i32..=1 {
        for oy in -1_i32..=1 {
            for ox in -1_i32..=1 {
                let nx = x as i32 + ox;
                let ny = y as i32 + oy;
                let nz = z as i32 + oz;
                if nx < 0
                    || ny < 0
                    || nz < 0
                    || nx >= grid.resolution as i32 - 1
                    || ny >= grid.resolution as i32 - 1
                    || nz >= grid.resolution as i32 - 1
                {
                    continue;
                }

                let cube = collect_tsdf_mesh_cube(grid, nx as usize, ny as usize, nz as usize);
                if cube.weights.iter().filter(|weight| **weight > 1e-5).count() < 4 {
                    continue;
                }
                if cube.values.iter().all(|value| *value < 0.0)
                    || cube.values.iter().all(|value| *value >= 0.0)
                {
                    continue;
                }

                let support = cube.weights.iter().sum::<f32>() / cube.weights.len() as f32;
                let min_abs_tsdf = cube
                    .values
                    .iter()
                    .map(|value| value.abs())
                    .fold(f32::INFINITY, f32::min);
                let distance = ((ox * ox + oy * oy + oz * oz) as f32).sqrt().max(1.0);
                continuity_sum += support * (1.0 - min_abs_tsdf).clamp(0.0, 1.0) / distance;
                neighbor_count += 1.0 / distance;
            }
        }
    }

    if neighbor_count <= 1e-6 {
        0.0
    } else {
        (continuity_sum / neighbor_count).clamp(0.0, 1.0)
    }
}

fn build_dense_tsdf_mesh_artifact(sfm_result: &SfmResult) -> DenseTsdfMeshArtifact {
    use std::collections::{HashMap, HashSet};

    let triangles = build_dense_tsdf_mesh_triangles(sfm_result);
    let mut mesh = DenseTsdfMeshArtifact::default();
    mesh.metrics.raw_triangle_count = triangles.len();
    let mut vertex_map: HashMap<(i32, i32, i32), usize> = HashMap::new();
    let mut face_set: HashSet<[usize; 3]> = HashSet::new();
    let quantization = 20_000.0_f32;
    let min_area_sq = 1e-10_f32;

    for triangle in triangles {
        let normal = triangle_normal(triangle.vertices);
        if vector_length_sq(normal) <= 1e-8 || triangle_area_sq(triangle.vertices) <= min_area_sq {
            continue;
        }

        let mut face = [0usize; 3];
        for (slot, position) in triangle.vertices.iter().enumerate() {
            let key = quantized_vertex_key(*position, quantization);
            let index = if let Some(index) = vertex_map.get(&key).copied() {
                let vertex = &mut mesh.vertices[index];
                vertex.normal[0] += normal[0] * triangle.support;
                vertex.normal[1] += normal[1] * triangle.support;
                vertex.normal[2] += normal[2] * triangle.support;
                let total_support = vertex.support + triangle.support;
                if total_support > 1e-6 {
                    let existing_weight = vertex.support / total_support;
                    let new_weight = triangle.support / total_support;
                    vertex.color[0] =
                        vertex.color[0] * existing_weight + triangle.color[0] * new_weight;
                    vertex.color[1] =
                        vertex.color[1] * existing_weight + triangle.color[1] * new_weight;
                    vertex.color[2] =
                        vertex.color[2] * existing_weight + triangle.color[2] * new_weight;
                    vertex.support = total_support;
                }
                index
            } else {
                let index = mesh.vertices.len();
                mesh.vertices.push(DenseTsdfMeshVertex {
                    position: *position,
                    normal: [
                        normal[0] * triangle.support,
                        normal[1] * triangle.support,
                        normal[2] * triangle.support,
                    ],
                    color: triangle.color,
                    support: triangle.support,
                });
                vertex_map.insert(key, index);
                index
            };
            face[slot] = index;
        }

        if face[0] == face[1] || face[1] == face[2] || face[0] == face[2] {
            continue;
        }
        let mut key = face;
        key.sort_unstable();
        if face_set.insert(key) {
            mesh.faces.push(face);
        }
    }

    for vertex in &mut mesh.vertices {
        vertex.normal = normalize3(vertex.normal);
    }
    mesh.metrics.pre_filter_vertex_count = mesh.vertices.len();
    mesh.metrics.pre_filter_face_count = mesh.faces.len();
    let support_score = compute_dense_tsdf_summary(sfm_result).support_score;
    let filter_policy = adaptive_tsdf_component_filter_policy(&mesh, support_score);
    mesh.metrics.filter_min_faces = filter_policy.min_faces;
    mesh.metrics.filter_min_ratio = filter_policy.min_ratio;
    mesh.metrics.tsdf_support_score = support_score;
    let component_metrics = retain_significant_tsdf_components(
        &mut mesh,
        filter_policy.min_faces,
        filter_policy.min_ratio,
    );
    mesh.metrics.component_count = component_metrics.component_count;
    mesh.metrics.kept_component_count = component_metrics.kept_component_count;
    mesh.metrics.largest_component_faces = component_metrics.largest_component_faces;
    mesh.metrics.removed_face_count = mesh
        .metrics
        .pre_filter_face_count
        .saturating_sub(mesh.faces.len());
    mesh.metrics.largest_component_ratio = if mesh.metrics.pre_filter_face_count > 0 {
        mesh.metrics.largest_component_faces as f32 / mesh.metrics.pre_filter_face_count as f32
    } else {
        0.0
    };
    mesh.metrics.vertex_count = mesh.vertices.len();
    mesh.metrics.face_count = mesh.faces.len();
    mesh
}

#[derive(Debug, Clone, Copy)]
struct TsdfComponentFilterPolicy {
    min_faces: usize,
    min_ratio: f32,
}

fn adaptive_tsdf_component_filter_policy(
    mesh: &DenseTsdfMeshArtifact,
    support_score: f32,
) -> TsdfComponentFilterPolicy {
    let component_ids = tsdf_mesh_face_components(mesh);
    if component_ids.is_empty() {
        return TsdfComponentFilterPolicy {
            min_faces: 0,
            min_ratio: 0.0,
        };
    }

    let component_count = component_ids.iter().copied().max().unwrap_or(0) + 1;
    let face_count = mesh.faces.len().max(1);
    let fragmentation = (component_count as f32 / face_count as f32 * 64.0).clamp(0.0, 1.0);
    let support = support_score.clamp(0.0, 1.0);
    let min_faces = (8.0 + support * 8.0 + fragmentation * 10.0).round() as usize;
    let min_ratio = (0.05 + support * 0.04 + fragmentation * 0.05).clamp(0.04, 0.16);

    TsdfComponentFilterPolicy {
        min_faces: min_faces.clamp(6, 28),
        min_ratio,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TsdfComponentFilterMetrics {
    component_count: usize,
    kept_component_count: usize,
    largest_component_faces: usize,
}

fn retain_significant_tsdf_components(
    mesh: &mut DenseTsdfMeshArtifact,
    min_faces: usize,
    min_ratio: f32,
) -> TsdfComponentFilterMetrics {
    if mesh.faces.is_empty() {
        return TsdfComponentFilterMetrics::default();
    }

    let component_ids = tsdf_mesh_face_components(mesh);
    if component_ids.is_empty() {
        return TsdfComponentFilterMetrics::default();
    }
    let component_count = component_ids.iter().copied().max().unwrap_or(0) + 1;
    let mut sizes = vec![0usize; component_count];
    for component in &component_ids {
        sizes[*component] += 1;
    }
    let largest = sizes.iter().copied().max().unwrap_or(0);
    let keep_threshold = min_faces.max((largest as f32 * min_ratio).round() as usize);
    let kept_component_count = sizes.iter().filter(|size| **size >= keep_threshold).count();

    let mut kept_faces = Vec::with_capacity(mesh.faces.len());
    for (face_index, face) in mesh.faces.iter().copied().enumerate() {
        if sizes[component_ids[face_index]] >= keep_threshold {
            kept_faces.push(face);
        }
    }
    mesh.faces = kept_faces;
    compact_tsdf_mesh_vertices(mesh);
    TsdfComponentFilterMetrics {
        component_count,
        kept_component_count,
        largest_component_faces: largest,
    }
}

fn tsdf_mesh_face_components(mesh: &DenseTsdfMeshArtifact) -> Vec<usize> {
    let face_count = mesh.faces.len();
    let mut vertex_faces = vec![Vec::<usize>::new(); mesh.vertices.len()];
    for (face_index, face) in mesh.faces.iter().enumerate() {
        for vertex in face {
            if let Some(list) = vertex_faces.get_mut(*vertex) {
                list.push(face_index);
            }
        }
    }

    let mut components = vec![usize::MAX; face_count];
    let mut next_component = 0usize;
    for start in 0..face_count {
        if components[start] != usize::MAX {
            continue;
        }
        let mut stack = vec![start];
        components[start] = next_component;
        while let Some(face_index) = stack.pop() {
            for vertex in mesh.faces[face_index] {
                for &neighbor in &vertex_faces[vertex] {
                    if components[neighbor] == usize::MAX {
                        components[neighbor] = next_component;
                        stack.push(neighbor);
                    }
                }
            }
        }
        next_component += 1;
    }
    components
}

fn compact_tsdf_mesh_vertices(mesh: &mut DenseTsdfMeshArtifact) {
    let mut remap = vec![usize::MAX; mesh.vertices.len()];
    let mut compact_vertices = Vec::new();
    for face in &mut mesh.faces {
        for vertex in face {
            if remap[*vertex] == usize::MAX {
                remap[*vertex] = compact_vertices.len();
                compact_vertices.push(mesh.vertices[*vertex]);
            }
            *vertex = remap[*vertex];
        }
    }
    mesh.vertices = compact_vertices;
}

fn compute_dense_tsdf_summary(sfm_result: &SfmResult) -> DenseTsdfSummary {
    let Some(grid) = build_dense_tsdf_grid(sfm_result) else {
        return DenseTsdfSummary {
            resolution: 0,
            occupied_voxels: 0,
            surface_voxels: 0,
            mean_abs_tsdf: 1.0,
            support_score: 0.0,
            mean_confidence: 0.0,
            mean_supporting_views: 0.0,
            mean_depth_variance: 0.0,
        };
    };

    let mut occupied_voxels = 0usize;
    let mut surface_voxels = 0usize;
    let mut mean_abs_tsdf = 0.0f32;
    let mut mean_confidence = 0.0f32;
    let mut mean_supporting_views = 0.0f32;
    let mut mean_depth_variance = 0.0f32;

    for voxel in &grid.voxels {
        if voxel.weight_sum <= 1e-6 {
            continue;
        }
        occupied_voxels += 1;
        let tsdf = (voxel.weighted_tsdf_sum / voxel.weight_sum).clamp(-1.0, 1.0);
        let abs_tsdf = tsdf.abs();
        mean_abs_tsdf += abs_tsdf;
        mean_confidence += voxel.confidence_sum / voxel.weight_sum;
        mean_supporting_views += voxel.supporting_view_sum / voxel.weight_sum;
        mean_depth_variance += voxel.variance_sum / voxel.weight_sum;
        if abs_tsdf <= 0.32 {
            surface_voxels += 1;
        }
    }

    if occupied_voxels > 0 {
        let denom = occupied_voxels as f32;
        mean_abs_tsdf /= denom;
        mean_confidence /= denom;
        mean_supporting_views /= denom;
        mean_depth_variance /= denom;
    }

    let voxel_count = grid.resolution * grid.resolution * grid.resolution;
    let occupancy = occupied_voxels as f32 / voxel_count as f32;
    let surface_ratio = if occupied_voxels > 0 {
        surface_voxels as f32 / occupied_voxels as f32
    } else {
        0.0
    };
    let support_score = (surface_ratio * 0.45
        + occupancy.min(0.35) / 0.35 * 0.20
        + mean_confidence.clamp(0.0, 1.0) * 0.20
        + (mean_supporting_views / 4.0).clamp(0.0, 1.0) * 0.15)
        * (1.0 - mean_depth_variance / 0.30).clamp(0.35, 1.0);

    DenseTsdfSummary {
        resolution: grid.resolution,
        occupied_voxels,
        surface_voxels,
        mean_abs_tsdf,
        support_score: support_score.clamp(0.0, 1.0),
        mean_confidence,
        mean_supporting_views,
        mean_depth_variance,
    }
}

fn build_dense_tsdf_grid(sfm_result: &SfmResult) -> Option<DenseTsdfGrid> {
    if sfm_result.dense_points.is_empty() {
        return None;
    }

    let resolution = 18;
    let (min, max) = dense_point_bounds(&sfm_result.dense_points);
    let extent = [
        (max[0] - min[0]).max(1e-3),
        (max[1] - min[1]).max(1e-3),
        (max[2] - min[2]).max(1e-3),
    ];
    let max_extent = extent[0].max(extent[1]).max(extent[2]);
    let pad = (max_extent * 0.08).max(0.04);
    let padded_min = [min[0] - pad, min[1] - pad, min[2] - pad];
    let padded_extent = [
        (extent[0] + pad * 2.0).max(1e-3),
        (extent[1] + pad * 2.0).max(1e-3),
        (extent[2] + pad * 2.0).max(1e-3),
    ];
    let voxel_count = resolution * resolution * resolution;
    let mut voxels = vec![TsdfVoxel::default(); voxel_count];
    let cell_width = max_extent / resolution as f32;

    for point in &sfm_result.dense_points {
        splat_dense_point_into_tsdf_grid(
            point,
            resolution,
            padded_min,
            padded_extent,
            cell_width,
            &mut voxels,
        );
    }

    Some(DenseTsdfGrid {
        resolution,
        min: padded_min,
        extent: padded_extent,
        voxels,
    })
}

#[derive(Debug, Clone, Copy)]
struct TsdfMeshCube {
    positions: [[f32; 3]; 8],
    values: [f32; 8],
    weights: [f32; 8],
    color: [f32; 3],
}

fn collect_tsdf_mesh_cube(grid: &DenseTsdfGrid, x: usize, y: usize, z: usize) -> TsdfMeshCube {
    let positions = [
        voxel_center(x, y, z, grid.resolution, grid.min, grid.extent),
        voxel_center(x + 1, y, z, grid.resolution, grid.min, grid.extent),
        voxel_center(x + 1, y + 1, z, grid.resolution, grid.min, grid.extent),
        voxel_center(x, y + 1, z, grid.resolution, grid.min, grid.extent),
        voxel_center(x, y, z + 1, grid.resolution, grid.min, grid.extent),
        voxel_center(x + 1, y, z + 1, grid.resolution, grid.min, grid.extent),
        voxel_center(x + 1, y + 1, z + 1, grid.resolution, grid.min, grid.extent),
        voxel_center(x, y + 1, z + 1, grid.resolution, grid.min, grid.extent),
    ];
    let samples = [
        tsdf_voxel_sample(grid, x, y, z),
        tsdf_voxel_sample(grid, x + 1, y, z),
        tsdf_voxel_sample(grid, x + 1, y + 1, z),
        tsdf_voxel_sample(grid, x, y + 1, z),
        tsdf_voxel_sample(grid, x, y, z + 1),
        tsdf_voxel_sample(grid, x + 1, y, z + 1),
        tsdf_voxel_sample(grid, x + 1, y + 1, z + 1),
        tsdf_voxel_sample(grid, x, y + 1, z + 1),
    ];

    let mut color = [0.0_f32; 3];
    let mut color_weight = 0.0_f32;
    for sample in samples {
        color[0] += sample.color[0] * sample.weight;
        color[1] += sample.color[1] * sample.weight;
        color[2] += sample.color[2] * sample.weight;
        color_weight += sample.weight;
    }
    if color_weight > 1e-6 {
        color[0] /= color_weight;
        color[1] /= color_weight;
        color[2] /= color_weight;
    } else {
        color = [0.62, 0.68, 0.74];
    }

    TsdfMeshCube {
        positions,
        values: [
            samples[0].tsdf,
            samples[1].tsdf,
            samples[2].tsdf,
            samples[3].tsdf,
            samples[4].tsdf,
            samples[5].tsdf,
            samples[6].tsdf,
            samples[7].tsdf,
        ],
        weights: [
            samples[0].weight,
            samples[1].weight,
            samples[2].weight,
            samples[3].weight,
            samples[4].weight,
            samples[5].weight,
            samples[6].weight,
            samples[7].weight,
        ],
        color,
    }
}

#[derive(Debug, Clone, Copy)]
struct TsdfVoxelSample {
    tsdf: f32,
    weight: f32,
    color: [f32; 3],
}

fn tsdf_voxel_sample(grid: &DenseTsdfGrid, x: usize, y: usize, z: usize) -> TsdfVoxelSample {
    let voxel = grid.voxels[voxel_index(grid.resolution, x, y, z)];
    if voxel.weight_sum <= 1e-6 {
        return TsdfVoxelSample {
            tsdf: 1.0,
            weight: 0.0,
            color: [0.62, 0.68, 0.74],
        };
    }
    TsdfVoxelSample {
        tsdf: (voxel.weighted_tsdf_sum / voxel.weight_sum).clamp(-1.0, 1.0),
        weight: voxel.weight_sum,
        color: [
            voxel.color_sum[0] / voxel.weight_sum,
            voxel.color_sum[1] / voxel.weight_sum,
            voxel.color_sum[2] / voxel.weight_sum,
        ],
    }
}

fn tsdf_tetrahedron_triangles(positions: [[f32; 3]; 4], values: [f32; 4]) -> Vec<[[f32; 3]; 3]> {
    let inside: Vec<usize> = (0..4).filter(|&index| values[index] >= 0.0).collect();
    let outside: Vec<usize> = (0..4).filter(|&index| values[index] < 0.0).collect();

    match inside.len() {
        0 | 4 => Vec::new(),
        1 => {
            let i = inside[0];
            vec![[
                interpolate_zero_crossing(
                    positions[i],
                    positions[outside[0]],
                    values[i],
                    values[outside[0]],
                ),
                interpolate_zero_crossing(
                    positions[i],
                    positions[outside[1]],
                    values[i],
                    values[outside[1]],
                ),
                interpolate_zero_crossing(
                    positions[i],
                    positions[outside[2]],
                    values[i],
                    values[outside[2]],
                ),
            ]]
        }
        2 => {
            let i0 = inside[0];
            let i1 = inside[1];
            let o0 = outside[0];
            let o1 = outside[1];
            let p0 =
                interpolate_zero_crossing(positions[i0], positions[o0], values[i0], values[o0]);
            let p1 =
                interpolate_zero_crossing(positions[i0], positions[o1], values[i0], values[o1]);
            let p2 =
                interpolate_zero_crossing(positions[i1], positions[o0], values[i1], values[o0]);
            let p3 =
                interpolate_zero_crossing(positions[i1], positions[o1], values[i1], values[o1]);
            vec![[p0, p1, p2], [p2, p1, p3]]
        }
        3 => {
            let o = outside[0];
            vec![[
                interpolate_zero_crossing(
                    positions[o],
                    positions[inside[0]],
                    values[o],
                    values[inside[0]],
                ),
                interpolate_zero_crossing(
                    positions[o],
                    positions[inside[2]],
                    values[o],
                    values[inside[2]],
                ),
                interpolate_zero_crossing(
                    positions[o],
                    positions[inside[1]],
                    values[o],
                    values[inside[1]],
                ),
            ]]
        }
        _ => Vec::new(),
    }
}

fn interpolate_zero_crossing(a: [f32; 3], b: [f32; 3], va: f32, vb: f32) -> [f32; 3] {
    let delta = vb - va;
    let t = if delta.abs() <= 1e-6 {
        0.5
    } else {
        (-va / delta).clamp(0.0, 1.0)
    };
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn splat_dense_point_into_tsdf_grid(
    point: &DensePoint,
    resolution: usize,
    min: [f32; 3],
    extent: [f32; 3],
    cell_width: f32,
    voxels: &mut [TsdfVoxel],
) {
    let normal = normalize3(point.normal_hint);
    let truncation = (0.025 + point.depth_variance * 0.20).clamp(0.018, 0.09);
    let influence_radius = (truncation * 2.2).max(cell_width * 1.8).max(0.035);
    let min_index = point_to_voxel_index(
        [
            point.position[0] - influence_radius,
            point.position[1] - influence_radius,
            point.position[2] - influence_radius,
        ],
        resolution,
        min,
        extent,
    );
    let max_index = point_to_voxel_index(
        [
            point.position[0] + influence_radius,
            point.position[1] + influence_radius,
            point.position[2] + influence_radius,
        ],
        resolution,
        min,
        extent,
    );

    for z in min_index[2]..=max_index[2] {
        for y in min_index[1]..=max_index[1] {
            for x in min_index[0]..=max_index[0] {
                let center = voxel_center(x, y, z, resolution, min, extent);
                let delta = [
                    center[0] - point.position[0],
                    center[1] - point.position[1],
                    center[2] - point.position[2],
                ];
                let signed_distance = dot3(delta, normal);
                if signed_distance.abs() > truncation * 1.8 {
                    continue;
                }
                let tangent = [
                    delta[0] - normal[0] * signed_distance,
                    delta[1] - normal[1] * signed_distance,
                    delta[2] - normal[2] * signed_distance,
                ];
                let tangent_distance_sq =
                    tangent[0] * tangent[0] + tangent[1] * tangent[1] + tangent[2] * tangent[2];
                if tangent_distance_sq > influence_radius * influence_radius {
                    continue;
                }

                let tangent_weight =
                    (-(tangent_distance_sq) / (2.0 * influence_radius * influence_radius)).exp();
                let variance_weight = (1.0 - point.depth_variance / 0.30).clamp(0.2, 1.0);
                let weight = point.confidence * tangent_weight * variance_weight;
                if weight <= 1e-5 {
                    continue;
                }
                let tsdf = (signed_distance / truncation).clamp(-1.0, 1.0);
                let index = voxel_index(resolution, x, y, z);
                voxels[index].weighted_tsdf_sum += tsdf * weight;
                voxels[index].weight_sum += weight;
                voxels[index].confidence_sum += point.confidence * weight;
                voxels[index].supporting_view_sum += point.supporting_views as f32 * weight;
                voxels[index].variance_sum += point.depth_variance * weight;
                voxels[index].color_sum[0] += point.color[0] * weight;
                voxels[index].color_sum[1] += point.color[1] * weight;
                voxels[index].color_sum[2] += point.color[2] * weight;
            }
        }
    }
}

fn dense_point_bounds(points: &[DensePoint]) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for point in points {
        for axis in 0..3 {
            min[axis] = min[axis].min(point.position[axis]);
            max[axis] = max[axis].max(point.position[axis]);
        }
    }
    (min, max)
}

fn point_to_voxel_index(
    point: [f32; 3],
    resolution: usize,
    min: [f32; 3],
    extent: [f32; 3],
) -> [usize; 3] {
    [
        axis_to_voxel_index(point[0], resolution, min[0], extent[0]),
        axis_to_voxel_index(point[1], resolution, min[1], extent[1]),
        axis_to_voxel_index(point[2], resolution, min[2], extent[2]),
    ]
}

fn axis_to_voxel_index(value: f32, resolution: usize, min: f32, extent: f32) -> usize {
    let normalized = ((value - min) / extent).clamp(0.0, 0.999_999);
    (normalized * resolution as f32) as usize
}

fn voxel_center(
    x: usize,
    y: usize,
    z: usize,
    resolution: usize,
    min: [f32; 3],
    extent: [f32; 3],
) -> [f32; 3] {
    [
        min[0] + (x as f32 + 0.5) / resolution as f32 * extent[0],
        min[1] + (y as f32 + 0.5) / resolution as f32 * extent[1],
        min[2] + (z as f32 + 0.5) / resolution as f32 * extent[2],
    ]
}

fn voxel_index(resolution: usize, x: usize, y: usize, z: usize) -> usize {
    z * resolution * resolution + y * resolution + x
}

fn normalize3(vector: [f32; 3]) -> [f32; 3] {
    let len_sq = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
    if len_sq <= 1e-10 {
        [0.0, 0.0, 1.0]
    } else {
        let inv_len = len_sq.sqrt().recip();
        [
            vector[0] * inv_len,
            vector[1] * inv_len,
            vector[2] * inv_len,
        ]
    }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn quantized_vertex_key(position: [f32; 3], scale: f32) -> (i32, i32, i32) {
    (
        (position[0] * scale).round() as i32,
        (position[1] * scale).round() as i32,
        (position[2] * scale).round() as i32,
    )
}

fn triangle_normal(triangle: [[f32; 3]; 3]) -> [f32; 3] {
    let ab = [
        triangle[1][0] - triangle[0][0],
        triangle[1][1] - triangle[0][1],
        triangle[1][2] - triangle[0][2],
    ];
    let ac = [
        triangle[2][0] - triangle[0][0],
        triangle[2][1] - triangle[0][1],
        triangle[2][2] - triangle[0][2],
    ];
    normalize3([
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ])
}

fn triangle_area_sq(triangle: [[f32; 3]; 3]) -> f32 {
    let ab = [
        triangle[1][0] - triangle[0][0],
        triangle[1][1] - triangle[0][1],
        triangle[1][2] - triangle[0][2],
    ];
    let ac = [
        triangle[2][0] - triangle[0][0],
        triangle[2][1] - triangle[0][1],
        triangle[2][2] - triangle[0][2],
    ];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    vector_length_sq(cross) * 0.25
}

fn vector_length_sq(vector: [f32; 3]) -> f32 {
    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]
}

fn json_vec3(vector: [f32; 3]) -> String {
    format!("[{:.6},{:.6},{:.6}]", vector[0], vector[1], vector[2])
}

fn json_vec2(vector: [f32; 2]) -> String {
    format!("[{:.6},{:.6}]", vector[0], vector[1])
}

fn json_color3(color: [f32; 3]) -> String {
    format!(
        "[{:.6},{:.6},{:.6}]",
        color[0].clamp(0.0, 1.0),
        color[1].clamp(0.0, 1.0),
        color[2].clamp(0.0, 1.0)
    )
}

fn json_string_array(values: &[&str]) -> String {
    let mut json = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        json.push('"');
        json.push_str(&escape_json(value));
        json.push('"');
    }
    json.push(']');
    json
}

#[derive(Debug, Clone)]
struct StageManifestEntry {
    name: String,
    json: String,
    complete: bool,
    artifact_count: usize,
    missing_count: usize,
    stage_fingerprint: u64,
}

fn json_stage_manifest_entry(
    output_dir: &Path,
    name: &str,
    status: &str,
    score: f32,
    metrics: &[(&str, usize)],
    artifacts: &[&str],
) -> StageManifestEntry {
    let artifact_summary = stage_artifact_summary(output_dir, artifacts);
    let mut json = String::new();
    let _ = write!(
        json,
        "{{\"name\":\"{}\",\"status\":\"{}\",\"score\":{:.6},\"complete\":{},\"artifact_count\":{},\"missing_artifact_count\":{},\"stage_fingerprint\":\"{:016x}\",\"metrics\":{{",
        escape_json(name),
        escape_json(status),
        score,
        artifact_summary.missing_count == 0,
        artifact_summary.artifact_count,
        artifact_summary.missing_count,
        artifact_summary.stage_fingerprint
    );
    for (index, (metric_name, value)) in metrics.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let _ = write!(json, "\"{}\":{}", escape_json(metric_name), value);
    }
    let _ = write!(json, "}},\"artifacts\":{}", artifact_summary.artifacts_json);
    json.push('}');
    StageManifestEntry {
        name: name.to_string(),
        json,
        complete: artifact_summary.missing_count == 0,
        artifact_count: artifact_summary.artifact_count,
        missing_count: artifact_summary.missing_count,
        stage_fingerprint: artifact_summary.stage_fingerprint,
    }
}

fn stage_cache_key(base_cache_key: &str, stage: &StageManifestEntry) -> String {
    let mut hash = 0xcbf29ce484222325_u64;
    hash = hash_string(hash, base_cache_key);
    hash = hash_string(hash, &stage.name);
    hash = hash_u64(hash, stage.artifact_count as u64);
    hash = hash_u64(hash, stage.missing_count as u64);
    hash = hash_u64(hash, stage.stage_fingerprint);
    format!("{hash:016x}")
}

#[derive(Debug, Clone)]
struct StageArtifactSummary {
    artifacts_json: String,
    artifact_count: usize,
    missing_count: usize,
    stage_fingerprint: u64,
}

fn stage_artifact_summary(output_dir: &Path, artifacts: &[&str]) -> StageArtifactSummary {
    let mut json = String::from("[");
    let mut missing_count = 0usize;
    let mut stage_fingerprint = 0xcbf29ce484222325_u64;
    for (index, artifact) in artifacts.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let path = output_dir.join(artifact);
        let metadata = fs::metadata(&path).ok();
        let exists = metadata.is_some();
        let byte_count = metadata.map(|metadata| metadata.len()).unwrap_or_default();
        let fingerprint = file_fingerprint(&path).unwrap_or_default();
        if !exists {
            missing_count += 1;
        }
        stage_fingerprint ^= fingerprint;
        stage_fingerprint = stage_fingerprint.wrapping_mul(0x100000001b3);
        stage_fingerprint ^= byte_count;
        stage_fingerprint = stage_fingerprint.wrapping_mul(0x100000001b3);
        let _ = write!(
            json,
            "{{\"name\":\"{}\",\"exists\":{},\"byte_count\":{},\"fingerprint\":\"{:016x}\"}}",
            escape_json(artifact),
            exists,
            byte_count,
            fingerprint
        );
    }
    json.push(']');
    StageArtifactSummary {
        artifacts_json: json,
        artifact_count: artifacts.len(),
        missing_count,
        stage_fingerprint,
    }
}

fn pipeline_cache_key_for_sfm_result(
    metadata: Option<&PipelineRunMetadata>,
    sfm_result: &SfmResult,
) -> String {
    let frames: Vec<_> = sfm_result
        .frames
        .iter()
        .map(|frame| PipelineCacheInputFrame {
            path: frame.path.clone(),
            width: frame.width,
            height: frame.height,
            fingerprint: file_fingerprint(&frame.path).unwrap_or_default(),
        })
        .collect();
    pipeline_cache_key(metadata, &frames)
}

fn json_cache_string(cache_key: &str) -> String {
    format!("\"{}\"", escape_json(cache_key))
}

fn json_run_metadata(metadata: Option<&PipelineRunMetadata>) -> String {
    let Some(metadata) = metadata else {
        return "{\"available\":false}".to_string();
    };
    format!(
        "{{\"available\":true,\"input_path\":{},\"texture_size\":{},\"delight_enabled\":{},\"device\":\"{}\",\"api\":\"{}\",\"camera_focal_length_mm\":{},\"camera_equivalent_focal_length_mm\":{}}}",
        path_to_json_string(Path::new(&metadata.input_path)),
        metadata.texture_size,
        metadata.delight_enabled,
        escape_json(&metadata.device),
        escape_json(&metadata.api),
        json_optional_f32(metadata.camera_focal_length_mm),
        json_optional_f32(metadata.camera_equivalent_focal_length_mm)
    )
}

fn json_manifest_input_frames(sfm_result: &SfmResult) -> String {
    let mut json = String::from("[");
    for (index, frame) in sfm_result.frames.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        let fingerprint = file_fingerprint(&frame.path).unwrap_or_default();
        let byte_count = fs::metadata(&frame.path)
            .map(|metadata| metadata.len())
            .unwrap_or_default();
        let _ = write!(
            json,
            "{{\"index\":{},\"path\":{},\"width\":{},\"height\":{},\"byte_count\":{},\"fingerprint\":\"{:016x}\"}}",
            frame.frame_index,
            path_to_json_string(&frame.path),
            frame.width,
            frame.height,
            byte_count,
            fingerprint
        );
    }
    json.push(']');
    json
}

fn hash_string(mut hash: u64, value: &str) -> u64 {
    for byte in value.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn hash_u64(mut hash: u64, value: u64) -> u64 {
    for byte in value.to_le_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn hash_optional_f32(hash: u64, value: Option<f32>) -> u64 {
    match value {
        Some(value) => hash_u64(hash_u64(hash, 1), value.to_bits() as u64),
        None => hash_u64(hash, 0),
    }
}

fn json_optional_f32(value: Option<f32>) -> String {
    value
        .map(|value| format!("{value:.6}"))
        .unwrap_or_else(|| "null".to_string())
}

fn json_optional_str(value: Option<&str>) -> String {
    value
        .map(|value| format!("\"{}\"", escape_json(value)))
        .unwrap_or_else(|| "null".to_string())
}

fn file_fingerprint(path: &Path) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut hash = 0xcbf29ce484222325_u64;
    let mut buffer = [0_u8; 8192];
    loop {
        let len = file.read(&mut buffer).ok()?;
        if len == 0 {
            break;
        }
        for byte in &buffer[..len] {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    Some(hash)
}

fn push_json_field(name: &str, value: &str, is_last: bool, buffer: &mut String) {
    let _ = write!(buffer, "  \"{}\": {}", escape_json(name), value);
    if is_last {
        buffer.push('\n');
    } else {
        buffer.push_str(",\n");
    }
}

fn push_json_number(name: &str, value: usize, is_last: bool, buffer: &mut String) {
    push_json_field(name, &value.to_string(), is_last, buffer);
}

fn push_json_float(name: &str, value: f32, is_last: bool, buffer: &mut String) {
    push_json_field(name, &format!("{value:.6}"), is_last, buffer);
}

fn path_to_json_string(path: &Path) -> String {
    format!("\"{}\"", escape_json(&path.display().to_string()))
}

fn escape_json(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn to_color_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::{
        DenseTsdfMeshArtifact, DenseTsdfMeshVertex, MeshGenerationReport, PipelineRunMetadata,
        adaptive_tsdf_component_filter_policy, apply_dense_geometry_checkpoint,
        build_dense_tsdf_grid, compute_dense_tsdf_summary, load_dense_geometry_checkpoint_json,
        load_sfm_checkpoint_json, path_to_json_string, pipeline_cache_key_for_sfm_result,
        retain_significant_tsdf_components, save_reconstruction_artifacts,
        save_reconstruction_artifacts_with_mesh_report,
        save_reconstruction_artifacts_with_metadata, tsdf_mesh_cube_continuity_score,
    };
    use crate::pipeline::mesh_generator::TextureChartStat;
    use crate::pipeline::sfm::{
        BoundingBox, CameraIntrinsics, CameraIntrinsicsSource, CameraPose, DenseDepthCell,
        DenseDepthSample, DensePoint, Descriptor, Feature, FeatureObservation, FeatureTrack,
        FrameInfo, FramePairMatch, Keypoint, Match, SfmResult, SparsePoint,
    };
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn saves_reconstruction_artifact_files() {
        let output_dir = std::env::temp_dir().join("aiholoimager_rust_artifacts");
        let _ = fs::remove_dir_all(&output_dir);
        fs::create_dir_all(&output_dir).expect("output dir should be created");
        let output_path = output_dir.join("Mesh.glb");
        let sfm_result = SfmResult {
            frames: vec![FrameInfo {
                path: PathBuf::from("frame_00.png"),
                frame_index: 0,
                width: 16,
                height: 16,
                intrinsics: CameraIntrinsics {
                    focal_x: 18.4,
                    focal_y: 18.4,
                    principal_x: 8.0,
                    principal_y: 8.0,
                    source: CameraIntrinsicsSource::EquivalentFocalOverride,
                    confidence: 0.85,
                    sensor_diagonal_mm: Some(6.52),
                    camera_make: Some("Xiaomi"),
                    camera_model: Some("REDMI Turbo 4"),
                    radial_k1: -0.12,
                    radial_k2: 0.03,
                },
                used_external_features: true,
                average_luma: 0.5,
                contrast: 0.2,
                edge_density: 0.1,
                average_color: [0.4, 0.5, 0.6],
                features: vec![Feature {
                    keypoint: Keypoint {
                        x: 4.0,
                        y: 5.0,
                        response: 0.75,
                    },
                    descriptor: Descriptor { values: [0.04; 25] },
                    color: [0.4, 0.5, 0.6],
                }],
            }],
            pair_matches: vec![FramePairMatch {
                source_frame: 0,
                target_frame: 0,
                matches: vec![Match {
                    source_feature: 0,
                    target_feature: 0,
                    score: 0.9,
                }],
                mean_score: 0.9,
                inlier_ratio: 0.8,
                mean_motion: [0.0, 0.0],
                used_external_matches: true,
            }],
            feature_tracks: vec![FeatureTrack {
                observations: vec![FeatureObservation {
                    frame_index: 0,
                    feature_index: 0,
                }],
                mean_score: 0.85,
            }],
            camera_poses: vec![CameraPose {
                translation: [0.1, 0.2, 0.3],
                yaw_radians: 0.25,
            }],
            sparse_points: vec![SparsePoint {
                position: [0.0, 0.1, 0.2],
                confidence: 0.75,
                view_count: 3,
                color: [1.0, 0.5, 0.25],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 0.2,
                depth_tolerance: 0.05,
                reprojection_error: 0.04,
                track_quality: 0.9,
            }],
            dense_depth_samples: Vec::new(),
            dense_depth_grid: Vec::new(),
            dense_points: vec![
                DensePoint {
                    position: [0.0, 0.0, 0.0],
                    confidence: 0.8,
                    supporting_views: 3,
                    color: [0.6, 0.5, 0.4],
                    normal_hint: [0.0, 0.0, 1.0],
                    depth_variance: 0.01,
                    propagated_support_ratio: 0.0,
                },
                DensePoint {
                    position: [0.05, 0.0, 0.0],
                    confidence: 0.7,
                    supporting_views: 2,
                    color: [0.6, 0.5, 0.4],
                    normal_hint: [0.0, 0.0, 1.0],
                    depth_variance: 0.02,
                    propagated_support_ratio: 0.0,
                },
            ],
            sparse_bounds: BoundingBox {
                min: [-0.1, -0.2, -0.3],
                max: [0.4, 0.5, 0.6],
            },
            point_count: 12,
            dense_point_count: 2,
            dense_depth_cell_count: 0,
            estimated_radius: 0.7,
            center_offset: [0.0, -0.1, 0.0],
            delight_applied: true,
            average_aspect_ratio: 1.0,
            average_brightness: 0.5,
            feature_strength: 0.6,
            reconstruction_quality: 0.42,
            optimized_match_ratio: 0.8,
            mean_track_views: 2.5,
            pose_stability: 0.9,
            track_consistency: 0.85,
            dense_depth_coverage: 0.0,
            dense_depth_candidate_metrics: Default::default(),
            dense_fusion_metrics: Default::default(),
            pose_graph_metrics: Default::default(),
            track_graph_metrics: Default::default(),
            ba_metrics: Default::default(),
        };

        save_reconstruction_artifacts(&output_path, &sfm_result).expect("artifacts should save");

        let report = fs::read_to_string(output_dir.join("ReconstructionReport.json"))
            .expect("report should exist");
        let ply =
            fs::read_to_string(output_dir.join("SparsePoints.ply")).expect("ply should exist");
        let dense_ply =
            fs::read_to_string(output_dir.join("DensePoints.ply")).expect("dense ply should exist");
        let dense_candidates = fs::read_to_string(output_dir.join("DenseDepthCandidates.csv"))
            .expect("dense candidate csv should exist");
        let dense_grid = fs::read_to_string(output_dir.join("DenseDepthGrid.csv"))
            .expect("dense grid csv should exist");
        let dense_tsdf = fs::read_to_string(output_dir.join("DenseTsdfVoxels.csv"))
            .expect("dense tsdf csv should exist");
        let dense_tsdf_surface = fs::read_to_string(output_dir.join("DenseTsdfSurface.ply"))
            .expect("dense tsdf surface ply should exist");
        let dense_tsdf_mesh = fs::read_to_string(output_dir.join("DenseTsdfMesh.ply"))
            .expect("dense tsdf mesh ply should exist");
        let regression = fs::read_to_string(output_dir.join("DatasetRegressionSummary.json"))
            .expect("dataset regression summary should exist");
        let csv = fs::read_to_string(output_dir.join("CameraPoses.csv")).expect("csv should exist");
        let sfm_features = fs::read_to_string(output_dir.join("SfmFeatures.csv"))
            .expect("sfm features csv should exist");
        let sfm_matches = fs::read_to_string(output_dir.join("SfmMatches.csv"))
            .expect("sfm matches csv should exist");
        let sfm_tracks = fs::read_to_string(output_dir.join("SfmTracks.csv"))
            .expect("sfm tracks csv should exist");
        let sfm_summary = fs::read_to_string(output_dir.join("SfmSummary.json"))
            .expect("sfm summary json should exist");
        let sfm_checkpoint = fs::read_to_string(output_dir.join("SfmCheckpoint.json"))
            .expect("sfm checkpoint should exist");
        let dense_checkpoint = fs::read_to_string(output_dir.join("DenseGeometryCheckpoint.json"))
            .expect("dense geometry checkpoint should exist");
        let manifest = fs::read_to_string(output_dir.join("PipelineStageManifest.json"))
            .expect("pipeline stage manifest should exist");
        let cache_plan = fs::read_to_string(output_dir.join("PipelineStageCachePlan.json"))
            .expect("pipeline stage cache plan should exist");

        assert!(report.contains("\"sparse_point_count\": 1"));
        assert!(report.contains("\"reconstruction_quality\": 0.420000"));
        assert!(report.contains("\"dense_depth_candidate_summary\""));
        assert!(report.contains("\"dense_tsdf_summary\""));
        assert!(report.contains("\"dense_tsdf_mesh_summary\""));
        assert!(report.contains("\"runtime_mesh_summary\""));
        assert!(report.contains("\"mesh_prior_summary\""));
        assert!(report.contains("\"available\":false"));
        assert!(report.contains("\"ai_prior_enabled\":false"));
        assert!(report.contains("\"dataset_regression_summary\""));
        assert!(report.contains("\"bundle_adjustment_summary\""));
        assert!(report.contains("\"pose_graph_summary\""));
        assert!(report.contains("\"track_graph_summary\""));
        assert!(report.contains("\"reprojection_improvement\""));
        assert!(report.contains("\"mean_constraint_residual\""));
        assert!(report.contains("\"mean_cycle_residual\""));
        assert!(report.contains("\"mean_observation_count\""));
        assert!(report.contains("\"support_score\""));
        assert!(report.contains("\"filter_min_faces\""));
        assert!(manifest.contains("\"schema\":\"aiholoimager_rust.pipeline_stage_manifest.v1\""));
        assert!(manifest.contains("\"cache_key_ready\":true"));
        assert!(manifest.contains("\"cache_key\":\""));
        assert!(manifest.contains("\"run_metadata\":{\"available\":false}"));
        assert!(manifest.contains("\"input_frames\":["));
        assert!(manifest.contains("\"path\":\"frame_00.png\""));
        assert!(manifest.contains("\"fingerprint\":\"0000000000000000\""));
        assert!(manifest.contains("\"resume_ready\":false"));
        assert!(manifest.contains("\"name\":\"sfm\""));
        assert!(manifest.contains("\"name\":\"dense_geometry\""));
        assert!(manifest.contains("\"name\":\"surface_mesh\""));
        assert!(manifest.contains("\"name\":\"texture\""));
        assert!(manifest.contains("\"name\":\"reporting\""));
        assert!(manifest.contains("\"SparsePoints.ply\""));
        assert!(manifest.contains("\"SfmFeatures.csv\""));
        assert!(manifest.contains("\"SfmMatches.csv\""));
        assert!(manifest.contains("\"SfmTracks.csv\""));
        assert!(manifest.contains("\"SfmSummary.json\""));
        assert!(manifest.contains("\"SfmCheckpoint.json\""));
        assert!(manifest.contains("\"DenseGeometryCheckpoint.json\""));
        assert!(manifest.contains("\"DatasetRegressionSummary.json\""));
        assert!(manifest.contains("\"exists\":true"));
        assert!(manifest.contains("\"byte_count\":"));
        assert!(manifest.contains("\"fingerprint\":\""));
        assert!(manifest.contains("\"complete\":false"));
        assert!(manifest.contains("\"artifact_count\":"));
        assert!(manifest.contains("\"missing_artifact_count\":4"));
        assert!(manifest.contains("\"stage_fingerprint\":\""));
        assert!(
            cache_plan.contains("\"schema\":\"aiholoimager_rust.pipeline_stage_cache_plan.v1\"")
        );
        assert!(
            cache_plan
                .contains("\"cache_strategy\":\"full_pipeline_safe_skip_then_stage_checkpoints\"")
        );
        assert!(cache_plan.contains("\"full_resume_ready\":false"));
        assert!(cache_plan.contains("\"name\":\"sfm\""));
        assert!(cache_plan.contains("\"name\":\"dense_geometry\""));
        assert!(cache_plan.contains("\"name\":\"surface_mesh\""));
        assert!(cache_plan.contains("\"name\":\"texture\""));
        assert!(cache_plan.contains("\"name\":\"reporting\""));
        assert!(
            cache_plan.contains("\"dependencies\":[\"sfm\",\"dense_geometry\",\"surface_mesh\"]")
        );
        assert!(cache_plan.contains("\"reload_supported\":true"));
        assert!(cache_plan.contains("\"reload_status\":\"restore_supported\""));
        assert!(
            cache_plan
                .matches("\"reload_status\":\"restore_supported\"")
                .count()
                >= 2
        );
        assert!(cache_plan.contains("\"reload_status\":\"diagnostic_only\""));
        assert!(sfm_checkpoint.contains("\"schema\": \"aiholoimager_rust.sfm_checkpoint.v1\""));
        assert!(sfm_checkpoint.contains("\"cache_key\": \""));
        assert!(sfm_checkpoint.contains("\"pair_matches\""));
        assert!(sfm_checkpoint.contains("\"feature_tracks\""));
        assert!(sfm_checkpoint.contains("\"camera_poses\""));
        assert!(sfm_checkpoint.contains("\"source\":\"equivalent_focal_override\""));
        assert!(sfm_checkpoint.contains("\"confidence\":0.850000"));
        assert!(sfm_checkpoint.contains("\"sensor_diagonal_mm\":6.520000"));
        assert!(sfm_checkpoint.contains("\"camera_make\":\"Xiaomi\""));
        assert!(sfm_checkpoint.contains("\"camera_model\":\"REDMI Turbo 4\""));
        assert!(sfm_checkpoint.contains("\"radial_k1\":-0.120000"));
        assert!(sfm_checkpoint.contains("\"radial_k2\":0.030000"));
        assert!(sfm_checkpoint.contains("\"used_external_features\":true"));
        assert!(sfm_checkpoint.contains("\"used_external_matches\":true"));
        assert!(sfm_summary.contains("\"intrinsics_source\":\"equivalent_focal_override\""));
        assert!(sfm_summary.contains("\"intrinsics_confidence\":0.850000"));
        assert!(sfm_summary.contains("\"sensor_diagonal_mm\":6.520000"));
        assert!(sfm_summary.contains("\"camera_make\":\"Xiaomi\""));
        assert!(sfm_summary.contains("\"camera_model\":\"REDMI Turbo 4\""));
        assert!(sfm_summary.contains("\"radial_k1\":-0.120000"));
        assert!(sfm_summary.contains("\"radial_k2\":0.030000"));
        assert!(sfm_summary.contains("\"external_feature_frame_count\": 1"));
        assert!(sfm_summary.contains("\"external_feature_frame_ratio\": 1.000000"));
        assert!(sfm_summary.contains("\"external_match_pair_count\": 1"));
        assert!(sfm_summary.contains("\"external_match_pair_ratio\": 1.000000"));
        assert!(sfm_summary.contains("\"used_external_features\":true"));
        assert!(sfm_summary.contains("\"used_external_matches\":true"));
        assert!(sfm_features.contains("used_external_features"));
        assert!(sfm_features.contains("0,0,true"));
        assert!(sfm_matches.contains("used_external_matches"));
        assert!(sfm_matches.contains("0,0,0,0,true"));
        assert!(sfm_checkpoint.contains("\"ba_before_error\""));
        assert!(sfm_checkpoint.contains("\"restore_frames\""));
        assert!(sfm_checkpoint.contains("\"restore_pair_matches\""));
        assert!(sfm_checkpoint.contains("\"restore_feature_tracks\""));
        assert!(sfm_checkpoint.contains("\"restore_sparse_points\""));
        assert!(sfm_checkpoint.contains("\"restore_dense_depth_samples\""));
        assert!(sfm_checkpoint.contains("\"restore_dense_depth_grid\""));
        assert!(sfm_checkpoint.contains("\"restore_dense_points\""));
        assert!(
            dense_checkpoint
                .contains("\"schema\": \"aiholoimager_rust.dense_geometry_checkpoint.v1\"")
        );
        assert!(dense_checkpoint.contains("\"dense_depth_samples\""));
        assert!(dense_checkpoint.contains("\"dense_depth_grid\""));
        assert!(dense_checkpoint.contains("\"dense_points\""));
        assert!(dense_checkpoint.contains("\"dense_fusion_mean_consistency\""));
        assert!(ply.contains("element vertex 1"));
        assert!(ply.contains("0.000000 0.100000 0.200000"));
        assert!(dense_ply.contains("comment AIHoloImager_rust fused dense support points"));
        assert!(dense_candidates.contains("sample_index,frame_index,u,v,depth"));
        assert!(dense_grid.contains("frame_index,grid_x,grid_y,depth,confidence"));
        assert!(dense_tsdf.contains("x,y,z,tsdf,weight,confidence"));
        assert!(dense_tsdf_surface.contains("comment AIHoloImager_rust dense TSDF surface voxels"));
        assert!(dense_tsdf_surface.contains("property float depth_variance"));
        assert!(
            dense_tsdf_mesh.contains("comment AIHoloImager_rust dense TSDF zero-crossing mesh")
        );
        assert!(dense_tsdf_mesh.contains("element face"));
        assert!(regression.contains("\"schema\":\"aiholoimager_rust.dataset_regression.v1\""));
        assert!(regression.contains("\"overall_status\""));
        assert!(regression.contains("\"surface_mesh\""));
        assert!(regression.contains("\"ba_before_error\""));
        assert!(regression.contains("\"ba_reprojection_improvement\""));
        assert!(regression.contains("\"runtime_mesh_bridge_triangles\""));
        assert!(regression.contains("\"runtime_mesh_final_component_count\""));
        assert!(regression.contains("\"pose_graph_loop_edge_count\""));
        assert!(regression.contains("\"pose_graph_mean_constraint_residual\""));
        assert!(regression.contains("\"pose_graph_mean_cycle_residual\""));
        assert!(regression.contains("\"track_graph_long_track_ratio\""));
        assert!(csv.contains("frame_index,tx,ty,tz,yaw_radians"));
        assert!(csv.contains("0,0.100000,0.200000,0.300000,0.250000"));
        assert!(
            sfm_features
                .contains("frame_index,feature_index,used_external_features,x,y,response,r,g,b,d0")
        );
        assert!(sfm_features.contains("0,0,true,4.000000,5.000000,0.750000"));
        assert!(sfm_matches.contains("source_frame,target_frame,source_feature,target_feature"));
        assert!(sfm_matches.contains("0,0,0,0,true,0.900000"));
        assert!(sfm_tracks.contains("track_index,observation_index,frame_index,feature_index"));
        assert!(sfm_tracks.contains("0,0,0,0,1,0.850000"));
        assert!(sfm_summary.contains("\"schema\": \"aiholoimager_rust.sfm_summary.v1\""));
        assert!(sfm_summary.contains("\"mean_features_per_frame\": 1.000000"));
        assert!(sfm_summary.contains("\"track_length_histogram\""));
        assert!(sfm_summary.contains("\"length\":1,\"count\":1"));
        assert!(sfm_summary.contains("\"matched_feature_observations\":2"));
        assert!(sfm_summary.contains("\"match_count\":1"));

        let _ = fs::remove_dir_all(output_dir);
    }

    #[test]
    fn pipeline_stage_manifest_records_run_metadata_for_cache_keys() {
        let output_dir = std::env::temp_dir().join("aiholoimager_rust_manifest_metadata");
        let _ = fs::remove_dir_all(&output_dir);
        fs::create_dir_all(&output_dir).expect("output dir should be created");
        let frame_path = output_dir.join("frame_00.png");
        let output_path = output_dir.join("Mesh.glb");
        fs::write(&frame_path, b"fake image bytes").expect("input frame should save");
        fs::write(&output_path, b"placeholder glb").expect("placeholder mesh should save");

        let mut sfm_result = minimal_sfm_result();
        sfm_result.frames[0].path = frame_path.clone();
        let metadata = PipelineRunMetadata {
            input_path: output_dir.display().to_string(),
            texture_size: 2048,
            delight_enabled: true,
            device: "Cuda".to_string(),
            api: "Auto".to_string(),
            camera_focal_length_mm: Some(4.941),
            camera_equivalent_focal_length_mm: Some(26.0),
        };

        save_reconstruction_artifacts_with_metadata(
            &output_path,
            &sfm_result,
            None,
            Some(&metadata),
        )
        .expect("artifacts should save with metadata");

        let manifest = fs::read_to_string(output_dir.join("PipelineStageManifest.json"))
            .expect("pipeline stage manifest should exist");
        let cache_plan = fs::read_to_string(output_dir.join("PipelineStageCachePlan.json"))
            .expect("pipeline stage cache plan should exist");
        assert!(manifest.contains("\"run_metadata\":{\"available\":true"));
        assert!(manifest.contains("\"texture_size\":2048"));
        assert!(manifest.contains("\"delight_enabled\":true"));
        assert!(manifest.contains("\"device\":\"Cuda\""));
        assert!(manifest.contains("\"api\":\"Auto\""));
        assert!(manifest.contains("\"camera_focal_length_mm\":4.941000"));
        assert!(manifest.contains("\"camera_equivalent_focal_length_mm\":26.000000"));
        assert!(manifest.contains("\"input_frames\":["));
        assert!(manifest.contains(&format!("\"path\":{}", path_to_json_string(&frame_path))));
        assert!(manifest.contains("\"byte_count\":16"));
        assert!(manifest.matches("\"fingerprint\":\"").count() >= 1);
        assert!(cache_plan.contains("\"base_parameter_key\":\""));
        assert!(cache_plan.contains("\"checkpoint_ready\":"));
        assert!(cache_plan.contains("\"reload_status\":\"restore_supported\""));

        let _ = fs::remove_dir_all(output_dir);
    }

    #[test]
    fn restores_sfm_checkpoint_roundtrip() {
        let output_dir = std::env::temp_dir().join(format!(
            "aiholoimager_rust_sfm_checkpoint_roundtrip_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&output_dir);
        fs::create_dir_all(&output_dir).expect("output dir should be created");
        let output_path = output_dir.join("Mesh.glb");
        let frame_path = output_dir.join("帧_00.png");
        fs::write(&frame_path, b"checkpoint frame bytes").expect("frame should save");

        let mut sfm_result = minimal_sfm_result();
        sfm_result.frames[0].path = frame_path;
        let mut descriptor = [0.0_f32; 25];
        descriptor[0] = 0.25;
        descriptor[12] = -0.5;
        descriptor[24] = 0.75;
        sfm_result.frames[0].features = vec![Feature {
            keypoint: Keypoint {
                x: 4.0,
                y: 5.0,
                response: 0.8,
            },
            descriptor: Descriptor { values: descriptor },
            color: [0.1, 0.2, 0.3],
        }];
        sfm_result.pair_matches[0].matches = vec![Match {
            source_feature: 0,
            target_feature: 0,
            score: 0.91,
        }];
        sfm_result.feature_tracks[0].observations = vec![FeatureObservation {
            frame_index: 0,
            feature_index: 0,
        }];
        sfm_result.dense_depth_samples = vec![DenseDepthSample {
            frame_index: 0,
            uv: [0.25, 0.75],
            depth: 0.42,
            confidence: 0.66,
            color: [0.3, 0.4, 0.5],
            track_index: Some(0),
            propagated_support_ratio: 0.12,
        }];
        sfm_result.dense_depth_grid = vec![DenseDepthCell {
            frame_index: 0,
            grid_x: 2,
            grid_y: 3,
            depth: 0.41,
            confidence: 0.61,
            color: [0.35, 0.45, 0.55],
            observed_weight: 0.7,
            propagated_weight: 0.2,
        }];

        save_reconstruction_artifacts(&output_path, &sfm_result).expect("artifacts should save");
        let expected_cache_key = pipeline_cache_key_for_sfm_result(None, &sfm_result);
        let restored = load_sfm_checkpoint_json(
            &output_dir.join("SfmCheckpoint.json"),
            &expected_cache_key,
            false,
        )
        .expect("checkpoint should restore");

        assert_eq!(restored.frames.len(), 1);
        assert_eq!(restored.frames[0].features.len(), 1);
        assert_eq!(
            restored.frames[0].intrinsics.source,
            sfm_result.frames[0].intrinsics.source
        );
        assert!(
            (restored.frames[0].intrinsics.confidence - sfm_result.frames[0].intrinsics.confidence)
                .abs()
                < 1e-6
        );
        assert_eq!(restored.frames[0].features[0].descriptor.values[12], -0.5);
        assert_eq!(restored.pair_matches[0].matches[0].source_feature, 0);
        assert_eq!(restored.feature_tracks[0].observations[0].feature_index, 0);
        assert_eq!(restored.camera_poses[0].translation, [0.1, 0.2, 0.3]);
        assert_eq!(restored.sparse_points[0].view_count, 3);
        assert_eq!(restored.dense_depth_samples[0].track_index, Some(0));
        assert_eq!(restored.dense_depth_grid[0].grid_x, 2);
        assert_eq!(restored.dense_points.len(), sfm_result.dense_points.len());
        assert!(!restored.delight_applied);
        assert!((restored.reconstruction_quality - 0.42).abs() < 1e-5);

        let mismatch = load_sfm_checkpoint_json(
            &output_dir.join("SfmCheckpoint.json"),
            "wrong-cache-key",
            false,
        );
        assert!(mismatch.is_err());

        let _ = fs::remove_dir_all(output_dir);
    }

    #[test]
    fn restores_dense_geometry_checkpoint_roundtrip() {
        let output_dir = std::env::temp_dir().join(format!(
            "aiholoimager_rust_dense_checkpoint_roundtrip_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&output_dir);
        fs::create_dir_all(&output_dir).expect("output dir should be created");
        let output_path = output_dir.join("Mesh.glb");
        let frame_path = output_dir.join("frame_00.png");
        fs::write(&frame_path, b"dense checkpoint frame bytes").expect("frame should save");

        let mut sfm_result = minimal_sfm_result();
        sfm_result.frames[0].path = frame_path;
        sfm_result.dense_depth_samples = vec![DenseDepthSample {
            frame_index: 0,
            uv: [0.33, 0.67],
            depth: 0.53,
            confidence: 0.72,
            color: [0.2, 0.4, 0.6],
            track_index: Some(2),
            propagated_support_ratio: 0.21,
        }];
        sfm_result.dense_depth_grid = vec![DenseDepthCell {
            frame_index: 0,
            grid_x: 5,
            grid_y: 7,
            depth: 0.51,
            confidence: 0.69,
            color: [0.25, 0.45, 0.65],
            observed_weight: 0.8,
            propagated_weight: 0.3,
        }];
        sfm_result.dense_depth_coverage = 0.125;
        sfm_result.dense_depth_candidate_metrics.candidate_count = 9;
        sfm_result.dense_depth_candidate_metrics.mean_consistency = 0.77;
        sfm_result
            .dense_depth_candidate_metrics
            .cross_view_candidate_ratio = 0.66;
        sfm_result
            .dense_depth_candidate_metrics
            .weak_candidate_ratio = 0.11;
        sfm_result.dense_fusion_metrics.group_count = 4;
        sfm_result.dense_fusion_metrics.cross_view_group_ratio = 0.5;
        sfm_result.dense_fusion_metrics.track_aware_group_ratio = 0.25;
        sfm_result.dense_fusion_metrics.mean_group_consistency = 0.73;
        sfm_result.dense_fusion_metrics.weak_group_ratio = 0.10;

        save_reconstruction_artifacts(&output_path, &sfm_result).expect("artifacts should save");
        let expected_cache_key = pipeline_cache_key_for_sfm_result(None, &sfm_result);
        let restored = load_dense_geometry_checkpoint_json(
            &output_dir.join("DenseGeometryCheckpoint.json"),
            &expected_cache_key,
        )
        .expect("dense checkpoint should restore");

        assert_eq!(restored.dense_depth_samples.len(), 1);
        assert_eq!(restored.dense_depth_samples[0].track_index, Some(2));
        assert_eq!(restored.dense_depth_grid[0].grid_x, 5);
        assert_eq!(restored.dense_points.len(), sfm_result.dense_points.len());
        assert!((restored.dense_depth_coverage - 0.125).abs() < 1e-5);
        assert_eq!(restored.dense_depth_candidate_metrics.candidate_count, 9);
        assert_eq!(restored.dense_fusion_metrics.group_count, 4);
        assert!((restored.dense_fusion_metrics.mean_group_consistency - 0.73).abs() < 1e-5);

        let mismatch = load_dense_geometry_checkpoint_json(
            &output_dir.join("DenseGeometryCheckpoint.json"),
            "wrong-cache-key",
        );
        assert!(mismatch.is_err());

        let mut overwritten = minimal_sfm_result();
        overwritten.dense_depth_samples.clear();
        overwritten.dense_depth_grid.clear();
        overwritten.dense_points.clear();
        overwritten.dense_depth_coverage = 0.0;
        apply_dense_geometry_checkpoint(&mut overwritten, restored);
        assert_eq!(overwritten.dense_depth_samples.len(), 1);
        assert_eq!(overwritten.dense_depth_grid.len(), 1);
        assert_eq!(
            overwritten.dense_points.len(),
            sfm_result.dense_points.len()
        );
        assert_eq!(overwritten.dense_point_count, sfm_result.dense_points.len());
        assert_eq!(overwritten.dense_depth_cell_count, 1);
        assert!((overwritten.dense_depth_coverage - 0.125).abs() < 1e-5);

        let _ = fs::remove_dir_all(output_dir);
    }

    #[test]
    fn saves_runtime_mesh_report_metrics_when_available() {
        let output_dir = std::env::temp_dir().join("aiholoimager_rust_runtime_mesh_report");
        let _ = fs::remove_dir_all(&output_dir);
        fs::create_dir_all(&output_dir).expect("output dir should be created");
        let output_path = output_dir.join("Mesh.glb");
        let sfm_result = sfm_with_dense_points(Vec::new());
        let mesh_report = MeshGenerationReport {
            used_field_surface: true,
            runtime_vertices: 120,
            runtime_triangles: 80,
            texture_width: 128,
            texture_height: 96,
            texture_projection_coverage_ratio: 0.750000,
            texture_mean_visibility: 0.625000,
            texture_low_visibility_ratio: 0.125000,
            texture_seam_color_delta: 0.333333,
            texture_chart_exposure_variance: 0.111111,
            texture_chart_coverage_ratio: 0.500000,
            texture_confidence_map_luma8: vec![192_u8; 128 * 96],
            texture_visibility_map_luma8: vec![160_u8; 128 * 96],
            texture_chart_stats: vec![
                TextureChartStat {
                    chart_id: 0,
                    texel_count: 2048,
                    coverage_ratio: 0.166667,
                    mean_luma: 0.550000,
                    mean_confidence: 0.750000,
                    mean_visibility: 0.625000,
                },
                TextureChartStat {
                    chart_id: 1,
                    texel_count: 2048,
                    coverage_ratio: 0.166667,
                    mean_luma: 0.450000,
                    mean_confidence: 0.700000,
                    mean_visibility: 0.600000,
                },
            ],
            boundary_filled_loops: 7,
            early_component_count_before: 12,
            early_component_count_after: 2,
            final_component_count_before: 5,
            final_component_count_after: 1,
            tsdf_zero_crossing_triangles: 11,
            tsdf_zero_crossing_overlap_skipped: 3,
            tsdf_zero_crossing_candidate_cubes: 9,
            tsdf_zero_crossing_total_candidate_cubes: 20,
            tsdf_zero_crossing_hit_budget: false,
            bridge_triangles: 6,
            bridge_accepted_pairs: 3,
            bridge_pair_checks: 12,
            bridge_candidate_pairs: 18,
            bridge_support_rejected: 4,
            bridge_geometry_rejected: 5,
            bridge_quality_rejected: 2,
            bridge_near_boundary_edges_after_bridge: 14,
            bridge_near_boundary_edges_after_repair: 8,
            bridge_boundary_pressure_score: 0.250000,
            bridge_hit_budget: false,
        };

        fs::write(&output_path, b"placeholder glb").expect("placeholder mesh should save");
        save_reconstruction_artifacts_with_mesh_report(
            &output_path,
            &sfm_result,
            Some(&mesh_report),
        )
        .expect("artifacts should save with mesh report");

        let report = fs::read_to_string(output_dir.join("ReconstructionReport.json"))
            .expect("report should exist");
        let regression = fs::read_to_string(output_dir.join("DatasetRegressionSummary.json"))
            .expect("dataset regression summary should exist");
        let confidence_map = fs::read(output_dir.join("TextureConfidenceMap.pgm"))
            .expect("texture confidence map should exist");
        let visibility_map = fs::read(output_dir.join("TextureVisibilityMap.pgm"))
            .expect("texture visibility map should exist");
        let chart_stats = fs::read_to_string(output_dir.join("TextureChartStats.csv"))
            .expect("texture chart stats should exist");
        let manifest = fs::read_to_string(output_dir.join("PipelineStageManifest.json"))
            .expect("pipeline stage manifest should exist");
        let cache_plan = fs::read_to_string(output_dir.join("PipelineStageCachePlan.json"))
            .expect("pipeline stage cache plan should exist");

        assert!(report.contains("\"runtime_mesh_summary\""));
        assert!(report.contains("\"mesh_prior_summary\""));
        assert!(report.contains("\"available\":true"));
        assert!(report.contains("\"ai_prior_enabled\":false"));
        assert!(report.contains("\"implicit_tsdf_prior_enabled\":true"));
        assert!(report.contains("\"bridge_triangles\":6"));
        assert!(report.contains("\"bridge_pair_checks\":12"));
        assert!(report.contains("\"bridge_acceptance_ratio\":0.166667"));
        assert!(report.contains("\"completion_triangle_ratio\":0.212500"));
        assert!(report.contains("\"bridge_quality_rejected\":2"));
        assert!(report.contains("\"bridge_near_boundary_edges_after_bridge\":14"));
        assert!(report.contains("\"bridge_near_boundary_edges_after_repair\":8"));
        assert!(report.contains("\"bridge_boundary_pressure_score\":0.250000"));
        assert!(report.contains("\"texture_width\":128"));
        assert!(report.contains("\"texture_height\":96"));
        assert!(report.contains("\"texture_projection_coverage_ratio\":0.750000"));
        assert!(report.contains("\"texture_mean_visibility\":0.625000"));
        assert!(report.contains("\"texture_low_visibility_ratio\":0.125000"));
        assert!(report.contains("\"texture_seam_color_delta\":0.333333"));
        assert!(report.contains("\"texture_chart_exposure_variance\":0.111111"));
        assert!(report.contains("\"texture_chart_coverage_ratio\":0.500000"));
        assert!(confidence_map.starts_with(b"P5\n"));
        assert!(visibility_map.starts_with(b"P5\n"));
        assert!(manifest.contains("\"TextureConfidenceMap.pgm\""));
        assert!(manifest.contains("\"TextureVisibilityMap.pgm\""));
        assert!(manifest.contains("\"TextureChartStats.csv\""));
        assert!(chart_stats.contains("chart_id,texel_count,coverage_ratio"));
        assert!(chart_stats.contains("0,2048,0.166667,0.550000,0.750000,0.625000"));
        assert!(manifest.contains("\"resume_ready\":true"));
        assert!(manifest.contains("\"missing_artifact_count\":0"));
        assert!(cache_plan.contains("\"full_resume_ready\":true"));
        assert!(cache_plan.contains("\"checkpoint_ready\":true"));
        assert!(cache_plan.contains("\"reload_supported\":true"));
        assert!(regression.contains("\"runtime_mesh_triangles\":80"));
        assert!(regression.contains("\"runtime_mesh_bridge_triangles\":6"));
        assert!(regression.contains("\"runtime_mesh_bridge_pair_checks\":12"));
        assert!(regression.contains("\"runtime_mesh_bridge_quality_rejected\":2"));
        assert!(regression.contains("\"runtime_mesh_bridge_near_boundary_edges_after_bridge\":14"));
        assert!(regression.contains("\"runtime_mesh_bridge_near_boundary_edges_after_repair\":8"));
        assert!(regression.contains("\"runtime_mesh_bridge_boundary_pressure_score\":0.250000"));
        assert!(regression.contains("\"runtime_mesh_final_component_count\":1"));
        assert!(regression.contains("\"texture_width\":128"));
        assert!(regression.contains("\"texture_height\":96"));
        assert!(regression.contains("\"texture_projection_coverage_ratio\":0.750000"));
        assert!(regression.contains("\"texture_mean_visibility\":0.625000"));
        assert!(regression.contains("\"texture_low_visibility_ratio\":0.125000"));
        assert!(regression.contains("\"texture_seam_color_delta\":0.333333"));
        assert!(regression.contains("\"texture_chart_exposure_variance\":0.111111"));
        assert!(regression.contains("\"texture_chart_coverage_ratio\":0.500000"));

        let _ = fs::remove_dir_all(output_dir);
    }

    #[test]
    fn dense_tsdf_summary_scores_surface_support() {
        let stable = DensePoint {
            position: [0.0, 0.0, 0.0],
            confidence: 0.8,
            supporting_views: 3,
            color: [0.6, 0.5, 0.4],
            normal_hint: [0.0, 0.0, 1.0],
            depth_variance: 0.01,
            propagated_support_ratio: 0.0,
        };
        let uncertain = DensePoint {
            depth_variance: 0.28,
            confidence: 0.45,
            supporting_views: 1,
            ..stable
        };
        let stable_summary = compute_dense_tsdf_summary(&sfm_with_dense_points(vec![stable]));
        let uncertain_summary = compute_dense_tsdf_summary(&sfm_with_dense_points(vec![uncertain]));

        assert!(stable_summary.occupied_voxels > 0);
        assert!(stable_summary.surface_voxels > 0);
        assert!(stable_summary.support_score > uncertain_summary.support_score);
    }

    #[test]
    fn tsdf_mesh_component_filter_removes_small_fragments() {
        let mut mesh = DenseTsdfMeshArtifact {
            vertices: vec![
                tsdf_vertex([0.0, 0.0, 0.0]),
                tsdf_vertex([1.0, 0.0, 0.0]),
                tsdf_vertex([0.0, 1.0, 0.0]),
                tsdf_vertex([1.0, 1.0, 0.0]),
                tsdf_vertex([5.0, 5.0, 0.0]),
                tsdf_vertex([6.0, 5.0, 0.0]),
                tsdf_vertex([5.0, 6.0, 0.0]),
            ],
            faces: vec![[0, 1, 2], [1, 3, 2], [4, 5, 6]],
            metrics: Default::default(),
        };

        let metrics = retain_significant_tsdf_components(&mut mesh, 2, 0.5);

        assert_eq!(mesh.faces.len(), 2);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(metrics.component_count, 2);
        assert_eq!(metrics.kept_component_count, 1);
        assert_eq!(metrics.largest_component_faces, 2);
        assert!(
            mesh.faces
                .iter()
                .all(|face| face.iter().all(|index| *index < 4))
        );
    }

    #[test]
    fn tsdf_mesh_cube_continuity_prefers_connected_artifact_surface() {
        let stable = DensePoint {
            position: [0.0, 0.0, 0.0],
            confidence: 0.8,
            supporting_views: 3,
            color: [0.6, 0.5, 0.4],
            normal_hint: [0.0, 0.0, 1.0],
            depth_variance: 0.01,
            propagated_support_ratio: 0.0,
        };
        let sfm = sfm_with_dense_points(vec![
            stable,
            DensePoint {
                position: [0.04, 0.0, 0.0],
                ..stable
            },
            DensePoint {
                position: [0.0, 0.04, 0.0],
                ..stable
            },
        ]);
        let grid = build_dense_tsdf_grid(&sfm).expect("dense TSDF grid should build");
        let surface_index = [
            ((0.0 - grid.min[0]) / grid.extent[0] * grid.resolution as f32)
                .clamp(0.0, grid.resolution as f32 - 2.0) as usize,
            ((0.0 - grid.min[1]) / grid.extent[1] * grid.resolution as f32)
                .clamp(0.0, grid.resolution as f32 - 2.0) as usize,
            ((0.0 - grid.min[2]) / grid.extent[2] * grid.resolution as f32)
                .clamp(0.0, grid.resolution as f32 - 2.0) as usize,
        ];

        let connected = tsdf_mesh_cube_continuity_score(
            &grid,
            surface_index[0].saturating_sub(1),
            surface_index[1].saturating_sub(1),
            surface_index[2].saturating_sub(1),
        );
        let empty = tsdf_mesh_cube_continuity_score(&grid, 0, 0, 0);

        assert!(connected > empty);
        assert!(connected > 0.04);
    }

    #[test]
    fn adaptive_tsdf_component_policy_tightens_for_strong_fragmented_meshes() {
        let fragmented = DenseTsdfMeshArtifact {
            vertices: (0..18)
                .map(|index| tsdf_vertex([index as f32 * 2.0, 0.0, 0.0]))
                .collect(),
            faces: vec![
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                [9, 10, 11],
                [12, 13, 14],
                [15, 16, 17],
            ],
            metrics: Default::default(),
        };
        let low_support = adaptive_tsdf_component_filter_policy(&fragmented, 0.15);
        let high_support = adaptive_tsdf_component_filter_policy(&fragmented, 0.85);

        assert!(high_support.min_faces >= low_support.min_faces);
        assert!(high_support.min_ratio >= low_support.min_ratio);
    }

    fn tsdf_vertex(position: [f32; 3]) -> DenseTsdfMeshVertex {
        DenseTsdfMeshVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            color: [0.6, 0.5, 0.4],
            support: 1.0,
        }
    }

    fn sfm_with_dense_points(points: Vec<DensePoint>) -> SfmResult {
        SfmResult {
            frames: Vec::new(),
            pair_matches: Vec::new(),
            feature_tracks: Vec::new(),
            camera_poses: Vec::new(),
            sparse_points: Vec::new(),
            dense_depth_samples: Vec::new(),
            dense_depth_grid: Vec::new(),
            dense_point_count: points.len(),
            dense_points: points,
            sparse_bounds: BoundingBox {
                min: [-1.0, -1.0, -1.0],
                max: [1.0, 1.0, 1.0],
            },
            point_count: 0,
            dense_depth_cell_count: 0,
            estimated_radius: 1.0,
            center_offset: [0.0, 0.0, 0.0],
            delight_applied: false,
            average_aspect_ratio: 1.0,
            average_brightness: 0.5,
            feature_strength: 0.0,
            reconstruction_quality: 0.0,
            optimized_match_ratio: 0.0,
            mean_track_views: 0.0,
            pose_stability: 1.0,
            track_consistency: 0.0,
            dense_depth_coverage: 0.0,
            dense_depth_candidate_metrics: Default::default(),
            dense_fusion_metrics: Default::default(),
            pose_graph_metrics: Default::default(),
            track_graph_metrics: Default::default(),
            ba_metrics: Default::default(),
        }
    }

    fn minimal_sfm_result() -> SfmResult {
        SfmResult {
            frames: vec![FrameInfo {
                path: PathBuf::from("frame_00.png"),
                frame_index: 0,
                width: 16,
                height: 16,
                intrinsics: CameraIntrinsics {
                    focal_x: 18.4,
                    focal_y: 18.4,
                    principal_x: 8.0,
                    principal_y: 8.0,
                    source: CameraIntrinsicsSource::DefaultEstimate,
                    confidence: 0.35,
                    sensor_diagonal_mm: None,
                    camera_make: None,
                    camera_model: None,
                    radial_k1: 0.0,
                    radial_k2: 0.0,
                },
                used_external_features: false,
                average_luma: 0.5,
                contrast: 0.2,
                edge_density: 0.1,
                average_color: [0.4, 0.5, 0.6],
                features: Vec::new(),
            }],
            pair_matches: vec![FramePairMatch {
                source_frame: 0,
                target_frame: 0,
                matches: Vec::new(),
                mean_score: 0.9,
                inlier_ratio: 0.8,
                mean_motion: [0.0, 0.0],
                used_external_matches: false,
            }],
            feature_tracks: vec![FeatureTrack {
                observations: Vec::new(),
                mean_score: 0.85,
            }],
            camera_poses: vec![CameraPose {
                translation: [0.1, 0.2, 0.3],
                yaw_radians: 0.25,
            }],
            sparse_points: vec![SparsePoint {
                position: [0.0, 0.1, 0.2],
                confidence: 0.75,
                view_count: 3,
                color: [1.0, 0.5, 0.25],
                view_direction: [0.0, 0.0, 1.0],
                depth_hint: 0.2,
                depth_tolerance: 0.05,
                reprojection_error: 0.04,
                track_quality: 0.9,
            }],
            dense_depth_samples: Vec::new(),
            dense_depth_grid: Vec::new(),
            dense_points: vec![
                DensePoint {
                    position: [0.0, 0.0, 0.0],
                    confidence: 0.8,
                    supporting_views: 3,
                    color: [0.6, 0.5, 0.4],
                    normal_hint: [0.0, 0.0, 1.0],
                    depth_variance: 0.01,
                    propagated_support_ratio: 0.0,
                },
                DensePoint {
                    position: [0.05, 0.0, 0.0],
                    confidence: 0.7,
                    supporting_views: 2,
                    color: [0.6, 0.5, 0.4],
                    normal_hint: [0.0, 0.0, 1.0],
                    depth_variance: 0.02,
                    propagated_support_ratio: 0.0,
                },
            ],
            sparse_bounds: BoundingBox {
                min: [-0.1, -0.2, -0.3],
                max: [0.4, 0.5, 0.6],
            },
            point_count: 12,
            dense_point_count: 2,
            dense_depth_cell_count: 0,
            estimated_radius: 0.7,
            center_offset: [0.0, -0.1, 0.0],
            delight_applied: true,
            average_aspect_ratio: 1.0,
            average_brightness: 0.5,
            feature_strength: 0.6,
            reconstruction_quality: 0.42,
            optimized_match_ratio: 0.8,
            mean_track_views: 2.5,
            pose_stability: 0.9,
            track_consistency: 0.85,
            dense_depth_coverage: 0.0,
            dense_depth_candidate_metrics: Default::default(),
            dense_fusion_metrics: Default::default(),
            pose_graph_metrics: Default::default(),
            track_graph_metrics: Default::default(),
            ba_metrics: Default::default(),
        }
    }
}
