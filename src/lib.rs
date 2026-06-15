mod cli;
mod error;
pub mod mesh;
mod pipeline;

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub use error::{Error, Result};
pub use mesh::{Mesh, TextureImage, Vertex, save_mesh};
use pipeline::recompute_dense_geometry;
pub use pipeline::{
    AIHoloImager, Api, DenseGeometryCheckpoint, DeviceType, MeshGenerationReport,
    PipelineCacheInputFrame, PipelineRunMetadata, apply_dense_geometry_checkpoint,
    load_dense_geometry_checkpoint_json, load_sfm_checkpoint_json, pipeline_cache_key,
    save_reconstruction_artifacts, save_reconstruction_artifacts_with_mesh_report,
    save_reconstruction_artifacts_with_metadata,
};

pub fn run<I>(args: I) -> Result<()>
where
    I: IntoIterator<Item = OsString>,
{
    let options = cli::parse_args(args)?;

    if options.show_help {
        println!("{}", cli::help_text());
        return Ok(());
    }

    if options.show_version {
        println!("AIHoloImager_rust, Version 0.1.0");
        return Ok(());
    }

    if let Some(dataset_root) = options.dataset_root.as_deref() {
        if options.input_path.is_some() {
            return Err(Error::Argument(
                "Use either --input-path or --dataset-root, not both.".to_string(),
            ));
        }
        return run_dataset_batch(&options, dataset_root);
    }

    let input_path = options
        .input_path
        .as_deref()
        .ok_or_else(|| Error::Argument("MUST have an input path".to_string()))?;

    if !input_path.exists() {
        return Err(Error::Argument(format!(
            "COULDN'T find {}",
            input_path.display()
        )));
    }

    let output_path = options
        .output_path
        .clone()
        .unwrap_or_else(|| default_output_path(input_path));

    let elapsed_ms = run_single_reconstruction(input_path, &output_path, &options)?;

    println!("Saved mesh to {}", output_path.display());
    println!("Total time: {elapsed_ms} ms");

    Ok(())
}

fn run_single_reconstruction(
    input_path: &Path,
    output_path: &Path,
    options: &cli::CliOptions,
) -> Result<u128> {
    let start = Instant::now();
    let texture_size = 2048;
    let metadata = reconstruction_run_metadata(input_path, options, texture_size);
    let frames = cache_input_frames(input_path)?;
    let current_cache_key = if frames.is_empty() {
        None
    } else {
        Some(pipeline_cache_key(Some(&metadata), &frames))
    };

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    if let Some(cache_status) = reconstruction_cache_status(input_path, output_path, &metadata)? {
        println!(
            "Pipeline cache hit: {} matches input images and parameters; skipping reconstruction.",
            cache_status.manifest_path.display()
        );
        return Ok(start.elapsed().as_millis());
    } else {
        println!("Pipeline cache miss: running reconstruction.");
    }

    let tmp_dir = output_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Tmp");
    fs::create_dir_all(&tmp_dir)?;

    let imager = AIHoloImager::new(
        options.device,
        options.api,
        tmp_dir.clone(),
        options.gpu_debug,
    )
    .with_camera_override(options.camera_override);
    let restored_sfm = if let (Some(candidate), Some(cache_key)) = (
        sfm_checkpoint_candidate_status(output_path)?,
        current_cache_key.as_deref(),
    ) {
        match load_sfm_checkpoint_json(&candidate.checkpoint_path, cache_key, !options.no_delight) {
            Ok(mut sfm_result) => {
                println!(
                    "SfM checkpoint restored: {}; continuing mesh/texture stages.",
                    candidate.checkpoint_path.display()
                );
                if let Some(dense_candidate) =
                    dense_geometry_checkpoint_candidate_status(output_path)?
                {
                    match load_dense_geometry_checkpoint_json(
                        &dense_candidate.checkpoint_path,
                        cache_key,
                    ) {
                        Ok(dense_checkpoint) => {
                            apply_dense_geometry_checkpoint(&mut sfm_result, dense_checkpoint);
                            println!(
                                "Dense geometry checkpoint restored: {}; using staged dense samples/grid/points.",
                                dense_candidate.checkpoint_path.display()
                            );
                        }
                        Err(err) => {
                            println!(
                                "Dense geometry checkpoint restore skipped: {} ({}). Recomputing dense geometry from restored SfM.",
                                dense_candidate.checkpoint_path.display(),
                                err
                            );
                            recompute_dense_geometry(&mut sfm_result);
                        }
                    }
                } else {
                    println!(
                        "Dense geometry checkpoint unavailable; recomputing dense geometry from restored SfM."
                    );
                    recompute_dense_geometry(&mut sfm_result);
                }
                Some(sfm_result)
            }
            Err(err) => {
                println!(
                    "SfM checkpoint restore skipped: {} ({}). Re-running SfM.",
                    candidate.checkpoint_path.display(),
                    err
                );
                None
            }
        }
    } else {
        None
    };
    let (mesh, sfm_result, mesh_report) = if let Some(sfm_result) = restored_sfm {
        imager.generate_from_sfm_result(sfm_result, texture_size)?
    } else {
        imager.generate(&input_path, texture_size, options.no_delight)?
    };
    save_mesh(&mesh, &output_path)?;
    save_reconstruction_artifacts_with_metadata(
        &output_path,
        &sfm_result,
        Some(&mesh_report),
        Some(&metadata),
    )?;

    if std::env::var_os("AIHI_KEEP_INTERMEDIATES").is_none() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    Ok(start.elapsed().as_millis())
}

fn reconstruction_run_metadata(
    input_path: &Path,
    options: &cli::CliOptions,
    texture_size: u32,
) -> PipelineRunMetadata {
    PipelineRunMetadata {
        input_path: input_path.display().to_string(),
        texture_size,
        delight_enabled: !options.no_delight,
        device: format!("{:?}", options.device),
        api: format!("{:?}", options.api),
        camera_focal_length_mm: options
            .camera_override
            .and_then(|camera| camera.focal_length_mm),
        camera_equivalent_focal_length_mm: options
            .camera_override
            .and_then(|camera| camera.equivalent_focal_length_mm),
    }
}

#[derive(Debug, Clone)]
struct ReconstructionCacheStatus {
    manifest_path: PathBuf,
}

#[derive(Debug, Clone)]
struct SfmCheckpointCandidate {
    checkpoint_path: PathBuf,
}

#[derive(Debug, Clone)]
struct DenseGeometryCheckpointCandidate {
    checkpoint_path: PathBuf,
}

fn reconstruction_cache_status(
    input_path: &Path,
    output_path: &Path,
    metadata: &PipelineRunMetadata,
) -> Result<Option<ReconstructionCacheStatus>> {
    if !output_path.is_file() {
        return Ok(None);
    }
    let manifest_path = output_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("PipelineStageManifest.json");
    if !manifest_path.is_file() {
        return Ok(None);
    }
    let manifest = fs::read_to_string(&manifest_path)?;
    if !manifest_bool_field(&manifest, "resume_ready")
        || !manifest_bool_field(&manifest, "cache_key_ready")
    {
        return Ok(None);
    }
    let Some(recorded_cache_key) = manifest_string_field(&manifest, "cache_key") else {
        return Ok(None);
    };
    let frames = cache_input_frames(input_path)?;
    if frames.is_empty() {
        return Ok(None);
    }
    let current_cache_key = pipeline_cache_key(Some(metadata), &frames);
    if recorded_cache_key == current_cache_key {
        Ok(Some(ReconstructionCacheStatus { manifest_path }))
    } else {
        Ok(None)
    }
}

fn sfm_checkpoint_candidate_status(output_path: &Path) -> Result<Option<SfmCheckpointCandidate>> {
    checkpoint_candidate_status(
        output_path,
        "sfm",
        "SfmCheckpoint.json",
        |checkpoint_path| SfmCheckpointCandidate { checkpoint_path },
    )
}

fn dense_geometry_checkpoint_candidate_status(
    output_path: &Path,
) -> Result<Option<DenseGeometryCheckpointCandidate>> {
    checkpoint_candidate_status(
        output_path,
        "dense_geometry",
        "DenseGeometryCheckpoint.json",
        |checkpoint_path| DenseGeometryCheckpointCandidate { checkpoint_path },
    )
}

fn checkpoint_candidate_status<T>(
    output_path: &Path,
    stage_name: &str,
    checkpoint_file_name: &str,
    build: impl FnOnce(PathBuf) -> T,
) -> Result<Option<T>> {
    let output_dir = output_path.parent().unwrap_or_else(|| Path::new("."));
    let cache_plan_path = output_dir.join("PipelineStageCachePlan.json");
    let checkpoint_path = output_dir.join(checkpoint_file_name);
    if !cache_plan_path.is_file() || !checkpoint_path.is_file() {
        return Ok(None);
    }
    let cache_plan = fs::read_to_string(cache_plan_path)?;
    if cache_plan.contains(&format!("\"name\":\"{}\"", stage_name))
        && (cache_plan.contains("\"reload_status\":\"restore_supported\"")
            || cache_plan.contains("\"reload_status\":\"validated_export_only\""))
        && cache_plan.contains("\"reload_supported\":true")
    {
        Ok(Some(build(checkpoint_path)))
    } else {
        Ok(None)
    }
}

fn default_output_path(input_path: &Path) -> PathBuf {
    let input_dir = if input_path.is_file() {
        input_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        input_path.to_path_buf()
    };

    input_dir.join("Output").join("Mesh.glb")
}

fn cache_input_frames(input_path: &Path) -> Result<Vec<PipelineCacheInputFrame>> {
    let mut paths = Vec::new();
    if input_path.is_file() {
        if is_supported_image_path(input_path) {
            paths.push(input_path.to_path_buf());
        }
    } else if input_path.is_dir() {
        for entry in fs::read_dir(input_path)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && is_supported_image_path(&path) {
                paths.push(path);
            }
        }
        paths.sort();
    }

    let mut frames = Vec::with_capacity(paths.len());
    for path in paths {
        let reader = image::ImageReader::open(&path)?;
        let (width, height) = reader.into_dimensions()?;
        frames.push(PipelineCacheInputFrame {
            path: path.clone(),
            width,
            height,
            fingerprint: file_fingerprint(&path)?,
        });
    }
    Ok(frames)
}

fn file_fingerprint(path: &Path) -> Result<u64> {
    let mut file = File::open(path)?;
    let mut hash = 0xcbf29ce484222325_u64;
    let mut buffer = [0_u8; 8192];
    loop {
        let len = file.read(&mut buffer)?;
        if len == 0 {
            break;
        }
        for byte in &buffer[..len] {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    Ok(hash)
}

fn manifest_bool_field(manifest: &str, field: &str) -> bool {
    let needle = format!("\"{field}\":");
    let Some(start) = manifest.find(&needle) else {
        return false;
    };
    manifest[start + needle.len()..]
        .trim_start()
        .starts_with("true")
}

fn manifest_string_field(manifest: &str, field: &str) -> Option<String> {
    let needle = format!("\"{field}\":\"");
    let start = manifest.find(&needle)? + needle.len();
    let mut value = String::new();
    let mut escaped = false;
    for ch in manifest[start..].chars() {
        if escaped {
            value.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(value);
        } else {
            value.push(ch);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        dense_geometry_checkpoint_candidate_status, manifest_bool_field, manifest_string_field,
        sfm_checkpoint_candidate_status,
    };
    use std::fs;

    #[test]
    fn parses_manifest_cache_fields() {
        let manifest = r#"{"cache_key_ready":true,"resume_ready":false,"cache_key":"abc123"}"#;

        assert!(manifest_bool_field(manifest, "cache_key_ready"));
        assert!(!manifest_bool_field(manifest, "resume_ready"));
        assert_eq!(
            manifest_string_field(manifest, "cache_key"),
            Some("abc123".to_string())
        );
        assert_eq!(manifest_string_field(manifest, "missing"), None);
    }

    #[test]
    fn detects_validated_sfm_checkpoint_candidate() {
        let output_dir = std::env::temp_dir().join("aiholoimager_rust_sfm_candidate");
        let _ = fs::remove_dir_all(&output_dir);
        fs::create_dir_all(&output_dir).expect("output dir should be created");
        let mesh_path = output_dir.join("Mesh.glb");
        fs::write(output_dir.join("SfmCheckpoint.json"), b"{}").expect("checkpoint should save");
        fs::write(
            output_dir.join("PipelineStageCachePlan.json"),
            br#"{"stages":[{"name":"sfm","reload_status":"validated_export_only","reload_supported":true}]}"#,
        )
        .expect("cache plan should save");

        let candidate = sfm_checkpoint_candidate_status(&mesh_path)
            .expect("candidate check should succeed")
            .expect("candidate should be detected");
        assert_eq!(
            candidate.checkpoint_path,
            output_dir.join("SfmCheckpoint.json")
        );

        let _ = fs::remove_dir_all(output_dir);
    }

    #[test]
    fn detects_validated_dense_geometry_checkpoint_candidate() {
        let output_dir = std::env::temp_dir().join("aiholoimager_rust_dense_candidate");
        let _ = fs::remove_dir_all(&output_dir);
        fs::create_dir_all(&output_dir).expect("output dir should be created");
        let mesh_path = output_dir.join("Mesh.glb");
        fs::write(output_dir.join("DenseGeometryCheckpoint.json"), b"{}")
            .expect("checkpoint should save");
        fs::write(
            output_dir.join("PipelineStageCachePlan.json"),
            br#"{"stages":[{"name":"dense_geometry","reload_status":"restore_supported","reload_supported":true}]}"#,
        )
        .expect("cache plan should save");

        let candidate = dense_geometry_checkpoint_candidate_status(&mesh_path)
            .expect("candidate check should succeed")
            .expect("candidate should be detected");
        assert_eq!(
            candidate.checkpoint_path,
            output_dir.join("DenseGeometryCheckpoint.json")
        );

        let _ = fs::remove_dir_all(output_dir);
    }
}

fn run_dataset_batch(options: &cli::CliOptions, dataset_root: &Path) -> Result<()> {
    if !dataset_root.is_dir() {
        return Err(Error::Argument(format!(
            "Dataset root {} is not a directory.",
            dataset_root.display()
        )));
    }

    let output_root = options
        .output_path
        .clone()
        .unwrap_or_else(|| dataset_root.join("BatchOutput"));
    fs::create_dir_all(&output_root)?;

    let datasets = discover_dataset_inputs(dataset_root, &output_root)?;
    if datasets.is_empty() {
        return Err(Error::Argument(format!(
            "No dataset subdirectories with supported images found in {}",
            dataset_root.display()
        )));
    }

    let mut records = Vec::with_capacity(datasets.len());
    let batch_start = Instant::now();
    for (index, dataset_path) in datasets.iter().enumerate() {
        let dataset_name = dataset_display_name(dataset_path, index);
        let dataset_output_dir = output_root.join(sanitize_path_segment(&dataset_name));
        let mesh_path = dataset_output_dir.join("Mesh.glb");
        println!(
            "Dataset batch: [{}/{}] {}",
            index + 1,
            datasets.len(),
            dataset_path.display()
        );

        let start = Instant::now();
        let result = run_single_reconstruction(dataset_path, &mesh_path, options);
        let elapsed_ms = start.elapsed().as_millis();
        match result {
            Ok(_) => {
                println!("Dataset batch: saved {}", mesh_path.display());
                records.push(BatchDatasetRecord {
                    name: dataset_name,
                    input_path: dataset_path.clone(),
                    output_mesh: mesh_path,
                    regression_summary: dataset_output_dir.join("DatasetRegressionSummary.json"),
                    status: "completed".to_string(),
                    error: None,
                    elapsed_ms,
                });
            }
            Err(err) => {
                println!("Dataset batch: failed {}: {err}", dataset_path.display());
                records.push(BatchDatasetRecord {
                    name: dataset_name,
                    input_path: dataset_path.clone(),
                    output_mesh: mesh_path,
                    regression_summary: dataset_output_dir.join("DatasetRegressionSummary.json"),
                    status: "failed".to_string(),
                    error: Some(err.to_string()),
                    elapsed_ms,
                });
            }
        }
    }

    let summary_path = output_root.join("DatasetBatchSummary.json");
    let csv_path = output_root.join("DatasetBatchSummary.csv");
    write_dataset_batch_summary(
        &summary_path,
        dataset_root,
        &output_root,
        &records,
        batch_start.elapsed().as_millis(),
    )?;
    write_dataset_batch_csv(&csv_path, &records)?;
    println!("Dataset batch summary: {}", summary_path.display());
    println!("Dataset batch csv: {}", csv_path.display());
    Ok(())
}

#[derive(Debug, Clone)]
struct BatchDatasetRecord {
    name: String,
    input_path: PathBuf,
    output_mesh: PathBuf,
    regression_summary: PathBuf,
    status: String,
    error: Option<String>,
    elapsed_ms: u128,
}

fn discover_dataset_inputs(dataset_root: &Path, output_root: &Path) -> Result<Vec<PathBuf>> {
    let mut datasets = Vec::new();
    for entry in fs::read_dir(dataset_root)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() || same_path(&path, output_root) || is_generated_dir(&path) {
            continue;
        }
        if directory_contains_supported_image(&path)? {
            datasets.push(path);
        }
    }
    datasets.sort();

    if datasets.is_empty() && directory_contains_supported_image(dataset_root)? {
        datasets.push(dataset_root.to_path_buf());
    }

    Ok(datasets)
}

fn directory_contains_supported_image(path: &Path) -> Result<bool> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let candidate = entry.path();
        if candidate.is_file() && is_supported_image_path(&candidate) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn is_supported_image_path(path: &Path) -> bool {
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

fn is_generated_dir(path: &Path) -> bool {
    matches!(
        path.file_name().and_then(|name| name.to_str()),
        Some(name)
            if name.eq_ignore_ascii_case("output")
                || name.eq_ignore_ascii_case("tmp")
                || name.eq_ignore_ascii_case("batchoutput")
    )
}

fn same_path(lhs: &Path, rhs: &Path) -> bool {
    match (lhs.canonicalize(), rhs.canonicalize()) {
        (Ok(lhs), Ok(rhs)) => lhs == rhs,
        _ => lhs == rhs,
    }
}

fn dataset_display_name(path: &Path, index: usize) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("dataset_{index:03}"))
}

fn sanitize_path_segment(value: &str) -> String {
    let sanitized: String = value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "dataset".to_string()
    } else {
        sanitized
    }
}

fn write_dataset_batch_summary(
    path: &Path,
    dataset_root: &Path,
    output_root: &Path,
    records: &[BatchDatasetRecord],
    elapsed_ms: u128,
) -> Result<()> {
    let completed = records
        .iter()
        .filter(|record| record.status == "completed")
        .count();
    let failed = records.len().saturating_sub(completed);
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"schema\": \"aiholoimager_rust.dataset_batch.v1\",\n");
    json.push_str(&format!(
        "  \"dataset_root\": \"{}\",\n",
        escape_json(&dataset_root.display().to_string())
    ));
    json.push_str(&format!(
        "  \"output_root\": \"{}\",\n",
        escape_json(&output_root.display().to_string())
    ));
    json.push_str(&format!("  \"dataset_count\": {},\n", records.len()));
    json.push_str(&format!("  \"completed_count\": {completed},\n"));
    json.push_str(&format!("  \"failed_count\": {failed},\n"));
    json.push_str(&format!("  \"elapsed_ms\": {elapsed_ms},\n"));
    json.push_str("  \"datasets\": [\n");
    for (index, record) in records.iter().enumerate() {
        json.push_str("    {");
        json.push_str(&format!("\"name\": \"{}\"", escape_json(&record.name)));
        json.push_str(&format!(
            ", \"input_path\": \"{}\"",
            escape_json(&record.input_path.display().to_string())
        ));
        json.push_str(&format!(
            ", \"output_mesh\": \"{}\"",
            escape_json(&record.output_mesh.display().to_string())
        ));
        json.push_str(&format!(
            ", \"regression_summary\": \"{}\"",
            escape_json(&record.regression_summary.display().to_string())
        ));
        json.push_str(&format!(
            ", \"status\": \"{}\"",
            escape_json(&record.status)
        ));
        json.push_str(&format!(", \"elapsed_ms\": {}", record.elapsed_ms));
        if let Some(error) = &record.error {
            json.push_str(&format!(", \"error\": \"{}\"", escape_json(error)));
        }
        json.push('}');
        if index + 1 < records.len() {
            json.push(',');
        }
        json.push('\n');
    }
    json.push_str("  ]\n");
    json.push_str("}\n");

    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(json.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn write_dataset_batch_csv(path: &Path, records: &[BatchDatasetRecord]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "name,status,overall_status,overall_score,sfm_score,dense_geometry_score,surface_mesh_score,texture_score,frame_count,sparse_point_count,dense_point_count,dense_depth_coverage,dense_depth_candidate_mean_consistency,dense_depth_candidate_cross_view_ratio,dense_depth_candidate_weak_ratio,dense_fusion_cross_view_ratio,dense_fusion_track_aware_ratio,dense_fusion_mean_consistency,dense_fusion_weak_group_ratio,track_graph_mean_observation_count,track_graph_long_track_ratio,track_graph_weak_track_ratio,track_graph_mean_management_score,track_graph_frame_coverage_ratio,pose_graph_loop_edge_count,pose_graph_weak_loop_edge_ratio,pose_graph_cycle_count,pose_graph_weak_cycle_ratio,pose_graph_mean_cycle_residual,pose_graph_mean_constraint_residual,pose_graph_frame_coverage_ratio,ba_before_error,ba_after_error,ba_reprojection_improvement,ba_track_quality_improvement,tsdf_mesh_faces,runtime_mesh_triangles,runtime_mesh_boundary_filled_loops,runtime_mesh_bridge_triangles,runtime_mesh_bridge_accepted_pairs,runtime_mesh_bridge_pair_checks,runtime_mesh_bridge_candidate_pairs,runtime_mesh_bridge_support_rejected,runtime_mesh_bridge_geometry_rejected,runtime_mesh_bridge_quality_rejected,runtime_mesh_bridge_near_boundary_edges_after_bridge,runtime_mesh_bridge_near_boundary_edges_after_repair,runtime_mesh_bridge_boundary_pressure_score,runtime_mesh_final_component_count,texture_readiness_score,texture_width,texture_height,texture_projection_coverage_ratio,texture_mean_visibility,texture_low_visibility_ratio,texture_seam_color_delta,texture_chart_exposure_variance,texture_chart_coverage_ratio,elapsed_ms,input_path,output_mesh,regression_summary,error"
    )?;
    for record in records {
        let metrics = if record.error.is_none() {
            read_regression_metrics(&record.regression_summary).unwrap_or_default()
        } else {
            RegressionMetrics::default()
        };
        writeln!(
            writer,
            "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{:.6},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{},{:.6},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{}",
            csv_escape(&record.name),
            csv_escape(&record.status),
            csv_escape(metrics.overall_status.as_deref().unwrap_or("")),
            metrics.overall_score.unwrap_or(0.0),
            metrics.sfm_score.unwrap_or(0.0),
            metrics.dense_geometry_score.unwrap_or(0.0),
            metrics.surface_mesh_score.unwrap_or(0.0),
            metrics.texture_score.unwrap_or(0.0),
            metrics.frame_count.unwrap_or(0),
            metrics.sparse_point_count.unwrap_or(0),
            metrics.dense_point_count.unwrap_or(0),
            metrics.dense_depth_coverage.unwrap_or(0.0),
            metrics
                .dense_depth_candidate_mean_consistency
                .unwrap_or(0.0),
            metrics
                .dense_depth_candidate_cross_view_ratio
                .unwrap_or(0.0),
            metrics.dense_depth_candidate_weak_ratio.unwrap_or(0.0),
            metrics.dense_fusion_cross_view_ratio.unwrap_or(0.0),
            metrics.dense_fusion_track_aware_ratio.unwrap_or(0.0),
            metrics.dense_fusion_mean_consistency.unwrap_or(0.0),
            metrics.dense_fusion_weak_group_ratio.unwrap_or(0.0),
            metrics.track_graph_mean_observation_count.unwrap_or(0.0),
            metrics.track_graph_long_track_ratio.unwrap_or(0.0),
            metrics.track_graph_weak_track_ratio.unwrap_or(0.0),
            metrics.track_graph_mean_management_score.unwrap_or(0.0),
            metrics.track_graph_frame_coverage_ratio.unwrap_or(0.0),
            metrics.pose_graph_loop_edge_count.unwrap_or(0),
            metrics.pose_graph_weak_loop_edge_ratio.unwrap_or(0.0),
            metrics.pose_graph_cycle_count.unwrap_or(0),
            metrics.pose_graph_weak_cycle_ratio.unwrap_or(0.0),
            metrics.pose_graph_mean_cycle_residual.unwrap_or(0.0),
            metrics.pose_graph_mean_constraint_residual.unwrap_or(0.0),
            metrics.pose_graph_frame_coverage_ratio.unwrap_or(0.0),
            metrics.ba_before_error.unwrap_or(0.0),
            metrics.ba_after_error.unwrap_or(0.0),
            metrics.ba_reprojection_improvement.unwrap_or(0.0),
            metrics.ba_track_quality_improvement.unwrap_or(0.0),
            metrics.tsdf_mesh_faces.unwrap_or(0),
            metrics.runtime_mesh_triangles.unwrap_or(0),
            metrics.runtime_mesh_boundary_filled_loops.unwrap_or(0),
            metrics.runtime_mesh_bridge_triangles.unwrap_or(0),
            metrics.runtime_mesh_bridge_accepted_pairs.unwrap_or(0),
            metrics.runtime_mesh_bridge_pair_checks.unwrap_or(0),
            metrics.runtime_mesh_bridge_candidate_pairs.unwrap_or(0),
            metrics.runtime_mesh_bridge_support_rejected.unwrap_or(0),
            metrics.runtime_mesh_bridge_geometry_rejected.unwrap_or(0),
            metrics.runtime_mesh_bridge_quality_rejected.unwrap_or(0),
            metrics
                .runtime_mesh_bridge_near_boundary_edges_after_bridge
                .unwrap_or(0),
            metrics
                .runtime_mesh_bridge_near_boundary_edges_after_repair
                .unwrap_or(0),
            metrics
                .runtime_mesh_bridge_boundary_pressure_score
                .unwrap_or(0.0),
            metrics.runtime_mesh_final_component_count.unwrap_or(0),
            metrics.texture_readiness_score.unwrap_or(0.0),
            metrics.texture_width.unwrap_or(0),
            metrics.texture_height.unwrap_or(0),
            metrics.texture_projection_coverage_ratio.unwrap_or(0.0),
            metrics.texture_mean_visibility.unwrap_or(0.0),
            metrics.texture_low_visibility_ratio.unwrap_or(0.0),
            metrics.texture_seam_color_delta.unwrap_or(0.0),
            metrics.texture_chart_exposure_variance.unwrap_or(0.0),
            metrics.texture_chart_coverage_ratio.unwrap_or(0.0),
            record.elapsed_ms,
            csv_escape(&record.input_path.display().to_string()),
            csv_escape(&record.output_mesh.display().to_string()),
            csv_escape(&record.regression_summary.display().to_string()),
            csv_escape(record.error.as_deref().unwrap_or(""))
        )?;
    }
    writer.flush()?;
    Ok(())
}

#[derive(Debug, Clone, Default)]
struct RegressionMetrics {
    overall_status: Option<String>,
    overall_score: Option<f32>,
    sfm_score: Option<f32>,
    dense_geometry_score: Option<f32>,
    surface_mesh_score: Option<f32>,
    texture_score: Option<f32>,
    frame_count: Option<usize>,
    sparse_point_count: Option<usize>,
    dense_point_count: Option<usize>,
    dense_depth_coverage: Option<f32>,
    dense_depth_candidate_mean_consistency: Option<f32>,
    dense_depth_candidate_cross_view_ratio: Option<f32>,
    dense_depth_candidate_weak_ratio: Option<f32>,
    dense_fusion_cross_view_ratio: Option<f32>,
    dense_fusion_track_aware_ratio: Option<f32>,
    dense_fusion_mean_consistency: Option<f32>,
    dense_fusion_weak_group_ratio: Option<f32>,
    track_graph_mean_observation_count: Option<f32>,
    track_graph_long_track_ratio: Option<f32>,
    track_graph_weak_track_ratio: Option<f32>,
    track_graph_mean_management_score: Option<f32>,
    track_graph_frame_coverage_ratio: Option<f32>,
    pose_graph_loop_edge_count: Option<usize>,
    pose_graph_weak_loop_edge_ratio: Option<f32>,
    pose_graph_cycle_count: Option<usize>,
    pose_graph_weak_cycle_ratio: Option<f32>,
    pose_graph_mean_cycle_residual: Option<f32>,
    pose_graph_mean_constraint_residual: Option<f32>,
    pose_graph_frame_coverage_ratio: Option<f32>,
    ba_before_error: Option<f32>,
    ba_after_error: Option<f32>,
    ba_reprojection_improvement: Option<f32>,
    ba_track_quality_improvement: Option<f32>,
    tsdf_mesh_faces: Option<usize>,
    runtime_mesh_triangles: Option<usize>,
    runtime_mesh_boundary_filled_loops: Option<usize>,
    runtime_mesh_bridge_triangles: Option<usize>,
    runtime_mesh_bridge_accepted_pairs: Option<usize>,
    runtime_mesh_bridge_pair_checks: Option<usize>,
    runtime_mesh_bridge_candidate_pairs: Option<usize>,
    runtime_mesh_bridge_support_rejected: Option<usize>,
    runtime_mesh_bridge_geometry_rejected: Option<usize>,
    runtime_mesh_bridge_quality_rejected: Option<usize>,
    runtime_mesh_bridge_near_boundary_edges_after_bridge: Option<usize>,
    runtime_mesh_bridge_near_boundary_edges_after_repair: Option<usize>,
    runtime_mesh_bridge_boundary_pressure_score: Option<f32>,
    runtime_mesh_final_component_count: Option<usize>,
    texture_readiness_score: Option<f32>,
    texture_width: Option<usize>,
    texture_height: Option<usize>,
    texture_projection_coverage_ratio: Option<f32>,
    texture_mean_visibility: Option<f32>,
    texture_low_visibility_ratio: Option<f32>,
    texture_seam_color_delta: Option<f32>,
    texture_chart_exposure_variance: Option<f32>,
    texture_chart_coverage_ratio: Option<f32>,
}

fn read_regression_metrics(path: &Path) -> Option<RegressionMetrics> {
    let json = fs::read_to_string(path).ok()?;
    Some(RegressionMetrics {
        overall_status: json_string_field(&json, "overall_status"),
        overall_score: json_number_field(&json, "overall_score"),
        sfm_score: json_stage_score(&json, "sfm"),
        dense_geometry_score: json_stage_score(&json, "dense_geometry"),
        surface_mesh_score: json_stage_score(&json, "surface_mesh"),
        texture_score: json_stage_score(&json, "texture"),
        frame_count: json_usize_field(&json, "frame_count"),
        sparse_point_count: json_usize_field(&json, "sparse_point_count"),
        dense_point_count: json_usize_field(&json, "dense_point_count"),
        dense_depth_coverage: json_number_field(&json, "dense_depth_coverage"),
        dense_depth_candidate_mean_consistency: json_number_field(
            &json,
            "dense_depth_candidate_mean_consistency",
        ),
        dense_depth_candidate_cross_view_ratio: json_number_field(
            &json,
            "dense_depth_candidate_cross_view_ratio",
        ),
        dense_depth_candidate_weak_ratio: json_number_field(
            &json,
            "dense_depth_candidate_weak_ratio",
        ),
        dense_fusion_cross_view_ratio: json_number_field(&json, "dense_fusion_cross_view_ratio"),
        dense_fusion_track_aware_ratio: json_number_field(&json, "dense_fusion_track_aware_ratio"),
        dense_fusion_mean_consistency: json_number_field(&json, "dense_fusion_mean_consistency"),
        dense_fusion_weak_group_ratio: json_number_field(&json, "dense_fusion_weak_group_ratio"),
        track_graph_mean_observation_count: json_number_field(
            &json,
            "track_graph_mean_observation_count",
        ),
        track_graph_long_track_ratio: json_number_field(&json, "track_graph_long_track_ratio"),
        track_graph_weak_track_ratio: json_number_field(&json, "track_graph_weak_track_ratio"),
        track_graph_mean_management_score: json_number_field(
            &json,
            "track_graph_mean_management_score",
        ),
        track_graph_frame_coverage_ratio: json_number_field(
            &json,
            "track_graph_frame_coverage_ratio",
        ),
        pose_graph_loop_edge_count: json_usize_field(&json, "pose_graph_loop_edge_count"),
        pose_graph_weak_loop_edge_ratio: json_number_field(
            &json,
            "pose_graph_weak_loop_edge_ratio",
        ),
        pose_graph_cycle_count: json_usize_field(&json, "pose_graph_cycle_count"),
        pose_graph_weak_cycle_ratio: json_number_field(&json, "pose_graph_weak_cycle_ratio"),
        pose_graph_mean_cycle_residual: json_number_field(&json, "pose_graph_mean_cycle_residual"),
        pose_graph_mean_constraint_residual: json_number_field(
            &json,
            "pose_graph_mean_constraint_residual",
        ),
        pose_graph_frame_coverage_ratio: json_number_field(
            &json,
            "pose_graph_frame_coverage_ratio",
        ),
        ba_before_error: json_number_field(&json, "ba_before_error"),
        ba_after_error: json_number_field(&json, "ba_after_error"),
        ba_reprojection_improvement: json_number_field(&json, "ba_reprojection_improvement"),
        ba_track_quality_improvement: json_number_field(&json, "ba_track_quality_improvement"),
        tsdf_mesh_faces: json_usize_field(&json, "tsdf_mesh_faces"),
        runtime_mesh_triangles: json_usize_field(&json, "runtime_mesh_triangles"),
        runtime_mesh_boundary_filled_loops: json_usize_field(
            &json,
            "runtime_mesh_boundary_filled_loops",
        ),
        runtime_mesh_bridge_triangles: json_usize_field(&json, "runtime_mesh_bridge_triangles"),
        runtime_mesh_bridge_accepted_pairs: json_usize_field(
            &json,
            "runtime_mesh_bridge_accepted_pairs",
        ),
        runtime_mesh_bridge_pair_checks: json_usize_field(&json, "runtime_mesh_bridge_pair_checks"),
        runtime_mesh_bridge_candidate_pairs: json_usize_field(
            &json,
            "runtime_mesh_bridge_candidate_pairs",
        ),
        runtime_mesh_bridge_support_rejected: json_usize_field(
            &json,
            "runtime_mesh_bridge_support_rejected",
        ),
        runtime_mesh_bridge_geometry_rejected: json_usize_field(
            &json,
            "runtime_mesh_bridge_geometry_rejected",
        ),
        runtime_mesh_bridge_quality_rejected: json_usize_field(
            &json,
            "runtime_mesh_bridge_quality_rejected",
        ),
        runtime_mesh_bridge_near_boundary_edges_after_bridge: json_usize_field(
            &json,
            "runtime_mesh_bridge_near_boundary_edges_after_bridge",
        ),
        runtime_mesh_bridge_near_boundary_edges_after_repair: json_usize_field(
            &json,
            "runtime_mesh_bridge_near_boundary_edges_after_repair",
        ),
        runtime_mesh_bridge_boundary_pressure_score: json_number_field(
            &json,
            "runtime_mesh_bridge_boundary_pressure_score",
        ),
        runtime_mesh_final_component_count: json_usize_field(
            &json,
            "runtime_mesh_final_component_count",
        ),
        texture_readiness_score: json_number_field(&json, "texture_readiness_score"),
        texture_width: json_usize_field(&json, "texture_width"),
        texture_height: json_usize_field(&json, "texture_height"),
        texture_projection_coverage_ratio: json_number_field(
            &json,
            "texture_projection_coverage_ratio",
        ),
        texture_mean_visibility: json_number_field(&json, "texture_mean_visibility"),
        texture_low_visibility_ratio: json_number_field(&json, "texture_low_visibility_ratio"),
        texture_seam_color_delta: json_number_field(&json, "texture_seam_color_delta"),
        texture_chart_exposure_variance: json_number_field(
            &json,
            "texture_chart_exposure_variance",
        ),
        texture_chart_coverage_ratio: json_number_field(&json, "texture_chart_coverage_ratio"),
    })
}

fn json_stage_score(json: &str, stage_name: &str) -> Option<f32> {
    let stage_key = format!("\"{stage_name}\":{{");
    let stage_start = json.find(&stage_key)? + stage_key.len();
    let stage = &json[stage_start..];
    json_number_field(stage, "score")
}

fn json_string_field(json: &str, field_name: &str) -> Option<String> {
    let key = format!("\"{field_name}\":\"");
    let start = json.find(&key)? + key.len();
    let rest = &json[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn json_usize_field(json: &str, field_name: &str) -> Option<usize> {
    json_number_token(json, field_name)?.parse().ok()
}

fn json_number_field(json: &str, field_name: &str) -> Option<f32> {
    json_number_token(json, field_name)?.parse().ok()
}

fn json_number_token<'a>(json: &'a str, field_name: &str) -> Option<&'a str> {
    let key = format!("\"{field_name}\":");
    let start = json.find(&key)? + key.len();
    let rest = json[start..].trim_start();
    let end = rest
        .find(|ch: char| !(ch.is_ascii_digit() || ch == '.' || ch == '-'))
        .unwrap_or(rest.len());
    if end == 0 { None } else { Some(&rest[..end]) }
}

fn csv_escape(value: &str) -> String {
    if value.contains(',') || value.contains('"') || value.contains('\n') || value.contains('\r') {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn escape_json(value: &str) -> String {
    value
        .chars()
        .flat_map(|ch| match ch {
            '"' => "\\\"".chars().collect::<Vec<_>>(),
            '\\' => "\\\\".chars().collect::<Vec<_>>(),
            '\n' => "\\n".chars().collect::<Vec<_>>(),
            '\r' => "\\r".chars().collect::<Vec<_>>(),
            '\t' => "\\t".chars().collect::<Vec<_>>(),
            _ => vec![ch],
        })
        .collect()
}
