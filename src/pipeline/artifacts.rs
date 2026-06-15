use crate::error::Result;
use crate::pipeline::mesh_generator::MeshGenerationReport;
use crate::pipeline::sfm::{DensePoint, SfmResult, dense_depth_sample_candidate_consistency};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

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
    let output_dir = output_mesh_path.parent().unwrap_or_else(|| Path::new("."));
    write_reconstruction_report(
        &output_dir.join("ReconstructionReport.json"),
        output_mesh_path,
        sfm_result,
        mesh_report,
    )?;
    write_sparse_points_ply(&output_dir.join("SparsePoints.ply"), sfm_result)?;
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
        "{{\"available\":true,\"used_field_surface\":{},\"runtime_vertices\":{},\"runtime_triangles\":{},\"boundary_filled_loops\":{},\"early_component_count_before\":{},\"early_component_count_after\":{},\"final_component_count_before\":{},\"final_component_count_after\":{},\"tsdf_zero_crossing_triangles\":{},\"tsdf_zero_crossing_overlap_skipped\":{},\"tsdf_zero_crossing_candidate_cubes\":{},\"tsdf_zero_crossing_total_candidate_cubes\":{},\"tsdf_zero_crossing_hit_budget\":{},\"bridge_triangles\":{},\"bridge_accepted_pairs\":{},\"bridge_pair_checks\":{},\"bridge_candidate_pairs\":{},\"bridge_support_rejected\":{},\"bridge_geometry_rejected\":{},\"bridge_quality_rejected\":{},\"bridge_near_boundary_edges_after_bridge\":{},\"bridge_near_boundary_edges_after_repair\":{},\"bridge_boundary_pressure_score\":{:.6},\"bridge_hit_budget\":{}}}",
        report.used_field_surface,
        report.runtime_vertices,
        report.runtime_triangles,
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
        "{{\"group_count\":{},\"cross_view_group_ratio\":{:.6},\"mean_group_consistency\":{:.6},\"weak_group_ratio\":{:.6}}}",
        metrics.group_count,
        metrics.cross_view_group_ratio,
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
        "{{\"schema\":\"aiholoimager_rust.dataset_regression.v1\",\"overall_status\":\"{}\",\"overall_score\":{:.6},\"stages\":{{\"sfm\":{{\"status\":\"{}\",\"score\":{:.6}}},\"dense_geometry\":{{\"status\":\"{}\",\"score\":{:.6}}},\"surface_mesh\":{{\"status\":\"{}\",\"score\":{:.6}}},\"texture\":{{\"status\":\"{}\",\"score\":{:.6}}}}},\"metrics\":{{\"frame_count\":{},\"pair_match_count\":{},\"feature_track_count\":{},\"sparse_point_count\":{},\"dense_point_count\":{},\"dense_depth_sample_count\":{},\"dense_depth_cell_count\":{},\"dense_depth_coverage\":{:.6},\"dense_depth_candidate_count\":{},\"dense_depth_candidate_mean_consistency\":{:.6},\"dense_depth_candidate_cross_view_ratio\":{:.6},\"dense_depth_candidate_weak_ratio\":{:.6},\"dense_fusion_group_count\":{},\"dense_fusion_cross_view_ratio\":{:.6},\"dense_fusion_mean_consistency\":{:.6},\"dense_fusion_weak_group_ratio\":{:.6},\"reconstruction_quality\":{:.6},\"optimized_match_ratio\":{:.6},\"mean_track_views\":{:.6},\"pose_stability\":{:.6},\"track_consistency\":{:.6},\"track_graph_mean_observation_count\":{:.6},\"track_graph_long_track_ratio\":{:.6},\"track_graph_weak_track_ratio\":{:.6},\"track_graph_mean_management_score\":{:.6},\"track_graph_frame_coverage_ratio\":{:.6},\"pose_graph_edge_count\":{},\"pose_graph_loop_edge_count\":{},\"pose_graph_weak_loop_edge_ratio\":{:.6},\"pose_graph_cycle_count\":{},\"pose_graph_weak_cycle_ratio\":{:.6},\"pose_graph_mean_cycle_residual\":{:.6},\"pose_graph_mean_constraint_confidence\":{:.6},\"pose_graph_mean_constraint_residual\":{:.6},\"pose_graph_frame_coverage_ratio\":{:.6},\"ba_before_error\":{:.6},\"ba_after_error\":{:.6},\"ba_reprojection_improvement\":{:.6},\"ba_track_quality_improvement\":{:.6},\"tsdf_support_score\":{:.6},\"tsdf_mesh_faces\":{},\"tsdf_mesh_largest_component_ratio\":{:.6},\"runtime_mesh_triangles\":{},\"runtime_mesh_boundary_filled_loops\":{},\"runtime_mesh_bridge_triangles\":{},\"runtime_mesh_bridge_accepted_pairs\":{},\"runtime_mesh_bridge_pair_checks\":{},\"runtime_mesh_bridge_candidate_pairs\":{},\"runtime_mesh_bridge_support_rejected\":{},\"runtime_mesh_bridge_geometry_rejected\":{},\"runtime_mesh_bridge_quality_rejected\":{},\"runtime_mesh_bridge_near_boundary_edges_after_bridge\":{},\"runtime_mesh_bridge_near_boundary_edges_after_repair\":{},\"runtime_mesh_bridge_boundary_pressure_score\":{:.6},\"runtime_mesh_final_component_count\":{},\"texture_readiness_score\":{:.6}}},\"failures\":{},\"warnings\":{}}}",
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
        DenseTsdfMeshArtifact, DenseTsdfMeshVertex, MeshGenerationReport,
        adaptive_tsdf_component_filter_policy, build_dense_tsdf_grid, compute_dense_tsdf_summary,
        retain_significant_tsdf_components, save_reconstruction_artifacts,
        save_reconstruction_artifacts_with_mesh_report, tsdf_mesh_cube_continuity_score,
    };
    use crate::pipeline::sfm::{
        BoundingBox, CameraIntrinsics, CameraPose, DensePoint, FeatureTrack, FrameInfo,
        FramePairMatch, SfmResult, SparsePoint,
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
                },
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

        assert!(report.contains("\"sparse_point_count\": 1"));
        assert!(report.contains("\"reconstruction_quality\": 0.420000"));
        assert!(report.contains("\"dense_depth_candidate_summary\""));
        assert!(report.contains("\"dense_tsdf_summary\""));
        assert!(report.contains("\"dense_tsdf_mesh_summary\""));
        assert!(report.contains("\"runtime_mesh_summary\""));
        assert!(report.contains("\"available\":false"));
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

        assert!(report.contains("\"runtime_mesh_summary\""));
        assert!(report.contains("\"available\":true"));
        assert!(report.contains("\"bridge_triangles\":6"));
        assert!(report.contains("\"bridge_pair_checks\":12"));
        assert!(report.contains("\"bridge_quality_rejected\":2"));
        assert!(report.contains("\"bridge_near_boundary_edges_after_bridge\":14"));
        assert!(report.contains("\"bridge_near_boundary_edges_after_repair\":8"));
        assert!(report.contains("\"bridge_boundary_pressure_score\":0.250000"));
        assert!(regression.contains("\"runtime_mesh_triangles\":80"));
        assert!(regression.contains("\"runtime_mesh_bridge_triangles\":6"));
        assert!(regression.contains("\"runtime_mesh_bridge_pair_checks\":12"));
        assert!(regression.contains("\"runtime_mesh_bridge_quality_rejected\":2"));
        assert!(regression.contains("\"runtime_mesh_bridge_near_boundary_edges_after_bridge\":14"));
        assert!(regression.contains("\"runtime_mesh_bridge_near_boundary_edges_after_repair\":8"));
        assert!(regression.contains("\"runtime_mesh_bridge_boundary_pressure_score\":0.250000"));
        assert!(regression.contains("\"runtime_mesh_final_component_count\":1"));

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
}
