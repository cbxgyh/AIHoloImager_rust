use crate::mesh::{
    ComponentSummary, Mesh, TextureImage, Vertex, local_curvature_hint, local_thickness_hint,
};
use crate::pipeline::imager::{Api, DeviceType};
use crate::pipeline::sfm::{DensePoint, SfmResult};
use std::collections::{HashMap, HashSet, VecDeque};

const GRID_RESOLUTION: usize = 18;
const ISO_LEVEL: f32 = 0.55;
const TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 5, 1, 6],
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
];

#[derive(Debug, Clone)]
pub struct MeshGenerator {
    device: DeviceType,
    api: Api,
    verbose: bool,
}

#[derive(Debug, Clone, Default)]
pub struct MeshGenerationReport {
    pub used_field_surface: bool,
    pub runtime_vertices: usize,
    pub runtime_triangles: usize,
    pub texture_width: u32,
    pub texture_height: u32,
    pub texture_projection_coverage_ratio: f32,
    pub texture_mean_visibility: f32,
    pub texture_low_visibility_ratio: f32,
    pub texture_seam_color_delta: f32,
    pub texture_chart_exposure_variance: f32,
    pub texture_chart_coverage_ratio: f32,
    pub texture_confidence_map_luma8: Vec<u8>,
    pub texture_visibility_map_luma8: Vec<u8>,
    pub texture_chart_stats: Vec<TextureChartStat>,
    pub boundary_filled_loops: usize,
    pub early_component_count_before: usize,
    pub early_component_count_after: usize,
    pub final_component_count_before: usize,
    pub final_component_count_after: usize,
    pub tsdf_zero_crossing_triangles: usize,
    pub tsdf_zero_crossing_overlap_skipped: usize,
    pub tsdf_zero_crossing_candidate_cubes: usize,
    pub tsdf_zero_crossing_total_candidate_cubes: usize,
    pub tsdf_zero_crossing_hit_budget: bool,
    pub bridge_triangles: usize,
    pub bridge_accepted_pairs: usize,
    pub bridge_pair_checks: usize,
    pub bridge_candidate_pairs: usize,
    pub bridge_support_rejected: usize,
    pub bridge_geometry_rejected: usize,
    pub bridge_quality_rejected: usize,
    pub bridge_near_boundary_edges_after_bridge: usize,
    pub bridge_near_boundary_edges_after_repair: usize,
    pub bridge_boundary_pressure_score: f32,
    pub bridge_hit_budget: bool,
}

#[derive(Debug, Clone)]
pub struct GeneratedMesh {
    pub mesh: Mesh,
    pub report: MeshGenerationReport,
}

#[derive(Debug, Clone)]
struct GeneratedTexture {
    image: TextureImage,
    coverage_ratio: f32,
    mean_visibility: f32,
    low_visibility_ratio: f32,
    seam_color_delta: f32,
    chart_exposure_variance: f32,
    chart_coverage_ratio: f32,
    confidence_map_luma8: Vec<u8>,
    visibility_map_luma8: Vec<u8>,
    chart_stats: Vec<TextureChartStat>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TextureChartStat {
    pub chart_id: u8,
    pub texel_count: usize,
    pub coverage_ratio: f32,
    pub mean_luma: f32,
    pub mean_confidence: f32,
    pub mean_visibility: f32,
}

#[derive(Debug, Clone, Default)]
struct TextureDiagnostics {
    seam_color_delta: f32,
    chart_exposure_variance: f32,
    chart_coverage_ratio: f32,
    chart_stats: Vec<TextureChartStat>,
}

impl MeshGenerator {
    pub fn new(device: DeviceType, api: Api, verbose: bool) -> Self {
        Self {
            device,
            api,
            verbose,
        }
    }

    pub fn generate(&self, sfm_result: &SfmResult, texture_size: u32) -> GeneratedMesh {
        let frame_count = sfm_result.frames.len().max(1);
        let point_count = sfm_result.sparse_points.len().max(1);
        let dense_point_count = sfm_result.dense_points.len().max(1);
        let track_count = sfm_result.feature_tracks.len().max(1);
        let detail_boost = ((sfm_result.reconstruction_quality * 24.0)
            + (sfm_result.optimized_match_ratio * 12.0)
            + (track_count as f32 / frame_count as f32).min(12.0)
            + (dense_point_count as f32 / frame_count as f32).min(24.0) * 0.35
            + sfm_result.pose_stability * 8.0
            + sfm_result.track_consistency * 8.0)
            .round() as usize;
        let lat_segments = (frame_count * 3 + detail_boost).clamp(16, 84);
        let lon_segments = (frame_count * 5 + detail_boost * 2).clamp(32, 168);
        let radius = sfm_result.estimated_radius
            + (texture_size as f32 / 4096.0) * 0.12
            + (sfm_result.average_aspect_ratio - 1.0).abs() * 0.05;
        let bounds = sfm_result.sparse_bounds.size();
        let size_x = bounds[0].abs().max(0.35);
        let size_y = bounds[1].abs().max(0.35);
        let size_z = bounds[2].abs().max(0.35);

        if self.verbose {
            println!(
                "Mesh stage: device={:?}, api={:?}, lat={}, lon={}, radius={:.3}, quality={:.3}, sparse_points={}, dense_points={}, tracks={}",
                self.device,
                self.api,
                lat_segments,
                lon_segments,
                radius,
                sfm_result.reconstruction_quality,
                point_count,
                dense_point_count,
                track_count
            );
        }

        let scale = 0.9
            + (sfm_result.point_count as f32 / 65_536.0) * 0.18
            + (sfm_result.dense_point_count as f32 / 131_072.0).min(0.14)
            + sfm_result.average_brightness * 0.03
            + sfm_result.mean_track_views.min(4.0) * 0.015
            + sfm_result.dense_depth_coverage * 0.04
            + sfm_result.pose_stability * 0.02;
        let field_mesh = self.reconstruct_surface_from_sparse_points(
            sfm_result,
            [scale * size_x, scale * size_y, scale * size_z],
        );
        if field_mesh.mesh.indices.len() >= 6 && field_mesh.mesh.vertices.len() >= 4 {
            let mut field_mesh = field_mesh;
            if self.verbose {
                println!(
                    "Mesh field surface: vertices={}, triangles={}, iso_level={:.2}",
                    field_mesh.mesh.vertices.len(),
                    field_mesh.mesh.indices.len() / 3,
                    ISO_LEVEL
                );
            }
            let texture = self.generate_albedo_texture(&field_mesh.mesh, sfm_result, texture_size);
            field_mesh.report.texture_width = texture.image.width;
            field_mesh.report.texture_height = texture.image.height;
            field_mesh.report.texture_projection_coverage_ratio = texture.coverage_ratio;
            field_mesh.report.texture_mean_visibility = texture.mean_visibility;
            field_mesh.report.texture_low_visibility_ratio = texture.low_visibility_ratio;
            field_mesh.report.texture_seam_color_delta = texture.seam_color_delta;
            field_mesh.report.texture_chart_exposure_variance = texture.chart_exposure_variance;
            field_mesh.report.texture_chart_coverage_ratio = texture.chart_coverage_ratio;
            field_mesh.report.texture_confidence_map_luma8 = texture.confidence_map_luma8.clone();
            field_mesh.report.texture_visibility_map_luma8 = texture.visibility_map_luma8.clone();
            field_mesh.report.texture_chart_stats = texture.chart_stats.clone();
            field_mesh.mesh.albedo_texture = Some(texture.image);
            return field_mesh;
        }

        let mut mesh = Mesh::uv_sphere(lat_segments, lon_segments, radius);
        mesh.scale_non_uniform([scale * size_x, scale * size_y, scale * size_z]);

        if !sfm_result.sparse_points.is_empty() {
            for (index, vertex) in mesh.vertices.iter_mut().enumerate() {
                let point = sfm_result.sparse_points[index % sfm_result.sparse_points.len()];
                let influence = point.confidence
                    * (0.05 + point.view_count as f32 * 0.01)
                    * (0.9 + sfm_result.track_consistency * 0.1);
                vertex.position[0] += point.position[0] * influence;
                vertex.position[1] += point.position[1] * influence;
                vertex.position[2] += point.position[2] * influence * 0.6;
                if !sfm_result.dense_points.is_empty() {
                    let dense_point =
                        sfm_result.dense_points[index % sfm_result.dense_points.len()];
                    let dense_influence = dense_point.confidence
                        * (0.035 + dense_point.supporting_views as f32 * 0.006)
                        * (0.9 + sfm_result.dense_depth_coverage * 0.1);
                    vertex.position[0] += dense_point.position[0] * dense_influence;
                    vertex.position[1] += dense_point.position[1] * dense_influence;
                    vertex.position[2] += dense_point.position[2] * dense_influence * 0.72;
                }
            }
        }

        let texture = self.generate_albedo_texture(&mesh, sfm_result, texture_size);
        let texture_width = texture.image.width;
        let texture_height = texture.image.height;
        let texture_projection_coverage_ratio = texture.coverage_ratio;
        let texture_mean_visibility = texture.mean_visibility;
        let texture_low_visibility_ratio = texture.low_visibility_ratio;
        let texture_seam_color_delta = texture.seam_color_delta;
        let texture_chart_exposure_variance = texture.chart_exposure_variance;
        let texture_chart_coverage_ratio = texture.chart_coverage_ratio;
        let texture_confidence_map_luma8 = texture.confidence_map_luma8.clone();
        let texture_visibility_map_luma8 = texture.visibility_map_luma8.clone();
        let texture_chart_stats = texture.chart_stats.clone();
        mesh.albedo_texture = Some(texture.image);
        if self.verbose {
            println!(
                "Mesh fallback surface: vertices={}, triangles={}",
                mesh.vertices.len(),
                mesh.indices.len() / 3
            );
        }
        GeneratedMesh {
            report: MeshGenerationReport {
                used_field_surface: false,
                runtime_vertices: mesh.vertices.len(),
                runtime_triangles: mesh.indices.len() / 3,
                texture_width,
                texture_height,
                texture_projection_coverage_ratio,
                texture_mean_visibility,
                texture_low_visibility_ratio,
                texture_seam_color_delta,
                texture_chart_exposure_variance,
                texture_chart_coverage_ratio,
                texture_confidence_map_luma8,
                texture_visibility_map_luma8,
                texture_chart_stats,
                ..Default::default()
            },
            mesh,
        }
    }

    fn reconstruct_surface_from_sparse_points(
        &self,
        sfm_result: &SfmResult,
        scale: [f32; 3],
    ) -> GeneratedMesh {
        let resolution =
            (GRID_RESOLUTION as f32 + sfm_result.reconstruction_quality * 6.0).round() as usize;
        let resolution = resolution.clamp(12, 24);
        let bounds = sfm_result.sparse_bounds;
        let min = [
            bounds.min[0] * scale[0] - 0.08,
            bounds.min[1] * scale[1] - 0.08,
            bounds.min[2] * scale[2] - 0.08,
        ];
        let max = [
            bounds.max[0] * scale[0] + 0.08,
            bounds.max[1] * scale[1] + 0.08,
            bounds.max[2] * scale[2] + 0.08,
        ];

        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let step = [
            (max[0] - min[0]) / resolution as f32,
            (max[1] - min[1]) / resolution as f32,
            (max[2] - min[2]) / resolution as f32,
        ];

        let mut field = vec![0.0_f32; resolution * resolution * resolution];
        let tsdf_grid = DenseTsdfSupportGrid::from_sfm(sfm_result, resolution, min, max);
        for z in 0..resolution {
            for y in 0..resolution {
                for x in 0..resolution {
                    let position = [
                        min[0] + step[0] * x as f32,
                        min[1] + step[1] * y as f32,
                        min[2] + step[2] * z as f32,
                    ];
                    field[field_index(resolution, x, y, z)] =
                        sample_density(position, sfm_result, tsdf_grid.as_ref());
                }
            }
        }

        for z in 0..resolution - 1 {
            for y in 0..resolution - 1 {
                for x in 0..resolution - 1 {
                    let (cube_positions, cube_values) =
                        collect_cube_samples(&field, resolution, x, y, z, min, step);
                    if cube_values.iter().all(|value| *value < ISO_LEVEL)
                        || cube_values.iter().all(|value| *value >= ISO_LEVEL)
                    {
                        continue;
                    }
                    polygonize_cube(
                        &mut vertices,
                        &mut indices,
                        cube_positions,
                        cube_values,
                        sfm_result,
                        tsdf_grid.as_ref(),
                        step,
                    );
                }
            }
        }

        let mut mesh = Mesh {
            vertices,
            indices,
            albedo_texture: None,
        };
        let tsdf_append = if let Some(grid) = tsdf_grid.as_ref() {
            append_tsdf_zero_crossing_surface(&mut mesh, grid, sfm_result, step)
        } else {
            TsdfAppendStats::default()
        };
        mesh.weld_vertices(1e-5);
        let min_triangle_area = (step[0] * step[1] + step[1] * step[2] + step[0] * step[2]) / 24.0;
        mesh.remove_small_triangles(min_triangle_area);
        let bridge_stats = if let Some(grid) = tsdf_grid.as_ref() {
            bridge_tsdf_supported_component_gaps(&mut mesh, grid, sfm_result, step)
        } else {
            ComponentBridgeStats::default()
        };
        if bridge_stats.appended_triangles > 0 {
            mesh.weld_vertices(1e-5);
            mesh.remove_small_triangles(min_triangle_area * 0.7);
        }
        let early_component_filter = retain_adaptive_surface_components(&mut mesh, sfm_result);
        mesh.recompute_normals();
        project_vertices_to_isosurface(&mut mesh, sfm_result, tsdf_grid.as_ref(), step, 2);
        let relax_factor = (0.08 + sfm_result.track_consistency * 0.12).clamp(0.08, 0.20);
        mesh.relax_positions(2, relax_factor);
        let max_edge_length = step[0].max(step[1]).max(step[2]) * 1.75;
        let max_triangle_area = min_triangle_area * 2.6;
        mesh.subdivide_large_triangles(max_edge_length, max_triangle_area);
        project_vertices_to_isosurface(&mut mesh, sfm_result, tsdf_grid.as_ref(), step, 1);
        mesh.relax_positions(1, relax_factor * 0.7);
        let filled_loops =
            mesh.fill_small_boundary_loops(10, max_edge_length * 4.5, max_triangle_area * 3.5);
        mesh.remove_small_triangles(min_triangle_area * 0.8);
        let final_component_filter = retain_adaptive_surface_components(&mut mesh, sfm_result);
        let bridge_near_boundary_edges_after_repair =
            bridge_boundary_edges_near_endpoints(&mesh, &bridge_stats);
        let bridge_boundary_pressure_score = bridge_boundary_pressure_score(
            bridge_near_boundary_edges_after_repair,
            bridge_stats.accepted_endpoint_positions.len(),
        );
        if filled_loops > 0 {
            mesh.taubin_smooth(1, 0.18, -0.19);
        }
        mesh.split_vertices_for_box_projection(0.06);
        if self.verbose && filled_loops > 0 {
            println!("Mesh boundary repair: filled_loops={filled_loops}");
        }
        if self.verbose {
            println!(
                "Mesh component filter: early=min_faces:{},min_ratio:{:.3},components:{}->{}, final=min_faces:{},min_ratio:{:.3},components:{}->{}",
                early_component_filter.min_triangles,
                early_component_filter.min_ratio,
                early_component_filter.before.component_count,
                early_component_filter.after.component_count,
                final_component_filter.min_triangles,
                final_component_filter.min_ratio,
                final_component_filter.before.component_count,
                final_component_filter.after.component_count,
            );
        }
        if self.verbose && tsdf_append.appended_triangles > 0 {
            println!(
                "Mesh TSDF zero-crossing surface: triangles={}, overlap_skipped={}, candidate_cubes={}/{}, hit_budget={}",
                tsdf_append.appended_triangles,
                tsdf_append.overlap_skipped,
                tsdf_append.candidate_cubes,
                tsdf_append.total_candidate_cubes,
                tsdf_append.hit_budget
            );
        }
        if self.verbose && bridge_stats.candidate_pairs > 0 {
            println!(
                "Mesh TSDF component bridge prior: triangles={}, accepted_pairs={}, pair_checks={}, candidate_pairs={}, support_rejected={}, geometry_rejected={}, quality_rejected={}, near_boundary_edges_after_bridge={}, near_boundary_edges_after_repair={}, boundary_pressure_score={:.3}, hit_budget={}",
                bridge_stats.appended_triangles,
                bridge_stats.accepted_pairs,
                bridge_stats.pair_checks,
                bridge_stats.candidate_pairs,
                bridge_stats.support_rejected,
                bridge_stats.geometry_rejected,
                bridge_stats.quality_rejected,
                bridge_stats.near_boundary_edges_after_bridge,
                bridge_near_boundary_edges_after_repair,
                bridge_boundary_pressure_score,
                bridge_stats.hit_budget
            );
        }
        let report = MeshGenerationReport {
            used_field_surface: true,
            runtime_vertices: mesh.vertices.len(),
            runtime_triangles: mesh.indices.len() / 3,
            texture_width: 0,
            texture_height: 0,
            texture_projection_coverage_ratio: 0.0,
            texture_mean_visibility: 0.0,
            texture_low_visibility_ratio: 0.0,
            texture_seam_color_delta: 0.0,
            texture_chart_exposure_variance: 0.0,
            texture_chart_coverage_ratio: 0.0,
            texture_confidence_map_luma8: Vec::new(),
            texture_visibility_map_luma8: Vec::new(),
            texture_chart_stats: Vec::new(),
            boundary_filled_loops: filled_loops,
            early_component_count_before: early_component_filter.before.component_count,
            early_component_count_after: early_component_filter.after.component_count,
            final_component_count_before: final_component_filter.before.component_count,
            final_component_count_after: final_component_filter.after.component_count,
            tsdf_zero_crossing_triangles: tsdf_append.appended_triangles,
            tsdf_zero_crossing_overlap_skipped: tsdf_append.overlap_skipped,
            tsdf_zero_crossing_candidate_cubes: tsdf_append.candidate_cubes,
            tsdf_zero_crossing_total_candidate_cubes: tsdf_append.total_candidate_cubes,
            tsdf_zero_crossing_hit_budget: tsdf_append.hit_budget,
            bridge_triangles: bridge_stats.appended_triangles,
            bridge_accepted_pairs: bridge_stats.accepted_pairs,
            bridge_pair_checks: bridge_stats.pair_checks,
            bridge_candidate_pairs: bridge_stats.candidate_pairs,
            bridge_support_rejected: bridge_stats.support_rejected,
            bridge_geometry_rejected: bridge_stats.geometry_rejected,
            bridge_quality_rejected: bridge_stats.quality_rejected,
            bridge_near_boundary_edges_after_bridge: bridge_stats.near_boundary_edges_after_bridge,
            bridge_near_boundary_edges_after_repair,
            bridge_boundary_pressure_score,
            bridge_hit_budget: bridge_stats.hit_budget,
        };
        GeneratedMesh { mesh, report }
    }

    fn generate_albedo_texture(
        &self,
        mesh: &Mesh,
        sfm_result: &SfmResult,
        texture_size: u32,
    ) -> GeneratedTexture {
        let size = (texture_size / 16).clamp(64, 256);
        let width = size;
        let height = size;
        let mut accum = vec![0.0_f32; (width * height * 3) as usize];
        let mut weight = vec![0.0_f32; (width * height) as usize];
        let mut visibility = vec![0.0_f32; (width * height) as usize];
        let mut depth = vec![f32::INFINITY; (width * height) as usize];
        let mut chart = vec![u8::MAX; (width * height) as usize];

        let fallback = [
            (sfm_result.average_brightness * 255.0).clamp(0.0, 255.0) as u8,
            (sfm_result.average_brightness * 235.0).clamp(0.0, 255.0) as u8,
            (sfm_result.average_brightness * 215.0).clamp(0.0, 255.0) as u8,
        ];

        rasterize_texture_projection(
            mesh,
            sfm_result,
            width,
            height,
            &mut accum,
            &mut weight,
            &mut visibility,
            &mut depth,
            &mut chart,
        );
        stabilize_texture_samples(&mut accum, &mut weight, &mut visibility, width, height, 2);

        let total_texels = weight.len().max(1) as f32;
        let mut covered_texels = 0usize;
        let mut visibility_sum = 0.0_f32;
        let mut low_visibility_texels = 0usize;
        for (&texel_weight, &texel_visibility) in weight.iter().zip(visibility.iter()) {
            if texel_weight > 0.0 {
                covered_texels += 1;
                let normalized_visibility = texel_visibility.clamp(0.0, 1.0);
                visibility_sum += normalized_visibility;
                if normalized_visibility < 0.35 {
                    low_visibility_texels += 1;
                }
            }
        }
        let covered_texels_f = covered_texels.max(1) as f32;
        let coverage_ratio = (covered_texels as f32 / total_texels).clamp(0.0, 1.0);
        let mean_visibility = if covered_texels == 0 {
            0.0
        } else {
            (visibility_sum / covered_texels_f).clamp(0.0, 1.0)
        };
        let low_visibility_ratio = if covered_texels == 0 {
            1.0
        } else {
            (low_visibility_texels as f32 / covered_texels_f).clamp(0.0, 1.0)
        };
        let confidence_map_luma8 = texture_scalar_map_luma8(&weight);
        let visibility_map_luma8 = texture_scalar_map_luma8(&visibility);

        let mut data = vec![0u8; (width * height * 4) as usize];

        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let data_idx = idx * 4;
                let accum_idx = idx * 3;
                if weight[idx] > 0.0 {
                    let visibility_gain =
                        (0.85 + visibility[idx].clamp(0.0, 1.0) * 0.15).clamp(0.75, 1.0);
                    data[data_idx] = ((accum[accum_idx] / weight[idx]) * 255.0 * visibility_gain)
                        .clamp(0.0, 255.0) as u8;
                    data[data_idx + 1] =
                        ((accum[accum_idx + 1] / weight[idx]) * 255.0 * visibility_gain)
                            .clamp(0.0, 255.0) as u8;
                    data[data_idx + 2] =
                        ((accum[accum_idx + 2] / weight[idx]) * 255.0 * visibility_gain)
                            .clamp(0.0, 255.0) as u8;
                } else {
                    let u = x as f32 / (width - 1).max(1) as f32;
                    let v = y as f32 / (height - 1).max(1) as f32;
                    data[data_idx] =
                        ((fallback[0] as f32) * (0.82 + u * 0.18)).clamp(0.0, 255.0) as u8;
                    data[data_idx + 1] =
                        ((fallback[1] as f32) * (0.82 + v * 0.18)).clamp(0.0, 255.0) as u8;
                    data[data_idx + 2] =
                        ((fallback[2] as f32) * (0.82 + (1.0 - u) * 0.18)).clamp(0.0, 255.0) as u8;
                }
                data[data_idx + 3] = 255;
            }
        }

        balance_chart_colors(&mut data, &weight, &chart);
        dilate_texture(&mut data, width, height, 4);
        feather_low_confidence_regions(&mut data, &weight, width, height, 2);
        repair_low_visibility_texture_regions(
            &mut data,
            &weight,
            &visibility,
            &chart,
            width,
            height,
            2,
        );
        feather_chart_seams(&mut data, &weight, &chart, width, height, 2);
        let diagnostics = texture_diagnostics(&data, &weight, &visibility, &chart, width, height);

        GeneratedTexture {
            image: TextureImage {
                width,
                height,
                data_rgba8: data,
            },
            coverage_ratio,
            mean_visibility,
            low_visibility_ratio,
            seam_color_delta: diagnostics.seam_color_delta,
            chart_exposure_variance: diagnostics.chart_exposure_variance,
            chart_coverage_ratio: diagnostics.chart_coverage_ratio,
            confidence_map_luma8,
            visibility_map_luma8,
            chart_stats: diagnostics.chart_stats,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct DenseTsdfSupportVoxel {
    weighted_tsdf_sum: f32,
    weight_sum: f32,
    confidence_sum: f32,
    supporting_view_sum: f32,
    variance_sum: f32,
}

#[derive(Debug, Clone)]
struct DenseTsdfSupportGrid {
    resolution: usize,
    min: [f32; 3],
    extent: [f32; 3],
    voxels: Vec<DenseTsdfSupportVoxel>,
}

impl DenseTsdfSupportGrid {
    fn from_sfm(
        sfm_result: &SfmResult,
        resolution: usize,
        min: [f32; 3],
        max: [f32; 3],
    ) -> Option<Self> {
        if sfm_result.dense_points.is_empty() || resolution < 2 {
            return None;
        }

        let extent = [
            (max[0] - min[0]).max(1e-3),
            (max[1] - min[1]).max(1e-3),
            (max[2] - min[2]).max(1e-3),
        ];
        let max_extent = extent[0].max(extent[1]).max(extent[2]);
        let cell_width = max_extent / resolution as f32;
        let mut grid = Self {
            resolution,
            min,
            extent,
            voxels: vec![DenseTsdfSupportVoxel::default(); resolution * resolution * resolution],
        };

        for point in &sfm_result.dense_points {
            grid.splat_dense_point(point, cell_width);
        }

        Some(grid)
    }

    fn splat_dense_point(&mut self, point: &DensePoint, cell_width: f32) {
        let normal = normalize3(point.normal_hint);
        let truncation = (0.025 + point.depth_variance * 0.20).clamp(0.018, 0.09);
        let influence_radius = (truncation * 2.1).max(cell_width * 1.65).max(0.035);
        let min_index = self.point_to_index([
            point.position[0] - influence_radius,
            point.position[1] - influence_radius,
            point.position[2] - influence_radius,
        ]);
        let max_index = self.point_to_index([
            point.position[0] + influence_radius,
            point.position[1] + influence_radius,
            point.position[2] + influence_radius,
        ]);

        for z in min_index[2]..=max_index[2] {
            for y in min_index[1]..=max_index[1] {
                for x in min_index[0]..=max_index[0] {
                    let center = self.voxel_center(x, y, z);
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

                    let tangent_weight = (-(tangent_distance_sq)
                        / (2.0 * influence_radius * influence_radius))
                        .exp();
                    let variance_weight = (1.0 - point.depth_variance / 0.30).clamp(0.2, 1.0);
                    let weight = point.confidence * tangent_weight * variance_weight;
                    if weight <= 1e-5 {
                        continue;
                    }

                    let index = field_index(self.resolution, x, y, z);
                    let voxel = &mut self.voxels[index];
                    voxel.weighted_tsdf_sum +=
                        (signed_distance / truncation).clamp(-1.0, 1.0) * weight;
                    voxel.weight_sum += weight;
                    voxel.confidence_sum += point.confidence * weight;
                    voxel.supporting_view_sum += point.supporting_views as f32 * weight;
                    voxel.variance_sum += point.depth_variance * weight;
                }
            }
        }
    }

    fn sample_surface_support(&self, position: [f32; 3]) -> f32 {
        if !self.contains(position) {
            return 0.0;
        }

        let index = self.point_to_index(position);
        let voxel = self.voxel(index[0], index[1], index[2]);
        if voxel.weight_sum <= 1e-6 {
            return 0.0;
        }

        let tsdf = (voxel.weighted_tsdf_sum / voxel.weight_sum).clamp(-1.0, 1.0);
        let near_surface = (1.0 - tsdf.abs()).clamp(0.0, 1.0).powf(1.4);
        let confidence = (voxel.confidence_sum / voxel.weight_sum).clamp(0.0, 1.0);
        let supporting_views = (voxel.supporting_view_sum / voxel.weight_sum / 4.0).clamp(0.0, 1.0);
        let variance = voxel.variance_sum / voxel.weight_sum;
        let variance_weight = (1.0 - variance / 0.30).clamp(0.25, 1.0);
        near_surface * confidence * (0.65 + supporting_views * 0.35) * variance_weight
    }

    fn collect_tsdf_cube(
        &self,
        x: usize,
        y: usize,
        z: usize,
    ) -> ([[f32; 3]; 8], [f32; 8], [f32; 8]) {
        let positions = [
            self.voxel_center(x, y, z),
            self.voxel_center(x + 1, y, z),
            self.voxel_center(x + 1, y + 1, z),
            self.voxel_center(x, y + 1, z),
            self.voxel_center(x, y, z + 1),
            self.voxel_center(x + 1, y, z + 1),
            self.voxel_center(x + 1, y + 1, z + 1),
            self.voxel_center(x, y + 1, z + 1),
        ];
        let samples = [
            self.voxel_tsdf_and_weight(x, y, z),
            self.voxel_tsdf_and_weight(x + 1, y, z),
            self.voxel_tsdf_and_weight(x + 1, y + 1, z),
            self.voxel_tsdf_and_weight(x, y + 1, z),
            self.voxel_tsdf_and_weight(x, y, z + 1),
            self.voxel_tsdf_and_weight(x + 1, y, z + 1),
            self.voxel_tsdf_and_weight(x + 1, y + 1, z + 1),
            self.voxel_tsdf_and_weight(x, y + 1, z + 1),
        ];
        (
            positions,
            [
                samples[0].0,
                samples[1].0,
                samples[2].0,
                samples[3].0,
                samples[4].0,
                samples[5].0,
                samples[6].0,
                samples[7].0,
            ],
            [
                samples[0].1,
                samples[1].1,
                samples[2].1,
                samples[3].1,
                samples[4].1,
                samples[5].1,
                samples[6].1,
                samples[7].1,
            ],
        )
    }

    fn cube_continuity_score(&self, x: usize, y: usize, z: usize) -> f32 {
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
                        || nx >= self.resolution as i32 - 1
                        || ny >= self.resolution as i32 - 1
                        || nz >= self.resolution as i32 - 1
                    {
                        continue;
                    }

                    let (_, values, weights) =
                        self.collect_tsdf_cube(nx as usize, ny as usize, nz as usize);
                    if weights.iter().filter(|weight| **weight > 1e-5).count() < 4 {
                        continue;
                    }
                    if values.iter().all(|value| *value < 0.0)
                        || values.iter().all(|value| *value >= 0.0)
                    {
                        continue;
                    }

                    let average_weight = weights.iter().sum::<f32>() / weights.len() as f32;
                    let min_abs_tsdf = values
                        .iter()
                        .map(|value| value.abs())
                        .fold(f32::INFINITY, f32::min);
                    let distance = ((ox * ox + oy * oy + oz * oz) as f32).sqrt().max(1.0);
                    continuity_sum +=
                        average_weight * (1.0 - min_abs_tsdf).clamp(0.0, 1.0) / distance;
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

    fn voxel_tsdf_and_weight(&self, x: usize, y: usize, z: usize) -> (f32, f32) {
        let voxel = self.voxel(x, y, z);
        if voxel.weight_sum <= 1e-6 {
            (1.0, 0.0)
        } else {
            (
                (voxel.weighted_tsdf_sum / voxel.weight_sum).clamp(-1.0, 1.0),
                voxel.weight_sum,
            )
        }
    }

    fn contains(&self, position: [f32; 3]) -> bool {
        position[0] >= self.min[0]
            && position[1] >= self.min[1]
            && position[2] >= self.min[2]
            && position[0] <= self.min[0] + self.extent[0]
            && position[1] <= self.min[1] + self.extent[1]
            && position[2] <= self.min[2] + self.extent[2]
    }

    fn point_to_index(&self, point: [f32; 3]) -> [usize; 3] {
        [
            axis_to_grid_index(point[0], self.resolution, self.min[0], self.extent[0]),
            axis_to_grid_index(point[1], self.resolution, self.min[1], self.extent[1]),
            axis_to_grid_index(point[2], self.resolution, self.min[2], self.extent[2]),
        ]
    }

    fn voxel_center(&self, x: usize, y: usize, z: usize) -> [f32; 3] {
        [
            self.min[0] + (x as f32 + 0.5) / self.resolution as f32 * self.extent[0],
            self.min[1] + (y as f32 + 0.5) / self.resolution as f32 * self.extent[1],
            self.min[2] + (z as f32 + 0.5) / self.resolution as f32 * self.extent[2],
        ]
    }

    fn voxel(&self, x: usize, y: usize, z: usize) -> DenseTsdfSupportVoxel {
        self.voxels[field_index(self.resolution, x, y, z)]
    }
}

fn sample_density(
    position: [f32; 3],
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
) -> f32 {
    let mut density = 0.0;
    for point in &sfm_result.sparse_points {
        let px = point.position[0];
        let py = point.position[1];
        let pz = point.position[2];
        let dx = position[0] - px;
        let dy = position[1] - py;
        let dz = position[2] - pz;
        let radial = normalize3([dx, dy, dz]);
        let view_alignment = dot3(radial, point.view_direction).abs().clamp(0.0, 1.0);
        let anisotropy = 1.0 + view_alignment * 0.45;
        let sigma_xy = 0.04 + point.view_count as f32 * 0.01 + point.depth_tolerance * 0.12;
        let sigma_z = (sigma_xy * (0.75 + (1.0 - view_alignment) * 0.35)).clamp(0.03, 0.18);
        let planar_sq = dx * dx + dy * dy;
        let depth_term = (dz * anisotropy).powi(2);
        let ellipsoid =
            planar_sq / (2.0 * sigma_xy * sigma_xy) + depth_term / (2.0 * sigma_z * sigma_z);
        let direction_bias = 0.82 + (1.0 - view_alignment) * 0.18;
        density += point.confidence * direction_bias * (-ellipsoid).exp();
    }
    for point in &sfm_result.dense_points {
        let dx = position[0] - point.position[0];
        let dy = position[1] - point.position[1];
        let dz = position[2] - point.position[2];
        let radial = normalize3([dx, dy, dz]);
        let normal_alignment = dot3(radial, point.normal_hint).abs().clamp(0.0, 1.0);
        let sigma_xy = (0.03 + point.supporting_views as f32 * 0.006 + point.depth_variance * 0.10)
            .clamp(0.025, 0.14);
        let sigma_z = (sigma_xy * (0.68 + normal_alignment * 0.20)).clamp(0.02, 0.12);
        let planar_sq = dx * dx + dy * dy;
        let depth_term = dz * dz;
        let ellipsoid =
            planar_sq / (2.0 * sigma_xy * sigma_xy) + depth_term / (2.0 * sigma_z * sigma_z);
        let gaussian_response = point.confidence * 0.48 * (-ellipsoid).exp();
        let tsdf_response = dense_tsdf_surface_response(position, point);
        density += gaussian_response + tsdf_response;
    }
    if let Some(grid) = tsdf_grid {
        density += grid.sample_surface_support(position) * 0.28;
    }
    density
}

#[derive(Debug, Clone, Copy, Default)]
struct SurfaceComponentFilterStats {
    min_triangles: usize,
    min_ratio: f32,
    before: ComponentSummary,
    after: ComponentSummary,
}

fn retain_adaptive_surface_components(
    mesh: &mut Mesh,
    sfm_result: &SfmResult,
) -> SurfaceComponentFilterStats {
    let before = mesh.component_summary();
    if before.component_count <= 1 || before.triangle_count == 0 {
        return SurfaceComponentFilterStats {
            min_triangles: 1,
            min_ratio: 0.0,
            before,
            after: before,
        };
    }

    let fragmentation = (before.component_count as f32 / before.triangle_count.max(1) as f32
        * 96.0)
        .clamp(0.0, 1.0);
    let dense_support = (sfm_result.dense_points.len() as f32 / 512.0).clamp(0.0, 1.0);
    let confidence = (sfm_result.dense_depth_coverage * 0.35
        + sfm_result.track_consistency * 0.25
        + sfm_result.pose_stability * 0.20
        + dense_support * 0.20)
        .clamp(0.0, 1.0);
    let min_triangles =
        (6.0 + confidence * 10.0 + fragmentation * 12.0 + dense_support * 4.0).round() as usize;
    let min_triangles = min_triangles
        .min(before.largest_component_triangles.max(1))
        .max(1);
    let min_ratio = (0.055 + confidence * 0.045 + fragmentation * 0.055).clamp(0.05, 0.18);

    mesh.retain_significant_components(min_triangles, min_ratio);
    let after = mesh.component_summary();
    SurfaceComponentFilterStats {
        min_triangles,
        min_ratio,
        before,
        after,
    }
}

#[derive(Debug, Clone, Default)]
struct ComponentBridgeStats {
    appended_triangles: usize,
    accepted_pairs: usize,
    pair_checks: usize,
    candidate_pairs: usize,
    support_rejected: usize,
    geometry_rejected: usize,
    quality_rejected: usize,
    near_boundary_edges_after_bridge: usize,
    accepted_endpoint_positions: Vec<[f32; 3]>,
    hit_budget: bool,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
struct BridgeEndpointFillStats {
    filled_loops: usize,
    appended_triangles: usize,
}

#[derive(Debug, Clone)]
struct BridgeEdgeCandidate {
    component: usize,
    a: usize,
    b: usize,
    midpoint: [f32; 3],
    tangent: [f32; 3],
    normal: [f32; 3],
}

fn bridge_tsdf_supported_component_gaps(
    mesh: &mut Mesh,
    grid: &DenseTsdfSupportGrid,
    sfm_result: &SfmResult,
    density_step: [f32; 3],
) -> ComponentBridgeStats {
    const MAX_BRIDGE_TRIANGLES: usize = 48;
    const MAX_COMPONENT_PAIR_BRIDGES: usize = 1;
    const MAX_CANDIDATES_PER_COMPONENT_PAIR: usize = 4;

    let mut stats = ComponentBridgeStats::default();
    if mesh.vertices.len() < 6 || mesh.indices.len() < 6 || grid.resolution < 2 {
        return stats;
    }

    let component_ids = mesh_triangle_components(mesh);
    let component_count = component_ids
        .iter()
        .copied()
        .max()
        .map(|id| id + 1)
        .unwrap_or(0);
    if component_count <= 1 {
        return stats;
    }

    let component_sizes = component_triangle_sizes(&component_ids, component_count);
    let max_component_size = component_sizes.iter().copied().max().unwrap_or(0);
    if max_component_size == 0 {
        return stats;
    }

    let edges = collect_bridge_edge_candidates(mesh, &component_ids, &component_sizes);
    if edges.len() < 2 {
        return stats;
    }

    let step = density_step[0].max(density_step[1]).max(density_step[2]);
    let max_gap = (step * 2.6).clamp(0.04, 0.18);
    let max_gap_sq = max_gap * max_gap;
    let min_dense_support = if sfm_result.dense_depth_coverage > 0.50 {
        0.030
    } else {
        0.045
    };
    let spatial_bins = bridge_edge_spatial_bins(&edges, max_gap);

    let mut candidates = Vec::new();
    for left_index in 0..edges.len() {
        for right_index in bridge_neighbor_edge_indices(left_index, &edges, &spatial_bins, max_gap)
        {
            stats.pair_checks += 1;
            let left = &edges[left_index];
            let right = &edges[right_index];
            if left.component == right.component {
                continue;
            }

            let pair_key = ordered_pair(left.component, right.component);
            let larger = component_sizes[left.component].max(component_sizes[right.component]);
            let smaller = component_sizes[left.component].min(component_sizes[right.component]);
            if smaller < 2 || larger > max_component_size && smaller < max_component_size / 24 {
                stats.geometry_rejected += 1;
                continue;
            }

            let gap_sq = distance_sq(left.midpoint, right.midpoint);
            if gap_sq > max_gap_sq {
                continue;
            }
            stats.candidate_pairs += 1;

            let gap = gap_sq.sqrt();
            let normal_alignment = dot3(left.normal, right.normal);
            if normal_alignment < 0.35 {
                stats.geometry_rejected += 1;
                continue;
            }

            let tangent_alignment = dot3(left.tangent, right.tangent).abs();
            if tangent_alignment < 0.30 {
                stats.geometry_rejected += 1;
                continue;
            }

            let support = bridge_support_score(left, right, grid);
            if support < min_dense_support {
                stats.support_rejected += 1;
                continue;
            }

            let score = support * (0.45 + normal_alignment * 0.35 + tangent_alignment * 0.20)
                / (1.0 + gap / max_gap);
            push_ranked_bridge_candidate(
                &mut candidates,
                (score, pair_key, left_index, right_index),
                MAX_CANDIDATES_PER_COMPONENT_PAIR,
            );
        }
    }

    candidates.sort_by(|lhs, rhs| {
        rhs.0
            .total_cmp(&lhs.0)
            .then(lhs.2.cmp(&rhs.2))
            .then(lhs.3.cmp(&rhs.3))
    });
    let mut accepted_component_pairs = HashMap::<(usize, usize), usize>::new();
    let mut used_edges = HashSet::<usize>::new();

    for (_, pair_key, left_index, right_index) in candidates {
        if stats.appended_triangles + 2 > MAX_BRIDGE_TRIANGLES {
            stats.hit_budget = true;
            break;
        }
        if used_edges.contains(&left_index) || used_edges.contains(&right_index) {
            continue;
        }
        let pair_count = accepted_component_pairs.entry(pair_key).or_insert(0);
        if *pair_count >= MAX_COMPONENT_PAIR_BRIDGES {
            continue;
        }

        let left = &edges[left_index];
        let right = &edges[right_index];
        stats
            .accepted_endpoint_positions
            .extend(bridge_endpoint_positions(mesh, left, right));
        append_bridge_quad(mesh, left, right, sfm_result, Some(grid), density_step);
        used_edges.insert(left_index);
        used_edges.insert(right_index);
        *pair_count += 1;
        stats.accepted_pairs += 1;
        stats.appended_triangles += 2;
    }

    if stats.appended_triangles > 0 {
        mesh.weld_vertices(1e-5);
        mesh.recompute_normals();
        stats.near_boundary_edges_after_bridge = bridge_boundary_edges_near_endpoints(mesh, &stats);
    }

    stats
}

fn bridge_endpoint_positions(
    mesh: &Mesh,
    left: &BridgeEdgeCandidate,
    right: &BridgeEdgeCandidate,
) -> [[f32; 3]; 4] {
    [
        mesh.vertices[left.a].position,
        mesh.vertices[left.b].position,
        mesh.vertices[right.a].position,
        mesh.vertices[right.b].position,
    ]
}

fn bridge_boundary_edges_near_endpoints(mesh: &Mesh, stats: &ComponentBridgeStats) -> usize {
    if mesh.vertices.is_empty()
        || mesh.indices.is_empty()
        || stats.accepted_endpoint_positions.is_empty()
    {
        return 0;
    }

    let radius_sq = bridge_endpoint_probe_radius_sq(&stats.accepted_endpoint_positions);
    mesh_boundary_edges(mesh)
        .into_iter()
        .filter(|&(a, b)| {
            let midpoint = midpoint3(mesh.vertices[a].position, mesh.vertices[b].position);
            stats
                .accepted_endpoint_positions
                .iter()
                .any(|endpoint| distance_sq(midpoint, *endpoint) <= radius_sq)
        })
        .count()
}

fn bridge_endpoint_probe_radius_sq(endpoints: &[[f32; 3]]) -> f32 {
    let mut nearest_sum = 0.0_f32;
    let mut nearest_count = 0usize;
    for (index, endpoint) in endpoints.iter().enumerate() {
        let nearest = endpoints
            .iter()
            .enumerate()
            .filter_map(|(other_index, other)| {
                (index != other_index).then_some(distance_sq(*endpoint, *other))
            })
            .min_by(|lhs, rhs| lhs.total_cmp(rhs));
        if let Some(nearest) = nearest {
            nearest_sum += nearest.sqrt();
            nearest_count += 1;
        }
    }

    let mean_nearest = if nearest_count > 0 {
        nearest_sum / nearest_count as f32
    } else {
        0.04
    };
    let radius = (mean_nearest * 1.75).clamp(0.025, 0.14);
    radius * radius
}

fn bridge_boundary_pressure_score(near_boundary_edges: usize, endpoint_count: usize) -> f32 {
    if endpoint_count == 0 {
        return 0.0;
    }
    (near_boundary_edges as f32 / (endpoint_count as f32 * 2.0)).clamp(0.0, 1.0)
}

fn midpoint3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        (a[0] + b[0]) * 0.5,
        (a[1] + b[1]) * 0.5,
        (a[2] + b[2]) * 0.5,
    ]
}

fn mesh_boundary_edges(mesh: &Mesh) -> Vec<(usize, usize)> {
    let mut edge_counts = HashMap::<(usize, usize), usize>::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let corners = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        for edge in [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[0]),
        ] {
            *edge_counts.entry(ordered_pair(edge.0, edge.1)).or_insert(0) += 1;
        }
    }

    edge_counts
        .into_iter()
        .filter_map(|(edge, count)| (count == 1).then_some(edge))
        .collect()
}

#[cfg(test)]
fn fill_bridge_endpoint_boundary_loops(
    mesh: &mut Mesh,
    stats: &ComponentBridgeStats,
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
    step: [f32; 3],
    max_perimeter: f32,
    max_area: f32,
) -> BridgeEndpointFillStats {
    if stats.accepted_endpoint_positions.is_empty() || mesh.vertices.len() < 3 {
        return BridgeEndpointFillStats::default();
    }

    let loops = collect_mesh_boundary_loops(mesh);
    if loops.is_empty() {
        return BridgeEndpointFillStats::default();
    }

    let radius_sq = bridge_endpoint_probe_radius_sq(&stats.accepted_endpoint_positions);
    let mut filled = BridgeEndpointFillStats::default();
    for loop_vertices in loops {
        if loop_vertices.len() < 3 || loop_vertices.len() > 14 {
            continue;
        }
        let loop_positions = loop_vertices
            .iter()
            .map(|&index| mesh.vertices[index].position)
            .collect::<Vec<_>>();
        if !loop_near_bridge_endpoint(
            &loop_positions,
            &stats.accepted_endpoint_positions,
            radius_sq,
        ) {
            continue;
        }

        let Some(closure) = evaluate_bridge_endpoint_loop(&loop_positions, max_perimeter, max_area)
        else {
            continue;
        };
        let support = tsdf_grid
            .map(|grid| grid.sample_surface_support(closure.centroid))
            .unwrap_or(0.05);
        if support < 0.018 {
            continue;
        }

        let center_index = mesh.vertices.len() as u32;
        mesh.vertices.push(Vertex {
            position: project_bridge_endpoint_fill_center(closure.centroid, sfm_result, tsdf_grid),
            normal: closure.normal,
            uv: mean_loop_uv(mesh, &loop_vertices),
        });
        for i in 0..loop_vertices.len() {
            let a = loop_vertices[i] as u32;
            let b = loop_vertices[(i + 1) % loop_vertices.len()] as u32;
            add_bridge_endpoint_fill_triangle(mesh, a, b, center_index, closure.normal);
            filled.appended_triangles += 1;
        }
        filled.filled_loops += 1;
        if filled.appended_triangles >= 96 {
            break;
        }
    }

    if filled.appended_triangles > 0 {
        mesh.weld_vertices(1e-5);
        project_vertices_to_isosurface(mesh, sfm_result, tsdf_grid, step, 1);
        mesh.recompute_normals();
    }

    filled
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
struct BridgeEndpointLoopClosure {
    centroid: [f32; 3],
    normal: [f32; 3],
}

#[cfg(test)]
fn evaluate_bridge_endpoint_loop(
    positions: &[[f32; 3]],
    max_perimeter: f32,
    max_area: f32,
) -> Option<BridgeEndpointLoopClosure> {
    if positions.len() < 3 {
        return None;
    }

    let centroid = mean_position3(positions);
    let normal = normalize3(polygon_normal3(positions));
    if normal_length_sq(normal) <= 1e-8 {
        return None;
    }

    let mut perimeter = 0.0_f32;
    let mut area = 0.0_f32;
    let mut max_radius = 0.0_f32;
    let mut mean_radius = 0.0_f32;
    for i in 0..positions.len() {
        let current = positions[i];
        let next = positions[(i + 1) % positions.len()];
        perimeter += distance_sq(current, next).sqrt();
        let radius = distance_sq(current, centroid).sqrt();
        max_radius = max_radius.max(radius);
        mean_radius += radius;
        area += dot3(local_triangle_cross(centroid, current, next), normal).abs() * 0.5;
    }
    mean_radius /= positions.len() as f32;
    if perimeter > max_perimeter || area > max_area || area <= 1e-8 {
        return None;
    }
    if mean_radius <= 1e-6 || max_radius / mean_radius > 2.65 {
        return None;
    }

    Some(BridgeEndpointLoopClosure { centroid, normal })
}

#[cfg(test)]
fn collect_mesh_boundary_loops(mesh: &Mesh) -> Vec<Vec<usize>> {
    let mut directed_edges = HashMap::<(usize, usize), usize>::new();
    let mut undirected_counts = HashMap::<(usize, usize), usize>::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let corners = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        for edge in [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[0]),
        ] {
            *directed_edges.entry(edge).or_insert(0) += 1;
            *undirected_counts
                .entry(ordered_pair(edge.0, edge.1))
                .or_insert(0) += 1;
        }
    }

    let mut adjacency = HashMap::<usize, Vec<usize>>::new();
    for (&(a, b), &count) in &directed_edges {
        if count > 0
            && undirected_counts
                .get(&ordered_pair(a, b))
                .copied()
                .unwrap_or(0)
                == 1
        {
            adjacency.entry(a).or_default().push(b);
        }
    }

    let mut visited = HashSet::<(usize, usize)>::new();
    let mut loops = Vec::new();
    for (&start, neighbors) in &adjacency {
        for &next in neighbors {
            if visited.contains(&(start, next)) {
                continue;
            }

            let mut loop_vertices = vec![start];
            let mut current = start;
            let mut candidate = next;
            let mut closed = false;
            for _ in 0..adjacency.len().saturating_mul(4).max(8) {
                visited.insert((current, candidate));
                current = candidate;
                if current == start {
                    closed = true;
                    break;
                }
                loop_vertices.push(current);
                let Some(options) = adjacency.get(&current) else {
                    break;
                };
                let Some(option) = options
                    .iter()
                    .copied()
                    .find(|option| !visited.contains(&(current, *option)))
                else {
                    break;
                };
                candidate = option;
            }

            if closed && loop_vertices.len() >= 3 {
                loops.push(loop_vertices);
            }
        }
    }

    loops
}

#[cfg(test)]
fn loop_near_bridge_endpoint(
    loop_positions: &[[f32; 3]],
    endpoints: &[[f32; 3]],
    radius_sq: f32,
) -> bool {
    loop_positions.iter().any(|position| {
        endpoints
            .iter()
            .any(|endpoint| distance_sq(*position, *endpoint) <= radius_sq)
    })
}

#[cfg(test)]
fn project_bridge_endpoint_fill_center(
    centroid: [f32; 3],
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
) -> [f32; 3] {
    if tsdf_grid.is_none() {
        return centroid;
    }
    let (direction, step, weight) = dense_tsdf_projection_hint(centroid, sfm_result);
    [
        centroid[0] - direction[0] * step * weight.clamp(0.0, 0.45),
        centroid[1] - direction[1] * step * weight.clamp(0.0, 0.45),
        centroid[2] - direction[2] * step * weight.clamp(0.0, 0.45),
    ]
}

#[cfg(test)]
fn add_bridge_endpoint_fill_triangle(
    mesh: &mut Mesh,
    a: u32,
    b: u32,
    center: u32,
    normal: [f32; 3],
) {
    let pa = mesh.vertices[a as usize].position;
    let pb = mesh.vertices[b as usize].position;
    let pc = mesh.vertices[center as usize].position;
    let triangle_normal = local_triangle_normal(pa, pb, pc);
    if dot3(triangle_normal, normal) >= 0.0 {
        mesh.indices.extend_from_slice(&[a, b, center]);
    } else {
        mesh.indices.extend_from_slice(&[b, a, center]);
    }
}

#[cfg(test)]
fn mean_loop_uv(mesh: &Mesh, loop_vertices: &[usize]) -> [f32; 2] {
    let mut uv = [0.0_f32; 2];
    for &index in loop_vertices {
        uv[0] += mesh.vertices[index].uv[0];
        uv[1] += mesh.vertices[index].uv[1];
    }
    let inv = 1.0 / loop_vertices.len().max(1) as f32;
    [uv[0] * inv, uv[1] * inv]
}

#[cfg(test)]
fn mean_position3(positions: &[[f32; 3]]) -> [f32; 3] {
    let mut mean = [0.0_f32; 3];
    for position in positions {
        mean[0] += position[0];
        mean[1] += position[1];
        mean[2] += position[2];
    }
    let inv = 1.0 / positions.len().max(1) as f32;
    [mean[0] * inv, mean[1] * inv, mean[2] * inv]
}

#[cfg(test)]
fn polygon_normal3(positions: &[[f32; 3]]) -> [f32; 3] {
    let mut normal = [0.0_f32; 3];
    for i in 0..positions.len() {
        let current = positions[i];
        let next = positions[(i + 1) % positions.len()];
        normal[0] += (current[1] - next[1]) * (current[2] + next[2]);
        normal[1] += (current[2] - next[2]) * (current[0] + next[0]);
        normal[2] += (current[0] - next[0]) * (current[1] + next[1]);
    }
    normal
}

#[cfg(test)]
fn local_triangle_cross(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ]
}

fn push_ranked_bridge_candidate(
    candidates: &mut Vec<(f32, (usize, usize), usize, usize)>,
    candidate: (f32, (usize, usize), usize, usize),
    max_per_component_pair: usize,
) {
    let max_per_component_pair = max_per_component_pair.max(1);
    candidates.push(candidate);

    let pair_key = candidate.1;
    let mut pair_indices = candidates
        .iter()
        .enumerate()
        .filter_map(|(index, existing)| (existing.1 == pair_key).then_some(index))
        .collect::<Vec<_>>();
    if pair_indices.len() <= max_per_component_pair {
        return;
    }

    pair_indices.sort_by(|lhs, rhs| {
        candidates[*lhs]
            .0
            .total_cmp(&candidates[*rhs].0)
            .then(candidates[*rhs].2.cmp(&candidates[*lhs].2))
            .then(candidates[*rhs].3.cmp(&candidates[*lhs].3))
    });
    if let Some(remove_index) = pair_indices.first().copied() {
        candidates.swap_remove(remove_index);
    }
}

fn bridge_edge_spatial_bins(
    edges: &[BridgeEdgeCandidate],
    bucket_size: f32,
) -> HashMap<(i32, i32, i32), Vec<usize>> {
    let mut bins = HashMap::<(i32, i32, i32), Vec<usize>>::new();
    let bucket_size = bucket_size.max(1e-4);
    for (index, edge) in edges.iter().enumerate() {
        bins.entry(bridge_edge_bucket(edge.midpoint, bucket_size))
            .or_default()
            .push(index);
    }
    bins
}

fn bridge_neighbor_edge_indices(
    left_index: usize,
    edges: &[BridgeEdgeCandidate],
    bins: &HashMap<(i32, i32, i32), Vec<usize>>,
    bucket_size: f32,
) -> Vec<usize> {
    let bucket_size = bucket_size.max(1e-4);
    let (bx, by, bz) = bridge_edge_bucket(edges[left_index].midpoint, bucket_size);
    let mut indices = Vec::new();
    for oz in -1..=1 {
        for oy in -1..=1 {
            for ox in -1..=1 {
                if let Some(bucket_indices) = bins.get(&(bx + ox, by + oy, bz + oz)) {
                    indices.extend(
                        bucket_indices
                            .iter()
                            .copied()
                            .filter(|right_index| *right_index > left_index),
                    );
                }
            }
        }
    }
    indices
}

fn bridge_edge_bucket(position: [f32; 3], bucket_size: f32) -> (i32, i32, i32) {
    (
        (position[0] / bucket_size).floor() as i32,
        (position[1] / bucket_size).floor() as i32,
        (position[2] / bucket_size).floor() as i32,
    )
}

fn collect_bridge_edge_candidates(
    mesh: &Mesh,
    component_ids: &[usize],
    component_sizes: &[usize],
) -> Vec<BridgeEdgeCandidate> {
    let mut edge_counts = HashMap::<(usize, usize), usize>::new();
    let mut edge_components = HashMap::<(usize, usize), usize>::new();
    let mut vertex_normals = vec![[0.0_f32; 3]; mesh.vertices.len()];

    for (triangle_index, triangle) in mesh.indices.chunks_exact(3).enumerate() {
        let component = component_ids[triangle_index];
        let corners = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        let normal = local_triangle_normal(
            mesh.vertices[corners[0]].position,
            mesh.vertices[corners[1]].position,
            mesh.vertices[corners[2]].position,
        );
        for &corner in &corners {
            vertex_normals[corner][0] += normal[0];
            vertex_normals[corner][1] += normal[1];
            vertex_normals[corner][2] += normal[2];
        }
        for edge in [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[0]),
        ] {
            let key = ordered_pair(edge.0, edge.1);
            *edge_counts.entry(key).or_insert(0) += 1;
            edge_components.entry(key).or_insert(component);
        }
    }

    let max_component_size = component_sizes.iter().copied().max().unwrap_or(0);
    let min_component_size = (max_component_size / 96).clamp(1, 8);
    edge_counts
        .into_iter()
        .filter_map(|(edge, count)| {
            if count != 1 {
                return None;
            }
            let component = *edge_components.get(&edge)?;
            if component_sizes.get(component).copied().unwrap_or(0) < min_component_size {
                return None;
            }

            let a_pos = mesh.vertices.get(edge.0)?.position;
            let b_pos = mesh.vertices.get(edge.1)?.position;
            let midpoint = [
                (a_pos[0] + b_pos[0]) * 0.5,
                (a_pos[1] + b_pos[1]) * 0.5,
                (a_pos[2] + b_pos[2]) * 0.5,
            ];
            let tangent = normalize3([
                b_pos[0] - a_pos[0],
                b_pos[1] - a_pos[1],
                b_pos[2] - a_pos[2],
            ]);
            let normal = normalize3([
                vertex_normals[edge.0][0] + vertex_normals[edge.1][0],
                vertex_normals[edge.0][1] + vertex_normals[edge.1][1],
                vertex_normals[edge.0][2] + vertex_normals[edge.1][2],
            ]);

            Some(BridgeEdgeCandidate {
                component,
                a: edge.0,
                b: edge.1,
                midpoint,
                tangent,
                normal,
            })
        })
        .collect()
}

fn bridge_support_score(
    left: &BridgeEdgeCandidate,
    right: &BridgeEdgeCandidate,
    grid: &DenseTsdfSupportGrid,
) -> f32 {
    let samples = [
        left.midpoint,
        [
            left.midpoint[0] * 0.66 + right.midpoint[0] * 0.34,
            left.midpoint[1] * 0.66 + right.midpoint[1] * 0.34,
            left.midpoint[2] * 0.66 + right.midpoint[2] * 0.34,
        ],
        [
            left.midpoint[0] * 0.34 + right.midpoint[0] * 0.66,
            left.midpoint[1] * 0.34 + right.midpoint[1] * 0.66,
            left.midpoint[2] * 0.34 + right.midpoint[2] * 0.66,
        ],
        right.midpoint,
    ];
    let mut support_sum = 0.0_f32;
    let mut supported_samples = 0usize;
    for sample in samples {
        let support = grid.sample_surface_support(sample);
        if support > 0.012 {
            supported_samples += 1;
        }
        support_sum += support;
    }

    if supported_samples < 2 {
        0.0
    } else {
        support_sum / samples.len() as f32
    }
}

fn append_bridge_quad(
    mesh: &mut Mesh,
    left: &BridgeEdgeCandidate,
    right: &BridgeEdgeCandidate,
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
    step: [f32; 3],
) {
    let la = mesh.vertices[left.a].position;
    let lb = mesh.vertices[left.b].position;
    let ra = mesh.vertices[right.a].position;
    let rb = mesh.vertices[right.b].position;

    let same_direction_cost = distance_sq(la, ra) + distance_sq(lb, rb);
    let flipped_direction_cost = distance_sq(la, rb) + distance_sq(lb, ra);
    if same_direction_cost <= flipped_direction_cost {
        add_oriented_triangle(
            &mut mesh.vertices,
            &mut mesh.indices,
            [la, lb, ra],
            sfm_result,
            tsdf_grid,
            step,
        );
        add_oriented_triangle(
            &mut mesh.vertices,
            &mut mesh.indices,
            [lb, rb, ra],
            sfm_result,
            tsdf_grid,
            step,
        );
    } else {
        add_oriented_triangle(
            &mut mesh.vertices,
            &mut mesh.indices,
            [la, lb, rb],
            sfm_result,
            tsdf_grid,
            step,
        );
        add_oriented_triangle(
            &mut mesh.vertices,
            &mut mesh.indices,
            [la, rb, ra],
            sfm_result,
            tsdf_grid,
            step,
        );
    }
}

#[cfg(test)]
fn bridge_quad_quality(
    left: &BridgeEdgeCandidate,
    right: &BridgeEdgeCandidate,
    mesh: &Mesh,
) -> f32 {
    let Some(la) = mesh.vertices.get(left.a).map(|vertex| vertex.position) else {
        return 0.0;
    };
    let Some(lb) = mesh.vertices.get(left.b).map(|vertex| vertex.position) else {
        return 0.0;
    };
    let Some(ra) = mesh.vertices.get(right.a).map(|vertex| vertex.position) else {
        return 0.0;
    };
    let Some(rb) = mesh.vertices.get(right.b).map(|vertex| vertex.position) else {
        return 0.0;
    };

    let same_direction_cost = distance_sq(la, ra) + distance_sq(lb, rb);
    let flipped_direction_cost = distance_sq(la, rb) + distance_sq(lb, ra);
    let triangles = if same_direction_cost <= flipped_direction_cost {
        [[la, lb, ra], [lb, rb, ra]]
    } else {
        [[la, lb, rb], [la, rb, ra]]
    };

    let first_normal = local_triangle_normal(triangles[0][0], triangles[0][1], triangles[0][2]);
    let second_normal = local_triangle_normal(triangles[1][0], triangles[1][1], triangles[1][2]);
    let normal_coherence = dot3(first_normal, second_normal).abs().clamp(0.0, 1.0);
    let left_normal_fit = dot3(first_normal, left.normal).abs().clamp(0.0, 1.0);
    let right_normal_fit = dot3(second_normal, right.normal).abs().clamp(0.0, 1.0);
    let shape_quality = triangles
        .iter()
        .map(|triangle| triangle_shape_quality(triangle[0], triangle[1], triangle[2]))
        .fold(1.0_f32, f32::min);

    (shape_quality * 0.55 + normal_coherence * 0.25 + left_normal_fit.min(right_normal_fit) * 0.20)
        .clamp(0.0, 1.0)
}

#[cfg(test)]
fn triangle_shape_quality(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let ab = distance_sq(a, b).sqrt();
    let bc = distance_sq(b, c).sqrt();
    let ca = distance_sq(c, a).sqrt();
    let longest = ab.max(bc).max(ca);
    if longest <= 1e-6 {
        return 0.0;
    }
    let area_twice = cross_length3(
        [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
        [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
    );
    (area_twice / (longest * longest)).clamp(0.0, 1.0)
}

fn mesh_triangle_components(mesh: &Mesh) -> Vec<usize> {
    let triangle_count = mesh.indices.len() / 3;
    if triangle_count == 0 {
        return Vec::new();
    }

    let mut vertex_to_triangles = vec![Vec::<usize>::new(); mesh.vertices.len()];
    for (triangle_index, triangle) in mesh.indices.chunks_exact(3).enumerate() {
        for &vertex in triangle {
            if let Some(list) = vertex_to_triangles.get_mut(vertex as usize) {
                list.push(triangle_index);
            }
        }
    }

    let mut components = vec![usize::MAX; triangle_count];
    let mut next_component = 0usize;
    for start in 0..triangle_count {
        if components[start] != usize::MAX {
            continue;
        }

        let mut queue = VecDeque::from([start]);
        components[start] = next_component;
        while let Some(triangle_index) = queue.pop_front() {
            for &vertex in &mesh.indices[triangle_index * 3..triangle_index * 3 + 3] {
                if let Some(neighbors) = vertex_to_triangles.get(vertex as usize) {
                    for &neighbor in neighbors {
                        if components[neighbor] == usize::MAX {
                            components[neighbor] = next_component;
                            queue.push_back(neighbor);
                        }
                    }
                }
            }
        }
        next_component += 1;
    }

    components
}

fn component_triangle_sizes(component_ids: &[usize], component_count: usize) -> Vec<usize> {
    let mut sizes = vec![0usize; component_count];
    for &component in component_ids {
        if let Some(size) = sizes.get_mut(component) {
            *size += 1;
        }
    }
    sizes
}

fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

fn append_tsdf_zero_crossing_surface(
    mesh: &mut Mesh,
    grid: &DenseTsdfSupportGrid,
    sfm_result: &SfmResult,
    density_step: [f32; 3],
) -> TsdfAppendStats {
    const MAX_TSDF_TRIANGLES: usize = 420;
    const MAX_TSDF_CANDIDATE_CUBES: usize = 256;
    let mut stats = TsdfAppendStats::default();
    if grid.resolution < 2 {
        return stats;
    }

    let overlap_filter = TsdfOverlapFilter::from_mesh(mesh, density_step);
    let mut candidates = Vec::new();
    for z in 0..grid.resolution - 1 {
        for y in 0..grid.resolution - 1 {
            for x in 0..grid.resolution - 1 {
                let (positions, values, weights) = grid.collect_tsdf_cube(x, y, z);
                if weights.iter().filter(|weight| **weight > 1e-5).count() < 4 {
                    continue;
                }
                if values.iter().all(|value| *value < 0.0)
                    || values.iter().all(|value| *value >= 0.0)
                {
                    continue;
                }

                let average_weight = weights.iter().sum::<f32>() / weights.len() as f32;
                let min_abs_tsdf = values
                    .iter()
                    .map(|value| value.abs())
                    .fold(f32::INFINITY, f32::min);
                if average_weight < 0.42 || min_abs_tsdf > 0.55 {
                    continue;
                }

                let continuity = grid.cube_continuity_score(x, y, z);
                if continuity < 0.08 && average_weight < 0.65 {
                    continue;
                }

                let score = average_weight
                    * (1.0 - min_abs_tsdf).clamp(0.0, 1.0)
                    * (0.72 + continuity * 0.38);
                candidates.push((score, positions, values, weights));
            }
        }
    }

    stats.total_candidate_cubes = candidates.len();
    candidates.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0));
    candidates.truncate(MAX_TSDF_CANDIDATE_CUBES);
    stats.candidate_cubes = candidates.len();

    for (_, positions, values, weights) in candidates {
        for tetra in TETRAHEDRA {
            let tet_positions = [
                positions[tetra[0]],
                positions[tetra[1]],
                positions[tetra[2]],
                positions[tetra[3]],
            ];
            let tet_values = [
                values[tetra[0]],
                values[tetra[1]],
                values[tetra[2]],
                values[tetra[3]],
            ];
            let tet_weights = [
                weights[tetra[0]],
                weights[tetra[1]],
                weights[tetra[2]],
                weights[tetra[3]],
            ];
            if tet_weights.iter().filter(|weight| **weight > 1e-5).count() < 3 {
                continue;
            }
            for triangle in tetrahedron_triangles(tet_positions, tet_values, 0.0) {
                if stats.appended_triangles >= MAX_TSDF_TRIANGLES {
                    stats.hit_budget = true;
                    return stats;
                }
                if overlap_filter.overlaps(triangle) {
                    stats.overlap_skipped += 1;
                    continue;
                }
                add_oriented_triangle(
                    &mut mesh.vertices,
                    &mut mesh.indices,
                    triangle,
                    sfm_result,
                    Some(grid),
                    density_step,
                );
                stats.appended_triangles += 1;
            }
        }
    }

    stats
}

#[derive(Debug, Clone, Copy, Default)]
struct TsdfAppendStats {
    appended_triangles: usize,
    overlap_skipped: usize,
    candidate_cubes: usize,
    total_candidate_cubes: usize,
    hit_budget: bool,
}

#[derive(Debug, Clone)]
struct TsdfOverlapFilter {
    entries: Vec<TsdfSurfaceEntry>,
    surface_vertices: Vec<[f32; 3]>,
    distance_threshold_sq: f32,
    vertex_distance_threshold_sq: f32,
    normal_threshold: f32,
}

#[derive(Debug, Clone, Copy)]
struct TsdfSurfaceEntry {
    centroid: [f32; 3],
    normal: [f32; 3],
}

impl TsdfOverlapFilter {
    fn from_mesh(mesh: &Mesh, density_step: [f32; 3]) -> Self {
        let entries = mesh
            .indices
            .chunks_exact(3)
            .filter_map(|triangle| {
                let a = mesh.vertices.get(triangle[0] as usize)?.position;
                let b = mesh.vertices.get(triangle[1] as usize)?.position;
                let c = mesh.vertices.get(triangle[2] as usize)?.position;
                let normal = local_triangle_normal(a, b, c);
                if normal_length_sq(normal) <= 1e-8 {
                    return None;
                }
                Some(TsdfSurfaceEntry {
                    centroid: triangle_centroid([a, b, c]),
                    normal,
                })
            })
            .collect();
        let radius = density_step[0].max(density_step[1]).max(density_step[2]) * 0.78;
        let vertex_radius = density_step[0].max(density_step[1]).max(density_step[2]) * 1.25;
        Self {
            entries,
            surface_vertices: mesh.vertices.iter().map(|vertex| vertex.position).collect(),
            distance_threshold_sq: radius * radius,
            vertex_distance_threshold_sq: vertex_radius * vertex_radius,
            normal_threshold: 0.72,
        }
    }

    fn overlaps(&self, triangle: [[f32; 3]; 3]) -> bool {
        if self.entries.is_empty() {
            return false;
        }

        let centroid = triangle_centroid(triangle);
        let normal = local_triangle_normal(triangle[0], triangle[1], triangle[2]);
        if normal_length_sq(normal) <= 1e-8 {
            return true;
        }

        let centroid_overlap = self.entries.iter().any(|entry| {
            distance_sq(entry.centroid, centroid) <= self.distance_threshold_sq
                && dot3(entry.normal, normal).abs() >= self.normal_threshold
        });
        if centroid_overlap {
            return true;
        }

        let has_parallel_neighbor = self.entries.iter().any(|entry| {
            distance_sq(entry.centroid, centroid) <= self.vertex_distance_threshold_sq * 4.0
                && dot3(entry.normal, normal).abs() >= self.normal_threshold
        });
        if !has_parallel_neighbor {
            return false;
        }

        let near_existing_vertices = triangle
            .iter()
            .filter(|corner| {
                self.surface_vertices.iter().any(|vertex| {
                    distance_sq(**corner, *vertex) <= self.vertex_distance_threshold_sq
                })
            })
            .count();
        near_existing_vertices >= 3
    }
}

fn dense_tsdf_surface_response(position: [f32; 3], point: &DensePoint) -> f32 {
    let normal = normalize3(point.normal_hint);
    let delta = [
        position[0] - point.position[0],
        position[1] - point.position[1],
        position[2] - point.position[2],
    ];
    let signed_distance = dot3(delta, normal);
    let tangent = [
        delta[0] - normal[0] * signed_distance,
        delta[1] - normal[1] * signed_distance,
        delta[2] - normal[2] * signed_distance,
    ];
    let tangent_sq = tangent[0] * tangent[0] + tangent[1] * tangent[1] + tangent[2] * tangent[2];
    let truncation = (0.025 + point.depth_variance * 0.20).clamp(0.018, 0.09);
    let tangent_sigma =
        (0.045 + point.supporting_views as f32 * 0.007 + point.depth_variance * 0.16)
            .clamp(0.035, 0.16);
    let signed_band =
        (-(signed_distance * signed_distance) / (2.0 * truncation * truncation)).exp();
    let tangent_band = (-(tangent_sq) / (2.0 * tangent_sigma * tangent_sigma)).exp();
    let support_gain = (0.65 + (point.supporting_views as f32 / 4.0).clamp(0.0, 0.35))
        * (1.0 - point.depth_variance / 0.30).clamp(0.35, 1.0);
    point.confidence * 0.42 * support_gain * signed_band * tangent_band
}

fn project_vertices_to_isosurface(
    mesh: &mut Mesh,
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
    step: [f32; 3],
    iterations: usize,
) {
    if mesh.vertices.is_empty() || iterations == 0 {
        return;
    }

    let probe = [
        (step[0] * 0.45).clamp(0.005, 0.05),
        (step[1] * 0.45).clamp(0.005, 0.05),
        (step[2] * 0.45).clamp(0.005, 0.05),
    ];

    for _ in 0..iterations {
        mesh.recompute_normals();
        let curvature = local_curvature_hint(mesh);
        let thickness = local_thickness_hint(mesh);
        for (index, vertex) in mesh.vertices.iter_mut().enumerate() {
            let position = vertex.position;
            let density = sample_density(position, sfm_result, tsdf_grid);
            let gradient = density_gradient(position, probe, sfm_result, tsdf_grid);
            let grad_len_sq =
                gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2];
            if grad_len_sq <= 1e-8 {
                continue;
            }

            let delta = (density - ISO_LEVEL).clamp(-0.25, 0.25);
            let gradient_normal = normalize3(gradient);
            let surface_normal = normalize3(vertex.normal);
            let (tsdf_direction, tsdf_step, tsdf_weight) =
                dense_tsdf_projection_hint(position, sfm_result);
            let curvature_weight = (1.0 - curvature[index] * 0.75).clamp(0.18, 1.0);
            let thickness_weight = (0.18 + thickness[index] * 0.82).clamp(0.18, 1.0);
            let normal_alignment = dot3(surface_normal, gradient_normal).abs().clamp(0.0, 1.0);
            let direction_mix = (0.35 + normal_alignment * 0.65).clamp(0.35, 1.0);
            let blended_direction = normalize3([
                gradient_normal[0] * direction_mix
                    + surface_normal[0] * (1.0 - direction_mix)
                    + tsdf_direction[0] * tsdf_weight,
                gradient_normal[1] * direction_mix
                    + surface_normal[1] * (1.0 - direction_mix)
                    + tsdf_direction[1] * tsdf_weight,
                gradient_normal[2] * direction_mix
                    + surface_normal[2] * (1.0 - direction_mix)
                    + tsdf_direction[2] * tsdf_weight,
            ]);
            let step_scale = (delta * (0.14 + curvature_weight * 0.14 + thickness_weight * 0.10))
                .clamp(-0.055, 0.055);
            let tsdf_blend = (0.35 + tsdf_weight * 0.45).clamp(0.35, 0.80);
            let combined_step = step_scale * (1.0 - tsdf_weight * 0.25) + tsdf_step * tsdf_blend;
            vertex.position[0] -= blended_direction[0] * combined_step;
            vertex.position[1] -= blended_direction[1] * combined_step;
            vertex.position[2] -= blended_direction[2] * combined_step;
        }
    }

    mesh.recompute_normals();
}

fn dense_tsdf_projection_hint(position: [f32; 3], sfm_result: &SfmResult) -> ([f32; 3], f32, f32) {
    if sfm_result.dense_points.is_empty() {
        return ([0.0, 0.0, 0.0], 0.0, 0.0);
    }

    let mut direction = [0.0_f32; 3];
    let mut step = 0.0_f32;
    let mut weight_sum = 0.0_f32;
    for point in &sfm_result.dense_points {
        let normal = normalize3(point.normal_hint);
        let delta = [
            position[0] - point.position[0],
            position[1] - point.position[1],
            position[2] - point.position[2],
        ];
        let signed_distance = dot3(delta, normal);
        let tangent = [
            delta[0] - normal[0] * signed_distance,
            delta[1] - normal[1] * signed_distance,
            delta[2] - normal[2] * signed_distance,
        ];
        let tangent_sq =
            tangent[0] * tangent[0] + tangent[1] * tangent[1] + tangent[2] * tangent[2];
        let tangent_sigma =
            (0.05 + point.supporting_views as f32 * 0.008 + point.depth_variance * 0.16)
                .clamp(0.04, 0.16);
        let signed_limit = (0.06 + point.depth_variance * 0.20).clamp(0.04, 0.14);
        if signed_distance.abs() > signed_limit * 1.8 {
            continue;
        }
        let tangent_weight = (-(tangent_sq) / (2.0 * tangent_sigma * tangent_sigma)).exp();
        let signed_weight = (1.0 - signed_distance.abs() / (signed_limit * 1.8)).clamp(0.0, 1.0);
        let variance_weight = (1.0 - point.depth_variance / 0.24).clamp(0.12, 1.0);
        let confidence =
            point.confidence * tangent_weight * signed_weight * variance_weight * variance_weight;
        if confidence <= 1e-4 {
            continue;
        }
        let target_step = signed_distance.clamp(-0.055, 0.055);
        direction[0] += normal[0] * confidence;
        direction[1] += normal[1] * confidence;
        direction[2] += normal[2] * confidence;
        step += target_step * confidence;
        weight_sum += confidence;
    }

    if weight_sum <= 1e-6 {
        ([0.0, 0.0, 0.0], 0.0, 0.0)
    } else {
        (
            normalize3(direction),
            (step / weight_sum).clamp(-0.045, 0.045),
            (weight_sum / sfm_result.dense_points.len().max(1) as f32 * 6.0).clamp(0.0, 0.45),
        )
    }
}

fn density_gradient(
    position: [f32; 3],
    probe: [f32; 3],
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
) -> [f32; 3] {
    let px = sample_density(
        [position[0] + probe[0], position[1], position[2]],
        sfm_result,
        tsdf_grid,
    );
    let nx = sample_density(
        [position[0] - probe[0], position[1], position[2]],
        sfm_result,
        tsdf_grid,
    );
    let py = sample_density(
        [position[0], position[1] + probe[1], position[2]],
        sfm_result,
        tsdf_grid,
    );
    let ny = sample_density(
        [position[0], position[1] - probe[1], position[2]],
        sfm_result,
        tsdf_grid,
    );
    let pz = sample_density(
        [position[0], position[1], position[2] + probe[2]],
        sfm_result,
        tsdf_grid,
    );
    let nz = sample_density(
        [position[0], position[1], position[2] - probe[2]],
        sfm_result,
        tsdf_grid,
    );

    [
        (px - nx) / (probe[0] * 2.0),
        (py - ny) / (probe[1] * 2.0),
        (pz - nz) / (probe[2] * 2.0),
    ]
}

fn field_index(resolution: usize, x: usize, y: usize, z: usize) -> usize {
    z * resolution * resolution + y * resolution + x
}

fn axis_to_grid_index(value: f32, resolution: usize, min: f32, extent: f32) -> usize {
    let normalized = ((value - min) / extent).clamp(0.0, 0.999_999);
    (normalized * resolution as f32) as usize
}

fn collect_cube_samples(
    field: &[f32],
    resolution: usize,
    x: usize,
    y: usize,
    z: usize,
    min: [f32; 3],
    step: [f32; 3],
) -> ([[f32; 3]; 8], [f32; 8]) {
    let positions = [
        grid_position(min, step, x, y, z),
        grid_position(min, step, x + 1, y, z),
        grid_position(min, step, x + 1, y + 1, z),
        grid_position(min, step, x, y + 1, z),
        grid_position(min, step, x, y, z + 1),
        grid_position(min, step, x + 1, y, z + 1),
        grid_position(min, step, x + 1, y + 1, z + 1),
        grid_position(min, step, x, y + 1, z + 1),
    ];
    let values = [
        field[field_index(resolution, x, y, z)],
        field[field_index(resolution, x + 1, y, z)],
        field[field_index(resolution, x + 1, y + 1, z)],
        field[field_index(resolution, x, y + 1, z)],
        field[field_index(resolution, x, y, z + 1)],
        field[field_index(resolution, x + 1, y, z + 1)],
        field[field_index(resolution, x + 1, y + 1, z + 1)],
        field[field_index(resolution, x, y + 1, z + 1)],
    ];
    (positions, values)
}

fn grid_position(min: [f32; 3], step: [f32; 3], x: usize, y: usize, z: usize) -> [f32; 3] {
    [
        min[0] + step[0] * x as f32,
        min[1] + step[1] * y as f32,
        min[2] + step[2] * z as f32,
    ]
}

fn polygonize_cube(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    cube_positions: [[f32; 3]; 8],
    cube_values: [f32; 8],
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
    step: [f32; 3],
) {
    for tetra in TETRAHEDRA {
        let tet_positions = [
            cube_positions[tetra[0]],
            cube_positions[tetra[1]],
            cube_positions[tetra[2]],
            cube_positions[tetra[3]],
        ];
        let tet_values = [
            cube_values[tetra[0]],
            cube_values[tetra[1]],
            cube_values[tetra[2]],
            cube_values[tetra[3]],
        ];
        for triangle in tetrahedron_triangles(tet_positions, tet_values, ISO_LEVEL) {
            add_oriented_triangle(vertices, indices, triangle, sfm_result, tsdf_grid, step);
        }
    }
}

fn tetrahedron_triangles(
    positions: [[f32; 3]; 4],
    values: [f32; 4],
    iso_level: f32,
) -> Vec<[[f32; 3]; 3]> {
    let inside: Vec<usize> = (0..4).filter(|&i| values[i] >= iso_level).collect();
    let outside: Vec<usize> = (0..4).filter(|&i| values[i] < iso_level).collect();

    match inside.len() {
        0 | 4 => Vec::new(),
        1 => {
            let i = inside[0];
            vec![[
                interpolate_iso_vertex(
                    positions[i],
                    positions[outside[0]],
                    values[i],
                    values[outside[0]],
                    iso_level,
                ),
                interpolate_iso_vertex(
                    positions[i],
                    positions[outside[1]],
                    values[i],
                    values[outside[1]],
                    iso_level,
                ),
                interpolate_iso_vertex(
                    positions[i],
                    positions[outside[2]],
                    values[i],
                    values[outside[2]],
                    iso_level,
                ),
            ]]
        }
        2 => {
            let i0 = inside[0];
            let i1 = inside[1];
            let o0 = outside[0];
            let o1 = outside[1];
            let p0 = interpolate_iso_vertex(
                positions[i0],
                positions[o0],
                values[i0],
                values[o0],
                iso_level,
            );
            let p1 = interpolate_iso_vertex(
                positions[i0],
                positions[o1],
                values[i0],
                values[o1],
                iso_level,
            );
            let p2 = interpolate_iso_vertex(
                positions[i1],
                positions[o0],
                values[i1],
                values[o0],
                iso_level,
            );
            let p3 = interpolate_iso_vertex(
                positions[i1],
                positions[o1],
                values[i1],
                values[o1],
                iso_level,
            );
            vec![[p0, p1, p2], [p2, p1, p3]]
        }
        3 => {
            let o = outside[0];
            vec![[
                interpolate_iso_vertex(
                    positions[o],
                    positions[inside[0]],
                    values[o],
                    values[inside[0]],
                    iso_level,
                ),
                interpolate_iso_vertex(
                    positions[o],
                    positions[inside[2]],
                    values[o],
                    values[inside[2]],
                    iso_level,
                ),
                interpolate_iso_vertex(
                    positions[o],
                    positions[inside[1]],
                    values[o],
                    values[inside[1]],
                    iso_level,
                ),
            ]]
        }
        _ => Vec::new(),
    }
}

fn interpolate_iso_vertex(a: [f32; 3], b: [f32; 3], va: f32, vb: f32, iso_level: f32) -> [f32; 3] {
    let delta = vb - va;
    let t = if delta.abs() <= 1e-6 {
        0.5
    } else {
        ((iso_level - va) / delta).clamp(0.0, 1.0)
    };
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn add_oriented_triangle(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    triangle: [[f32; 3]; 3],
    sfm_result: &SfmResult,
    tsdf_grid: Option<&DenseTsdfSupportGrid>,
    step: [f32; 3],
) {
    let probe = [
        (step[0] * 0.4).clamp(0.004, 0.04),
        (step[1] * 0.4).clamp(0.004, 0.04),
        (step[2] * 0.4).clamp(0.004, 0.04),
    ];
    let mut corners = triangle;
    let face_normal = local_triangle_normal(corners[0], corners[1], corners[2]);
    let centroid = [
        (corners[0][0] + corners[1][0] + corners[2][0]) / 3.0,
        (corners[0][1] + corners[1][1] + corners[2][1]) / 3.0,
        (corners[0][2] + corners[1][2] + corners[2][2]) / 3.0,
    ];
    let gradient = density_gradient(centroid, probe, sfm_result, tsdf_grid);
    if dot3(face_normal, gradient) > 0.0 {
        corners.swap(1, 2);
    }

    let base = vertices.len() as u32;
    for position in corners {
        vertices.push(Vertex {
            position,
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn local_triangle_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    normalize3([
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ])
}

#[cfg(test)]
fn cross_length3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    normal_length_sq(cross).sqrt()
}

fn triangle_centroid(triangle: [[f32; 3]; 3]) -> [f32; 3] {
    [
        (triangle[0][0] + triangle[1][0] + triangle[2][0]) / 3.0,
        (triangle[0][1] + triangle[1][1] + triangle[2][1]) / 3.0,
        (triangle[0][2] + triangle[1][2] + triangle[2][2]) / 3.0,
    ]
}

fn distance_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn normal_length_sq(normal: [f32; 3]) -> f32 {
    normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]
}

fn dilate_texture(data: &mut [u8], width: u32, height: u32, passes: usize) {
    for _ in 0..passes {
        let prev = data.to_vec();
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                if prev[idx] != 0 || prev[idx + 1] != 0 || prev[idx + 2] != 0 {
                    continue;
                }

                let mut accum = [0u32; 3];
                let mut count = 0u32;
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let nx = x as i32 + ox;
                        let ny = y as i32 + oy;
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                            continue;
                        }
                        let nidx = ((ny as u32 * width + nx as u32) * 4) as usize;
                        if prev[nidx] == 0 && prev[nidx + 1] == 0 && prev[nidx + 2] == 0 {
                            continue;
                        }
                        accum[0] += prev[nidx] as u32;
                        accum[1] += prev[nidx + 1] as u32;
                        accum[2] += prev[nidx + 2] as u32;
                        count += 1;
                    }
                }

                if count > 0 {
                    data[idx] = (accum[0] / count) as u8;
                    data[idx + 1] = (accum[1] / count) as u8;
                    data[idx + 2] = (accum[2] / count) as u8;
                    data[idx + 3] = 255;
                }
            }
        }
    }
}

fn feather_low_confidence_regions(
    data: &mut [u8],
    weight: &[f32],
    width: u32,
    height: u32,
    passes: usize,
) {
    for _ in 0..passes {
        let prev = data.to_vec();
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let confidence = weight[idx].clamp(0.0, 1.0);
                if confidence >= 0.55 {
                    continue;
                }

                let data_idx = idx * 4;
                let current = [
                    prev[data_idx] as f32 / 255.0,
                    prev[data_idx + 1] as f32 / 255.0,
                    prev[data_idx + 2] as f32 / 255.0,
                ];
                let mut accum = [0.0_f32; 3];
                let mut accum_weight = 0.0_f32;

                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let nx = x as i32 + ox;
                        let ny = y as i32 + oy;
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                            continue;
                        }

                        let nidx = (ny as u32 * width + nx as u32) as usize;
                        let ndata_idx = nidx * 4;
                        let neighbor = [
                            prev[ndata_idx] as f32 / 255.0,
                            prev[ndata_idx + 1] as f32 / 255.0,
                            prev[ndata_idx + 2] as f32 / 255.0,
                        ];
                        let spatial = 1.0 / (1.0 + (ox * ox + oy * oy) as f32);
                        let neighbor_confidence = weight[nidx].clamp(0.0, 1.0);
                        let diff = (neighbor[0] - current[0]).abs()
                            + (neighbor[1] - current[1]).abs()
                            + (neighbor[2] - current[2]).abs();
                        let similarity = (1.0 - diff / 1.2).clamp(0.2, 1.0);
                        let sample_weight =
                            spatial * (0.35 + neighbor_confidence * 0.65) * similarity;
                        accum[0] += neighbor[0] * sample_weight;
                        accum[1] += neighbor[1] * sample_weight;
                        accum[2] += neighbor[2] * sample_weight;
                        accum_weight += sample_weight;
                    }
                }

                if accum_weight <= 1e-6 {
                    continue;
                }

                let blended = [
                    accum[0] / accum_weight,
                    accum[1] / accum_weight,
                    accum[2] / accum_weight,
                ];
                let blend = (0.60 - confidence).clamp(0.12, 0.60);
                data[data_idx] = ((current[0] * (1.0 - blend) + blended[0] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 1] = ((current[1] * (1.0 - blend) + blended[1] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 2] = ((current[2] * (1.0 - blend) + blended[2] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 3] = 255;
            }
        }
    }
}

fn repair_low_visibility_texture_regions(
    data: &mut [u8],
    weight: &[f32],
    visibility: &[f32],
    chart: &[u8],
    width: u32,
    height: u32,
    passes: usize,
) {
    for _ in 0..passes {
        let prev = data.to_vec();
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let confidence = (weight[idx].clamp(0.0, 1.0) * 0.55
                    + visibility[idx].clamp(0.0, 1.0) * 0.45)
                    .clamp(0.0, 1.0);
                if confidence >= 0.48 {
                    continue;
                }

                let current_chart = chart[idx];
                let data_idx = idx * 4;
                let current = [
                    prev[data_idx] as f32 / 255.0,
                    prev[data_idx + 1] as f32 / 255.0,
                    prev[data_idx + 2] as f32 / 255.0,
                ];
                let mut accum = [0.0_f32; 3];
                let mut accum_weight = 0.0_f32;

                for oy in -2..=2 {
                    for ox in -2..=2 {
                        if ox == 0 && oy == 0 {
                            continue;
                        }
                        let nx = x as i32 + ox;
                        let ny = y as i32 + oy;
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                            continue;
                        }

                        let nidx = (ny as u32 * width + nx as u32) as usize;
                        let nconfidence = (weight[nidx].clamp(0.0, 1.0) * 0.55
                            + visibility[nidx].clamp(0.0, 1.0) * 0.45)
                            .clamp(0.0, 1.0);
                        if nconfidence < 0.52 || nconfidence <= confidence + 0.08 {
                            continue;
                        }
                        if current_chart != u8::MAX
                            && chart[nidx] != u8::MAX
                            && chart[nidx] != current_chart
                        {
                            continue;
                        }

                        let ndata_idx = nidx * 4;
                        let neighbor = [
                            prev[ndata_idx] as f32 / 255.0,
                            prev[ndata_idx + 1] as f32 / 255.0,
                            prev[ndata_idx + 2] as f32 / 255.0,
                        ];
                        let dist2 = (ox * ox + oy * oy) as f32;
                        let spatial = 1.0 / (1.0 + dist2 * 0.55);
                        let diff = (neighbor[0] - current[0]).abs()
                            + (neighbor[1] - current[1]).abs()
                            + (neighbor[2] - current[2]).abs();
                        let similarity = (1.0 - diff / 1.6).clamp(0.25, 1.0);
                        let sample_weight = spatial * nconfidence * similarity;
                        accum[0] += neighbor[0] * sample_weight;
                        accum[1] += neighbor[1] * sample_weight;
                        accum[2] += neighbor[2] * sample_weight;
                        accum_weight += sample_weight;
                    }
                }

                if accum_weight <= 1e-6 {
                    continue;
                }

                let fill = [
                    accum[0] / accum_weight,
                    accum[1] / accum_weight,
                    accum[2] / accum_weight,
                ];
                let blend = ((0.56 - confidence).clamp(0.10, 0.48) * accum_weight
                    / (accum_weight + 1.0))
                    .clamp(0.08, 0.45);
                data[data_idx] = ((current[0] * (1.0 - blend) + fill[0] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 1] = ((current[1] * (1.0 - blend) + fill[1] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 2] = ((current[2] * (1.0 - blend) + fill[2] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 3] = 255;
            }
        }
    }
}

fn balance_chart_colors(data: &mut [u8], weight: &[f32], chart: &[u8]) {
    let mut sums = [[0.0_f32; 3]; 6];
    let mut counts = [0.0_f32; 6];

    for idx in 0..weight.len() {
        let chart_id = chart[idx];
        if chart_id == u8::MAX {
            continue;
        }
        let data_idx = idx * 4;
        let confidence = weight[idx].clamp(0.0, 1.0);
        let sample_weight = 0.25 + confidence * 0.75;
        sums[chart_id as usize][0] += (data[data_idx] as f32 / 255.0) * sample_weight;
        sums[chart_id as usize][1] += (data[data_idx + 1] as f32 / 255.0) * sample_weight;
        sums[chart_id as usize][2] += (data[data_idx + 2] as f32 / 255.0) * sample_weight;
        counts[chart_id as usize] += sample_weight;
    }

    let mut chart_means = [[0.0_f32; 3]; 6];
    let mut global = [0.0_f32; 3];
    let mut global_weight = 0.0_f32;
    for chart_id in 0..6 {
        if counts[chart_id] <= 1e-6 {
            continue;
        }
        let inv = 1.0 / counts[chart_id];
        chart_means[chart_id][0] = sums[chart_id][0] * inv;
        chart_means[chart_id][1] = sums[chart_id][1] * inv;
        chart_means[chart_id][2] = sums[chart_id][2] * inv;
        global[0] += chart_means[chart_id][0] * counts[chart_id];
        global[1] += chart_means[chart_id][1] * counts[chart_id];
        global[2] += chart_means[chart_id][2] * counts[chart_id];
        global_weight += counts[chart_id];
    }

    if global_weight <= 1e-6 {
        return;
    }
    let inv_global = 1.0 / global_weight;
    global[0] *= inv_global;
    global[1] *= inv_global;
    global[2] *= inv_global;

    for idx in 0..weight.len() {
        let chart_id = chart[idx];
        if chart_id == u8::MAX {
            continue;
        }
        let chart_id = chart_id as usize;
        if counts[chart_id] <= 1e-6 {
            continue;
        }

        let confidence = weight[idx].clamp(0.0, 1.0);
        let adjust = (0.18 + (1.0 - confidence) * 0.12).clamp(0.10, 0.30);
        let data_idx = idx * 4;
        let current = [
            data[data_idx] as f32 / 255.0,
            data[data_idx + 1] as f32 / 255.0,
            data[data_idx + 2] as f32 / 255.0,
        ];
        let target = [
            current[0] + (global[0] - chart_means[chart_id][0]) * adjust,
            current[1] + (global[1] - chart_means[chart_id][1]) * adjust,
            current[2] + (global[2] - chart_means[chart_id][2]) * adjust,
        ];
        data[data_idx] = (target[0].clamp(0.0, 1.0) * 255.0) as u8;
        data[data_idx + 1] = (target[1].clamp(0.0, 1.0) * 255.0) as u8;
        data[data_idx + 2] = (target[2].clamp(0.0, 1.0) * 255.0) as u8;
    }
}

fn feather_chart_seams(
    data: &mut [u8],
    weight: &[f32],
    chart: &[u8],
    width: u32,
    height: u32,
    passes: usize,
) {
    for _ in 0..passes {
        let prev = data.to_vec();
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let current_chart = chart[idx];
                if current_chart == u8::MAX {
                    continue;
                }

                let seam_strength = chart_seam_strength(chart, x, y, width, height);
                if seam_strength <= 0.0 {
                    continue;
                }

                let confidence = weight[idx].clamp(0.0, 1.0);
                let blend = (seam_strength * (0.22 + (1.0 - confidence) * 0.20)).clamp(0.08, 0.35);
                let data_idx = idx * 4;
                let current = [
                    prev[data_idx] as f32 / 255.0,
                    prev[data_idx + 1] as f32 / 255.0,
                    prev[data_idx + 2] as f32 / 255.0,
                ];
                let mut accum = [0.0_f32; 3];
                let mut accum_weight = 0.0_f32;

                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let nx = x as i32 + ox;
                        let ny = y as i32 + oy;
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                            continue;
                        }

                        let nidx = (ny as u32 * width + nx as u32) as usize;
                        if chart[nidx] == u8::MAX || chart[nidx] == current_chart {
                            continue;
                        }

                        let ndata_idx = nidx * 4;
                        let neighbor = [
                            prev[ndata_idx] as f32 / 255.0,
                            prev[ndata_idx + 1] as f32 / 255.0,
                            prev[ndata_idx + 2] as f32 / 255.0,
                        ];
                        let spatial = 1.0 / (1.0 + (ox * ox + oy * oy) as f32);
                        let sample_weight = spatial * (0.3 + weight[nidx].clamp(0.0, 1.0) * 0.7);
                        accum[0] += neighbor[0] * sample_weight;
                        accum[1] += neighbor[1] * sample_weight;
                        accum[2] += neighbor[2] * sample_weight;
                        accum_weight += sample_weight;
                    }
                }

                if accum_weight <= 1e-6 {
                    continue;
                }

                let blended = [
                    accum[0] / accum_weight,
                    accum[1] / accum_weight,
                    accum[2] / accum_weight,
                ];
                data[data_idx] = ((current[0] * (1.0 - blend) + blended[0] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 1] = ((current[1] * (1.0 - blend) + blended[1] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 2] = ((current[2] * (1.0 - blend) + blended[2] * blend) * 255.0)
                    .clamp(0.0, 255.0) as u8;
                data[data_idx + 3] = 255;
            }
        }
    }
}

fn texture_diagnostics(
    data: &[u8],
    weight: &[f32],
    visibility: &[f32],
    chart: &[u8],
    width: u32,
    height: u32,
) -> TextureDiagnostics {
    let mut chart_luma_sum = [0.0_f32; 6];
    let mut chart_weight_sum = [0.0_f32; 6];
    let mut chart_confidence_sum = [0.0_f32; 6];
    let mut chart_visibility_sum = [0.0_f32; 6];
    let mut chart_texel_count = [0usize; 6];
    let mut used_charts = [false; 6];

    for idx in 0..weight.len() {
        let chart_id = chart[idx];
        if chart_id == u8::MAX || chart_id as usize >= used_charts.len() {
            continue;
        }
        let data_idx = idx * 4;
        let luma = texture_luma(data, data_idx);
        let sample_weight = 0.25 + weight[idx].clamp(0.0, 1.0) * 0.75;
        let chart_id = chart_id as usize;
        used_charts[chart_id] = true;
        chart_texel_count[chart_id] += 1;
        chart_luma_sum[chart_id] += luma * sample_weight;
        chart_weight_sum[chart_id] += sample_weight;
        chart_confidence_sum[chart_id] += weight[idx].clamp(0.0, 1.0);
        chart_visibility_sum[chart_id] += visibility
            .get(idx)
            .copied()
            .unwrap_or_default()
            .clamp(0.0, 1.0);
    }

    let chart_coverage_ratio =
        used_charts.iter().filter(|&&used| used).count() as f32 / used_charts.len() as f32;
    let mut global_luma = 0.0_f32;
    let mut global_weight = 0.0_f32;
    let mut chart_means = [0.0_f32; 6];
    for chart_id in 0..used_charts.len() {
        if chart_weight_sum[chart_id] <= 1e-6 {
            continue;
        }
        chart_means[chart_id] = chart_luma_sum[chart_id] / chart_weight_sum[chart_id];
        global_luma += chart_means[chart_id] * chart_weight_sum[chart_id];
        global_weight += chart_weight_sum[chart_id];
    }
    let chart_exposure_variance = if global_weight <= 1e-6 {
        0.0
    } else {
        let global_luma = global_luma / global_weight;
        let mut variance = 0.0_f32;
        for chart_id in 0..used_charts.len() {
            if chart_weight_sum[chart_id] <= 1e-6 {
                continue;
            }
            let delta = chart_means[chart_id] - global_luma;
            variance += delta * delta * chart_weight_sum[chart_id];
        }
        (variance / global_weight).sqrt().clamp(0.0, 1.0)
    };

    let mut seam_delta_sum = 0.0_f32;
    let mut seam_pair_count = 0usize;
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let chart_id = chart[idx];
            if chart_id == u8::MAX {
                continue;
            }
            for (ox, oy) in [(1_i32, 0_i32), (0, 1)] {
                let nx = x as i32 + ox;
                let ny = y as i32 + oy;
                if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                    continue;
                }
                let nidx = (ny as u32 * width + nx as u32) as usize;
                let neighbor_chart = chart[nidx];
                if neighbor_chart == u8::MAX || neighbor_chart == chart_id {
                    continue;
                }
                seam_delta_sum += texture_rgb_delta(data, idx * 4, nidx * 4);
                seam_pair_count += 1;
            }
        }
    }
    let seam_color_delta = if seam_pair_count == 0 {
        0.0
    } else {
        (seam_delta_sum / seam_pair_count as f32).clamp(0.0, 1.0)
    };
    let total_texels = weight.len().max(1) as f32;
    let chart_stats = (0..used_charts.len())
        .map(|chart_id| {
            let texel_count = chart_texel_count[chart_id];
            let texel_count_f = texel_count.max(1) as f32;
            TextureChartStat {
                chart_id: chart_id as u8,
                texel_count,
                coverage_ratio: (texel_count as f32 / total_texels).clamp(0.0, 1.0),
                mean_luma: chart_means[chart_id].clamp(0.0, 1.0),
                mean_confidence: if texel_count == 0 {
                    0.0
                } else {
                    (chart_confidence_sum[chart_id] / texel_count_f).clamp(0.0, 1.0)
                },
                mean_visibility: if texel_count == 0 {
                    0.0
                } else {
                    (chart_visibility_sum[chart_id] / texel_count_f).clamp(0.0, 1.0)
                },
            }
        })
        .collect();

    TextureDiagnostics {
        seam_color_delta,
        chart_exposure_variance,
        chart_coverage_ratio: chart_coverage_ratio.clamp(0.0, 1.0),
        chart_stats,
    }
}

fn texture_scalar_map_luma8(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

fn texture_luma(data: &[u8], data_idx: usize) -> f32 {
    let r = data[data_idx] as f32 / 255.0;
    let g = data[data_idx + 1] as f32 / 255.0;
    let b = data[data_idx + 2] as f32 / 255.0;
    r * 0.2126 + g * 0.7152 + b * 0.0722
}

fn texture_rgb_delta(data: &[u8], a_idx: usize, b_idx: usize) -> f32 {
    let dr = (data[a_idx] as f32 - data[b_idx] as f32).abs() / 255.0;
    let dg = (data[a_idx + 1] as f32 - data[b_idx + 1] as f32).abs() / 255.0;
    let db = (data[a_idx + 2] as f32 - data[b_idx + 2] as f32).abs() / 255.0;
    (dr + dg + db) / 3.0
}

fn chart_seam_strength(chart: &[u8], x: u32, y: u32, width: u32, height: u32) -> f32 {
    let idx = (y * width + x) as usize;
    let current_chart = chart[idx];
    if current_chart == u8::MAX {
        return 0.0;
    }

    let mut diff = 0.0_f32;
    let mut count = 0.0_f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            if ox == 0 && oy == 0 {
                continue;
            }
            let nx = x as i32 + ox;
            let ny = y as i32 + oy;
            if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                continue;
            }

            let nidx = (ny as u32 * width + nx as u32) as usize;
            if chart[nidx] == u8::MAX {
                continue;
            }
            if chart[nidx] != current_chart {
                diff += 1.0;
            }
            count += 1.0;
        }
    }

    if count <= 0.0 {
        0.0
    } else {
        (diff / count).clamp(0.0, 1.0)
    }
}

fn rasterize_texture_projection(
    mesh: &Mesh,
    sfm_result: &SfmResult,
    width: u32,
    height: u32,
    accum: &mut [f32],
    weight: &mut [f32],
    visibility: &mut [f32],
    depth: &mut [f32],
    chart: &mut [u8],
) {
    if mesh.indices.is_empty() || mesh.vertices.is_empty() || sfm_result.sparse_points.is_empty() {
        return;
    }

    for triangle in mesh.indices.chunks_exact(3) {
        let ia = triangle[0] as usize;
        let ib = triangle[1] as usize;
        let ic = triangle[2] as usize;
        let a = mesh.vertices[ia];
        let b = mesh.vertices[ib];
        let c = mesh.vertices[ic];

        let min_u = a.uv[0].min(b.uv[0]).min(c.uv[0]).clamp(0.0, 1.0);
        let max_u = a.uv[0].max(b.uv[0]).max(c.uv[0]).clamp(0.0, 1.0);
        let min_v = a.uv[1].min(b.uv[1]).min(c.uv[1]).clamp(0.0, 1.0);
        let max_v = a.uv[1].max(b.uv[1]).max(c.uv[1]).clamp(0.0, 1.0);

        let min_x = (min_u * (width - 1) as f32).floor().max(0.0) as u32;
        let max_x = (max_u * (width - 1) as f32).ceil().min((width - 1) as f32) as u32;
        let min_y = (min_v * (height - 1) as f32).floor().max(0.0) as u32;
        let max_y = (max_v * (height - 1) as f32)
            .ceil()
            .min((height - 1) as f32) as u32;
        let triangle_chart = atlas_chart_from_triangle(a.uv, b.uv, c.uv);

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let u = x as f32 / (width - 1).max(1) as f32;
                let v = y as f32 / (height - 1).max(1) as f32;
                if let Some((w0, w1, w2)) = barycentric_2d([u, v], a.uv, b.uv, c.uv) {
                    let position = [
                        a.position[0] * w0 + b.position[0] * w1 + c.position[0] * w2,
                        a.position[1] * w0 + b.position[1] * w1 + c.position[1] * w2,
                        a.position[2] * w0 + b.position[2] * w1 + c.position[2] * w2,
                    ];
                    let normal = normalize3([
                        a.normal[0] * w0 + b.normal[0] * w1 + c.normal[0] * w2,
                        a.normal[1] * w0 + b.normal[1] * w1 + c.normal[1] * w2,
                        a.normal[2] * w0 + b.normal[2] * w1 + c.normal[2] * w2,
                    ]);

                    let (color, influence) = project_sparse_color(position, normal, sfm_result);
                    if influence <= 0.0 {
                        continue;
                    }

                    let idx = (y * width + x) as usize;
                    let accum_idx = idx * 3;
                    accum[accum_idx] += color[0] * influence;
                    accum[accum_idx + 1] += color[1] * influence;
                    accum[accum_idx + 2] += color[2] * influence;
                    weight[idx] += influence;
                    visibility[idx] = visibility[idx].max(influence);
                    depth[idx] = depth[idx].min(position[2]);
                    if chart[idx] == u8::MAX || influence > weight[idx] * 0.5 {
                        chart[idx] = triangle_chart;
                    }
                }
            }
        }
    }
}

fn atlas_chart_from_triangle(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> u8 {
    let center_u = (a[0] + b[0] + c[0]) / 3.0;
    let center_v = (a[1] + b[1] + c[1]) / 3.0;
    let col = (center_u * 3.0).floor().clamp(0.0, 2.0) as u8;
    let row = (center_v * 2.0).floor().clamp(0.0, 1.0) as u8;
    row * 3 + col
}

fn stabilize_texture_samples(
    accum: &mut [f32],
    weight: &mut [f32],
    visibility: &mut [f32],
    width: u32,
    height: u32,
    passes: usize,
) {
    for _ in 0..passes {
        let prev_accum = accum.to_vec();
        let prev_weight = weight.to_vec();
        let prev_visibility = visibility.to_vec();

        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let accum_idx = idx * 3;
                let local_weight = prev_weight[idx];
                let local_visibility = prev_visibility[idx];
                let confidence = (local_weight * 0.6 + local_visibility * 0.4).clamp(0.0, 1.0);

                if confidence >= 0.45 {
                    continue;
                }

                let mut neighbor_color = [0.0_f32; 3];
                let mut neighbor_weight = 0.0_f32;
                let base_color = if local_weight > 1e-6 {
                    [
                        prev_accum[accum_idx] / local_weight,
                        prev_accum[accum_idx + 1] / local_weight,
                        prev_accum[accum_idx + 2] / local_weight,
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                };

                for oy in -1..=1 {
                    for ox in -1..=1 {
                        if ox == 0 && oy == 0 {
                            continue;
                        }
                        let nx = x as i32 + ox;
                        let ny = y as i32 + oy;
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                            continue;
                        }

                        let nidx = (ny as u32 * width + nx as u32) as usize;
                        let naccum_idx = nidx * 3;
                        let nweight = prev_weight[nidx];
                        if nweight <= 1e-6 {
                            continue;
                        }

                        let nvisibility = prev_visibility[nidx];
                        let spatial = 1.0 / (1.0 + (ox * ox + oy * oy) as f32);
                        let source_confidence =
                            (nweight * 0.65 + nvisibility * 0.35).clamp(0.0, 1.0);
                        let neighbor = [
                            prev_accum[naccum_idx] / nweight,
                            prev_accum[naccum_idx + 1] / nweight,
                            prev_accum[naccum_idx + 2] / nweight,
                        ];
                        let color_similarity = if local_weight > 1e-6 {
                            let diff = (neighbor[0] - base_color[0]).abs()
                                + (neighbor[1] - base_color[1]).abs()
                                + (neighbor[2] - base_color[2]).abs();
                            (1.0 - diff / 1.5).clamp(0.25, 1.0)
                        } else {
                            1.0
                        };
                        let w = spatial * source_confidence * color_similarity;
                        neighbor_color[0] += neighbor[0] * w;
                        neighbor_color[1] += neighbor[1] * w;
                        neighbor_color[2] += neighbor[2] * w;
                        neighbor_weight += w;
                    }
                }

                if neighbor_weight <= 1e-6 {
                    continue;
                }

                let blended = [
                    neighbor_color[0] / neighbor_weight,
                    neighbor_color[1] / neighbor_weight,
                    neighbor_color[2] / neighbor_weight,
                ];
                let blend = (0.65 - confidence).clamp(0.15, 0.65);
                let current = if local_weight > 1e-6 {
                    [
                        prev_accum[accum_idx] / local_weight,
                        prev_accum[accum_idx + 1] / local_weight,
                        prev_accum[accum_idx + 2] / local_weight,
                    ]
                } else {
                    blended
                };
                let result = [
                    current[0] * (1.0 - blend) + blended[0] * blend,
                    current[1] * (1.0 - blend) + blended[1] * blend,
                    current[2] * (1.0 - blend) + blended[2] * blend,
                ];
                let result_weight = local_weight.max(neighbor_weight * 0.35 * blend);

                accum[accum_idx] = result[0] * result_weight;
                accum[accum_idx + 1] = result[1] * result_weight;
                accum[accum_idx + 2] = result[2] * result_weight;
                weight[idx] = result_weight;
                visibility[idx] = local_visibility.max((neighbor_weight * 0.25).clamp(0.0, 1.0));
            }
        }
    }
}

fn barycentric_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> Option<(f32, f32, f32)> {
    let v0 = [b[0] - a[0], b[1] - a[1]];
    let v1 = [c[0] - a[0], c[1] - a[1]];
    let v2 = [p[0] - a[0], p[1] - a[1]];
    let denom = v0[0] * v1[1] - v1[0] * v0[1];
    if denom.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / denom;
    let w1 = (v2[0] * v1[1] - v1[0] * v2[1]) * inv;
    let w2 = (v0[0] * v2[1] - v2[0] * v0[1]) * inv;
    let w0 = 1.0 - w1 - w2;
    if w0 >= -0.001 && w1 >= -0.001 && w2 >= -0.001 {
        Some((w0, w1, w2))
    } else {
        None
    }
}

fn project_sparse_color(
    position: [f32; 3],
    normal: [f32; 3],
    sfm_result: &SfmResult,
) -> ([f32; 3], f32) {
    let mut candidates = Vec::with_capacity(sfm_result.sparse_points.len().min(12));
    let dense_occlusion_weight = dense_texture_occlusion_weight(position, normal, sfm_result);

    for point in &sfm_result.sparse_points {
        let dx = position[0] - point.position[0];
        let dy = position[1] - point.position[1];
        let dz = position[2] - point.position[2];
        let dist2 = dx * dx + dy * dy + dz * dz;
        let distance_weight = (-dist2 / 0.04).exp();
        let track_weight =
            (point.view_count as f32 / sfm_result.mean_track_views.max(1.0)).clamp(0.5, 1.5);
        let view_weight = accumulated_view_weight(position, normal, point, sfm_result);
        let normal_weight = (normal[1].abs() * 0.35 + 0.65).clamp(0.0, 1.0);
        let view_alignment = dot3(normalize3(point.view_direction), normal)
            .abs()
            .clamp(0.15, 1.0);
        let depth_delta = (position[2] - point.depth_hint).abs();
        let depth_sigma = point.depth_tolerance.max(0.03);
        let depth_weight = (-(depth_delta * depth_delta) / (2.0 * depth_sigma * depth_sigma)).exp();
        let occlusion_weight = if position[2] > point.depth_hint + point.depth_tolerance * 1.75 {
            0.15
        } else {
            1.0
        };
        let z_buffer_visibility =
            camera_z_buffer_visibility(position, point.depth_tolerance, sfm_result);
        let influence = point.confidence
            * distance_weight
            * track_weight
            * view_weight
            * normal_weight
            * view_alignment
            * depth_weight
            * occlusion_weight
            * dense_occlusion_weight
            * z_buffer_visibility;

        if influence > 1e-5 {
            candidates.push((point.color, influence));
        }
    }

    if candidates.is_empty() {
        ([0.0, 0.0, 0.0], 0.0)
    } else {
        candidates.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1));
        candidates.truncate(6);

        let mut anchor = [0.0_f32; 3];
        let mut anchor_weight = 0.0_f32;
        for (color, influence) in &candidates {
            anchor[0] += color[0] * *influence;
            anchor[1] += color[1] * *influence;
            anchor[2] += color[2] * *influence;
            anchor_weight += *influence;
        }
        if anchor_weight <= 1e-6 {
            return ([0.0, 0.0, 0.0], 0.0);
        }
        anchor[0] /= anchor_weight;
        anchor[1] /= anchor_weight;
        anchor[2] /= anchor_weight;

        let mut color = [0.0_f32; 3];
        let mut total_weight = 0.0_f32;
        for (candidate_color, influence) in candidates {
            let diff = (candidate_color[0] - anchor[0]).abs()
                + (candidate_color[1] - anchor[1]).abs()
                + (candidate_color[2] - anchor[2]).abs();
            let consensus = (1.0 - diff / 1.2).clamp(0.15, 1.0);
            let robust_weight = influence * consensus;
            color[0] += candidate_color[0] * robust_weight;
            color[1] += candidate_color[1] * robust_weight;
            color[2] += candidate_color[2] * robust_weight;
            total_weight += robust_weight;
        }

        if total_weight <= 1e-6 {
            return (anchor, anchor_weight.min(1.0));
        }

        (
            [
                color[0] / total_weight,
                color[1] / total_weight,
                color[2] / total_weight,
            ],
            total_weight.min(1.0),
        )
    }
}

fn camera_z_buffer_visibility(position: [f32; 3], tolerance: f32, sfm_result: &SfmResult) -> f32 {
    if sfm_result.camera_poses.is_empty()
        || (sfm_result.dense_points.is_empty() && sfm_result.sparse_points.is_empty())
    {
        return 1.0;
    }

    let mut support = 0.0_f32;
    let mut visible = 0.0_f32;
    let tolerance = tolerance.clamp(0.025, 0.18);

    for pose in &sfm_result.camera_poses {
        let Some((uv, depth)) = project_position_to_camera_uv_depth(position, *pose) else {
            continue;
        };
        let mut nearest_depth = f32::INFINITY;
        let mut nearest_weight = 0.0_f32;

        for dense_point in &sfm_result.dense_points {
            let Some((dense_uv, dense_depth)) =
                project_position_to_camera_uv_depth(dense_point.position, *pose)
            else {
                continue;
            };
            let du = uv[0] - dense_uv[0];
            let dv = uv[1] - dense_uv[1];
            let tile_weight = (-(du * du + dv * dv) / (2.0 * 0.035 * 0.035)).exp()
                * dense_point.confidence.clamp(0.05, 1.0)
                * (dense_point.supporting_views as f32 / 3.0).clamp(0.35, 1.35);
            if tile_weight > nearest_weight {
                nearest_weight = tile_weight;
                nearest_depth = dense_depth;
            }
        }

        for sparse_point in &sfm_result.sparse_points {
            let Some((sparse_uv, sparse_depth)) =
                project_position_to_camera_uv_depth(sparse_point.position, *pose)
            else {
                continue;
            };
            let du = uv[0] - sparse_uv[0];
            let dv = uv[1] - sparse_uv[1];
            let tile_weight = (-(du * du + dv * dv) / (2.0 * 0.026 * 0.026)).exp()
                * sparse_point.confidence.clamp(0.05, 1.0)
                * (sparse_point.view_count as f32 / 3.0).clamp(0.35, 1.25);
            if tile_weight > nearest_weight {
                nearest_weight = tile_weight;
                nearest_depth = sparse_depth;
            }
        }

        if nearest_weight <= 0.02 || !nearest_depth.is_finite() {
            continue;
        }

        let depth_gap = depth - nearest_depth;
        let visibility = if depth_gap <= tolerance {
            1.0
        } else {
            (1.0 - (depth_gap - tolerance) / (tolerance * 4.0).max(1e-6)).clamp(0.18, 1.0)
        };
        support += nearest_weight;
        visible += visibility * nearest_weight;
    }

    if support <= 1e-5 {
        1.0
    } else {
        (visible / support).clamp(0.25, 1.0)
    }
}

fn project_position_to_camera_uv_depth(
    position: [f32; 3],
    pose: crate::pipeline::sfm::CameraPose,
) -> Option<([f32; 2], f32)> {
    let uv = [
        (position[0] - pose.translation[0] * 0.35) / 0.85 + 0.5,
        0.5 - (position[1] - pose.translation[1] * 0.35) / 0.85,
    ];
    let depth = position[2] - pose.translation[2];
    if depth <= 0.0
        || !depth.is_finite()
        || !uv[0].is_finite()
        || !uv[1].is_finite()
        || !(0.0..=1.0).contains(&uv[0])
        || !(0.0..=1.0).contains(&uv[1])
    {
        None
    } else {
        Some((uv, depth))
    }
}

fn dense_texture_occlusion_weight(
    position: [f32; 3],
    normal: [f32; 3],
    sfm_result: &SfmResult,
) -> f32 {
    if sfm_result.dense_points.is_empty() {
        return 1.0;
    }

    let mut support_sum = 0.0_f32;
    let mut occlusion_sum = 0.0_f32;
    let mut surface_sum = 0.0_f32;
    let stride = (sfm_result.dense_points.len() / 768).max(1);

    for point in sfm_result.dense_points.iter().step_by(stride) {
        let dense_normal = normalize3(point.normal_hint);
        let delta = [
            position[0] - point.position[0],
            position[1] - point.position[1],
            position[2] - point.position[2],
        ];
        let dist2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
        let axial_delta = dot3(delta, dense_normal);
        let lateral2 = (dist2 - axial_delta * axial_delta).max(0.0);
        let lateral_sigma = (0.12 + point.depth_variance * 0.85).clamp(0.08, 0.32);
        let lateral_weight = (-(lateral2) / (2.0 * lateral_sigma * lateral_sigma).max(1e-6)).exp();

        if lateral_weight < 0.015 {
            continue;
        }

        let normal_agreement = dot3(normalize3(normal), dense_normal).abs().clamp(0.0, 1.0);
        let view_support = (point.supporting_views as f32 / 3.0).clamp(0.35, 1.5);
        let confidence = point.confidence.clamp(0.05, 1.0) * view_support;
        let support = lateral_weight * confidence * (0.35 + normal_agreement * 0.65);
        let tolerance = (0.025 + point.depth_variance.sqrt() * 0.35).clamp(0.025, 0.16);
        let depth_delta = position[2] - point.position[2];
        let normal_behind = axial_delta > tolerance * 1.35 && normal_agreement > 0.25;
        let z_behind = depth_delta > tolerance * 1.75;

        support_sum += support;
        if normal_behind || z_behind {
            let signed_delta = axial_delta.max(depth_delta);
            let severity =
                ((signed_delta - tolerance) / (tolerance * 3.0).max(1e-6)).clamp(0.0, 1.0);
            occlusion_sum += support * severity;
        } else if axial_delta.abs() <= tolerance || depth_delta.abs() <= tolerance {
            surface_sum += support;
        }
    }

    if support_sum <= 1e-5 {
        return 1.0;
    }

    let occlusion_ratio = (occlusion_sum / support_sum).clamp(0.0, 1.0);
    let surface_ratio = (surface_sum / support_sum).clamp(0.0, 1.0);
    (1.0 - occlusion_ratio * 0.65 + surface_ratio * 0.05).clamp(0.35, 1.05)
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-6 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

fn accumulated_view_weight(
    position: [f32; 3],
    normal: [f32; 3],
    point: &crate::pipeline::sfm::SparsePoint,
    sfm_result: &SfmResult,
) -> f32 {
    if sfm_result.frames.is_empty() || sfm_result.camera_poses.is_empty() {
        return 1.0;
    }

    let mut weight_sum = 0.0_f32;
    let mut count = 0.0_f32;

    for (frame, pose) in sfm_result.frames.iter().zip(sfm_result.camera_poses.iter()) {
        let view_dir = camera_view_direction(*pose);
        let to_camera = [
            pose.translation[0] - position[0],
            pose.translation[1] - position[1],
            pose.translation[2] - position[2],
        ];
        let to_camera_n = normalize3(to_camera);
        let facing = dot3(normal, to_camera_n).abs().clamp(0.0, 1.0);
        let alignment = dot3(view_dir, to_camera_n).abs().clamp(0.0, 1.0);
        let observation_alignment = dot3(normalize3(point.view_direction), to_camera_n)
            .abs()
            .clamp(0.0, 1.0);
        let color_energy =
            (frame.average_color[0] + frame.average_color[1] + frame.average_color[2]) / 3.0;
        let distance = (to_camera[0] * to_camera[0]
            + to_camera[1] * to_camera[1]
            + to_camera[2] * to_camera[2])
            .sqrt();
        let distance_term = (1.0 / (1.0 + distance)).clamp(0.1, 1.0);
        let depth_delta = (position[2] - point.depth_hint).abs();
        let depth_consistency =
            (1.0 - depth_delta / (point.depth_tolerance * 3.0).max(0.09)).clamp(0.0, 1.0);
        let sequence_weight = 1.0 / (1.0 + frame.frame_index as f32 * 0.02);
        let frame_weight = (0.30 * facing
            + 0.25 * alignment
            + 0.20 * observation_alignment
            + 0.10 * depth_consistency
            + 0.15 * color_energy)
            * distance_term
            * sequence_weight;
        weight_sum += frame_weight;
        count += 1.0;
    }

    (weight_sum / count.max(1.0)).clamp(0.15, 1.0)
}

fn camera_view_direction(pose: crate::pipeline::sfm::CameraPose) -> [f32; 3] {
    let (sin_y, cos_y) = pose.yaw_radians.sin_cos();
    normalize3([sin_y, 0.0, cos_y.max(0.1)])
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::{
        BridgeEdgeCandidate, ComponentBridgeStats, DenseTsdfSupportGrid, TsdfOverlapFilter,
        append_tsdf_zero_crossing_surface, bridge_boundary_edges_near_endpoints,
        bridge_boundary_pressure_score, bridge_quad_quality, bridge_tsdf_supported_component_gaps,
        camera_z_buffer_visibility, dense_texture_occlusion_weight, dense_tsdf_projection_hint,
        dense_tsdf_surface_response, fill_bridge_endpoint_boundary_loops, mesh_boundary_edges,
        push_ranked_bridge_candidate, repair_low_visibility_texture_regions,
        retain_adaptive_surface_components, sample_density, texture_diagnostics,
    };
    use crate::mesh::{Mesh, Vertex};
    use crate::pipeline::sfm::{BoundingBox, CameraPose, DensePoint, SfmResult};

    fn dense_point(depth_variance: f32) -> DensePoint {
        DensePoint {
            position: [0.0, 0.0, 0.0],
            confidence: 0.8,
            supporting_views: 3,
            color: [0.6, 0.5, 0.4],
            normal_hint: [0.0, 0.0, 1.0],
            depth_variance,
            propagated_support_ratio: 0.0,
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
            dense_points: points,
            sparse_bounds: BoundingBox {
                min: [-1.0, -1.0, -1.0],
                max: [1.0, 1.0, 1.0],
            },
            point_count: 0,
            dense_point_count: 0,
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

    fn single_triangle_mesh() -> Mesh {
        Mesh {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [0.1, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                Vertex {
                    position: [0.0, 0.1, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            albedo_texture: None,
        }
    }

    fn two_panel_gap_mesh(gap: f32, flip_right_normal: bool) -> Mesh {
        let right_x = 0.10 + gap;
        let mut indices = vec![0, 1, 2, 1, 3, 2];
        if flip_right_normal {
            indices.extend_from_slice(&[4, 6, 5, 5, 6, 7]);
        } else {
            indices.extend_from_slice(&[4, 5, 6, 5, 7, 6]);
        }

        Mesh {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [0.10, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                Vertex {
                    position: [0.0, 0.10, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                Vertex {
                    position: [0.10, 0.10, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                Vertex {
                    position: [right_x, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [right_x + 0.10, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                Vertex {
                    position: [right_x, 0.10, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                Vertex {
                    position: [right_x + 0.10, 0.10, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
            ],
            indices,
            albedo_texture: None,
        }
    }

    fn bridge_support_grid() -> (SfmResult, DenseTsdfSupportGrid) {
        let points = vec![
            dense_point(0.01),
            DensePoint {
                position: [0.10, 0.05, 0.0],
                ..dense_point(0.01)
            },
            DensePoint {
                position: [0.12, 0.05, 0.0],
                ..dense_point(0.01)
            },
            DensePoint {
                position: [0.14, 0.05, 0.0],
                ..dense_point(0.01)
            },
        ];
        let mut sfm = sfm_with_dense_points(points);
        sfm.dense_depth_coverage = 0.7;
        sfm.track_consistency = 0.8;
        sfm.pose_stability = 0.9;
        let grid =
            DenseTsdfSupportGrid::from_sfm(&sfm, 18, [-0.05, -0.05, -0.08], [0.30, 0.16, 0.08])
                .expect("dense TSDF support grid should build");
        (sfm, grid)
    }

    #[test]
    fn tsdf_surface_response_prefers_surface_band() {
        let point = dense_point(0.02);
        let near_surface = dense_tsdf_surface_response([0.02, 0.01, 0.005], &point);
        let far_from_surface = dense_tsdf_surface_response([0.02, 0.01, 0.18], &point);

        assert!(near_surface > far_from_surface * 5.0);
    }

    #[test]
    fn tsdf_surface_response_penalizes_depth_variance() {
        let stable = dense_point(0.01);
        let uncertain = dense_point(0.28);
        let position = [0.01, 0.01, 0.0];

        assert!(
            dense_tsdf_surface_response(position, &stable)
                > dense_tsdf_surface_response(position, &uncertain)
        );
    }

    #[test]
    fn tsdf_projection_hint_points_toward_dense_surface() {
        let sfm = sfm_with_dense_points(vec![dense_point(0.02)]);
        let (direction, step, weight) = dense_tsdf_projection_hint([0.01, 0.01, 0.04], &sfm);

        assert!(direction[2] > 0.8);
        assert!(step > 0.0);
        assert!(weight > 0.0);
    }

    #[test]
    fn tsdf_projection_hint_downweights_uncertain_points() {
        let stable = sfm_with_dense_points(vec![dense_point(0.01)]);
        let uncertain = sfm_with_dense_points(vec![dense_point(0.30)]);
        let position = [0.01, 0.01, 0.04];

        let (_, _, stable_weight) = dense_tsdf_projection_hint(position, &stable);
        let (_, _, uncertain_weight) = dense_tsdf_projection_hint(position, &uncertain);

        assert!(stable_weight > uncertain_weight);
    }

    #[test]
    fn dense_tsdf_support_grid_prefers_near_surface_voxels() {
        let sfm = sfm_with_dense_points(vec![dense_point(0.01)]);
        let grid =
            DenseTsdfSupportGrid::from_sfm(&sfm, 18, [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25])
                .expect("dense TSDF support grid should build");

        let near_surface = grid.sample_surface_support([0.01, 0.01, 0.0]);
        let far_from_surface = grid.sample_surface_support([0.01, 0.01, 0.20]);

        assert!(near_surface > 0.0);
        assert!(near_surface > far_from_surface * 4.0);
    }

    #[test]
    fn tsdf_cube_continuity_prefers_connected_surface_regions() {
        let sfm = sfm_with_dense_points(vec![
            dense_point(0.01),
            DensePoint {
                position: [0.04, 0.0, 0.0],
                ..dense_point(0.01)
            },
            DensePoint {
                position: [0.0, 0.04, 0.0],
                ..dense_point(0.01)
            },
        ]);
        let grid =
            DenseTsdfSupportGrid::from_sfm(&sfm, 18, [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25])
                .expect("dense TSDF support grid should build");

        let surface_index = grid.point_to_index([0.0, 0.0, 0.0]);
        let connected = grid.cube_continuity_score(
            surface_index[0].saturating_sub(1),
            surface_index[1].saturating_sub(1),
            surface_index[2].saturating_sub(1),
        );
        let empty = grid.cube_continuity_score(0, 0, 0);

        assert!(connected > empty);
        assert!(connected > 0.05);
    }

    #[test]
    fn sample_density_uses_dense_tsdf_support_grid() {
        let sfm = sfm_with_dense_points(vec![dense_point(0.01)]);
        let grid =
            DenseTsdfSupportGrid::from_sfm(&sfm, 18, [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25])
                .expect("dense TSDF support grid should build");
        let position = [0.01, 0.01, 0.0];

        let without_grid = sample_density(position, &sfm, None);
        let with_grid = sample_density(position, &sfm, Some(&grid));

        assert!(with_grid > without_grid);
    }

    #[test]
    fn tsdf_zero_crossing_surface_appends_triangles() {
        let sfm = sfm_with_dense_points(vec![
            dense_point(0.01),
            DensePoint {
                position: [0.08, 0.0, 0.0],
                ..dense_point(0.01)
            },
            DensePoint {
                position: [0.0, 0.08, 0.0],
                ..dense_point(0.01)
            },
        ]);
        let grid =
            DenseTsdfSupportGrid::from_sfm(&sfm, 18, [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25])
                .expect("dense TSDF support grid should build");
        let mut mesh = Mesh::default();

        let stats = append_tsdf_zero_crossing_surface(&mut mesh, &grid, &sfm, [0.03, 0.03, 0.03]);

        assert!(stats.appended_triangles > 0);
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
    }

    #[test]
    fn tsdf_overlap_filter_rejects_duplicate_triangles() {
        let mesh = single_triangle_mesh();
        let filter = TsdfOverlapFilter::from_mesh(&mesh, [0.08, 0.08, 0.08]);

        assert!(filter.overlaps([
            [0.001, 0.001, 0.001],
            [0.101, 0.001, 0.001],
            [0.001, 0.101, 0.001],
        ]));
        assert!(!filter.overlaps([[0.4, 0.4, 0.0], [0.5, 0.4, 0.0], [0.4, 0.5, 0.0],]));
    }

    #[test]
    fn adaptive_surface_component_filter_removes_fragments() {
        let mut mesh = Mesh {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                Vertex {
                    position: [1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                Vertex {
                    position: [4.0, 4.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [4.1, 4.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                Vertex {
                    position: [4.0, 4.1, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 1, 3, 2, 4, 5, 6],
            albedo_texture: None,
        };
        let mut sfm = sfm_with_dense_points(vec![dense_point(0.01); 64]);
        sfm.dense_depth_coverage = 0.7;
        sfm.track_consistency = 0.9;
        sfm.pose_stability = 0.9;

        let stats = retain_adaptive_surface_components(&mut mesh, &sfm);

        assert_eq!(stats.before.component_count, 2);
        assert_eq!(stats.after.component_count, 1);
        assert_eq!(mesh.indices.len() / 3, 2);
    }

    #[test]
    fn tsdf_component_bridge_connects_narrow_supported_gap() {
        let (sfm, grid) = bridge_support_grid();
        let mut mesh = two_panel_gap_mesh(0.035, false);

        let stats =
            bridge_tsdf_supported_component_gaps(&mut mesh, &grid, &sfm, [0.03, 0.03, 0.03]);

        assert!(stats.appended_triangles > 0);
        assert_eq!(mesh.component_summary().component_count, 1);
        assert!(!stats.accepted_endpoint_positions.is_empty());
        assert!(stats.near_boundary_edges_after_bridge > 0);
    }

    #[test]
    fn bridge_boundary_pressure_counts_boundary_edges_near_endpoints() {
        let mesh = single_triangle_mesh();
        let stats = ComponentBridgeStats {
            accepted_endpoint_positions: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            ..ComponentBridgeStats::default()
        };

        let near_edges = bridge_boundary_edges_near_endpoints(&mesh, &stats);
        let pressure =
            bridge_boundary_pressure_score(near_edges, stats.accepted_endpoint_positions.len());

        assert!(near_edges > 0);
        assert!(pressure > 0.0);
    }

    #[test]
    fn bridge_endpoint_fill_closes_small_loop_near_accepted_endpoint() {
        let mut mesh = single_triangle_mesh();
        let before_boundary_edges = mesh_boundary_edges(&mesh).len();
        let stats = ComponentBridgeStats {
            accepted_endpoint_positions: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            ..ComponentBridgeStats::default()
        };
        let sfm = sfm_with_dense_points(vec![dense_point(0.01)]);

        let filled = fill_bridge_endpoint_boundary_loops(
            &mut mesh,
            &stats,
            &sfm,
            None,
            [0.03, 0.03, 0.03],
            1.0,
            1.0,
        );

        assert_eq!(filled.filled_loops, 1);
        assert_eq!(filled.appended_triangles, 3);
        assert!(mesh_boundary_edges(&mesh).len() < before_boundary_edges);
    }

    #[test]
    fn tsdf_component_bridge_rejects_wide_gap() {
        let (sfm, grid) = bridge_support_grid();
        let mut mesh = two_panel_gap_mesh(0.28, false);

        let stats =
            bridge_tsdf_supported_component_gaps(&mut mesh, &grid, &sfm, [0.03, 0.03, 0.03]);

        assert_eq!(stats.appended_triangles, 0);
        assert_eq!(mesh.component_summary().component_count, 2);
    }

    #[test]
    fn tsdf_component_bridge_rejects_opposed_normals() {
        let (sfm, grid) = bridge_support_grid();
        let mut mesh = two_panel_gap_mesh(0.035, true);

        let stats =
            bridge_tsdf_supported_component_gaps(&mut mesh, &grid, &sfm, [0.03, 0.03, 0.03]);

        assert_eq!(stats.appended_triangles, 0);
        assert_eq!(mesh.component_summary().component_count, 2);
    }

    #[test]
    fn ranked_bridge_candidates_keep_best_per_component_pair() {
        let mut candidates = Vec::new();
        push_ranked_bridge_candidate(&mut candidates, (0.20, (1, 2), 5, 6), 2);
        push_ranked_bridge_candidate(&mut candidates, (0.80, (1, 2), 1, 2), 2);
        push_ranked_bridge_candidate(&mut candidates, (0.40, (3, 4), 7, 8), 2);
        push_ranked_bridge_candidate(&mut candidates, (0.60, (1, 2), 3, 4), 2);

        let mut same_pair_scores = candidates
            .iter()
            .filter_map(|candidate| (candidate.1 == (1, 2)).then_some(candidate.0))
            .collect::<Vec<_>>();
        same_pair_scores.sort_by(|lhs, rhs| lhs.total_cmp(rhs));

        assert_eq!(same_pair_scores.len(), 2);
        assert_eq!(same_pair_scores, vec![0.60, 0.80]);
        assert!(candidates.iter().any(|candidate| candidate.1 == (3, 4)));
    }

    #[test]
    fn bridge_quad_quality_rejects_skinny_twisted_bridges() {
        let good_mesh = two_panel_gap_mesh(0.035, false);
        let good_left = BridgeEdgeCandidate {
            component: 0,
            a: 1,
            b: 3,
            midpoint: [0.10, 0.05, 0.0],
            tangent: [0.0, 1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
        };
        let good_right = BridgeEdgeCandidate {
            component: 1,
            a: 4,
            b: 6,
            midpoint: [0.135, 0.05, 0.0],
            tangent: [0.0, 1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
        };

        let bad_mesh = Mesh {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [0.50, 0.01, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [0.50, 0.0, 0.5],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
            ],
            indices: Vec::new(),
            albedo_texture: None,
        };
        let bad_left = BridgeEdgeCandidate {
            component: 0,
            a: 0,
            b: 1,
            midpoint: [0.5, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };
        let bad_right = BridgeEdgeCandidate {
            component: 1,
            a: 2,
            b: 3,
            midpoint: [0.5, 0.005, 0.25],
            tangent: [0.0, -0.02, 0.99],
            normal: [1.0, 0.0, 0.0],
        };

        assert!(bridge_quad_quality(&good_left, &good_right, &good_mesh) > 0.45);
        assert!(bridge_quad_quality(&bad_left, &bad_right, &bad_mesh) < 0.26);
    }

    #[test]
    fn dense_texture_occlusion_returns_neutral_without_dense_points() {
        let sfm = sfm_with_dense_points(Vec::new());

        let weight = dense_texture_occlusion_weight([0.0, 0.0, 0.25], [0.0, 0.0, 1.0], &sfm);

        assert!((weight - 1.0).abs() < 1e-6);
    }

    #[test]
    fn dense_texture_occlusion_preserves_near_surface_samples() {
        let sfm = sfm_with_dense_points(vec![dense_point(0.01)]);

        let weight = dense_texture_occlusion_weight([0.01, 0.01, 0.004], [0.0, 0.0, 1.0], &sfm);

        assert!(weight >= 0.98);
    }

    #[test]
    fn dense_texture_occlusion_downweights_hidden_samples() {
        let sfm = sfm_with_dense_points(vec![dense_point(0.01)]);

        let weight = dense_texture_occlusion_weight([0.01, 0.01, 0.18], [0.0, 0.0, 1.0], &sfm);

        assert!(weight < 0.7);
    }

    #[test]
    fn camera_z_buffer_visibility_downweights_hidden_projection_samples() {
        let foreground = dense_point(0.01);
        let mut sfm = sfm_with_dense_points(vec![foreground]);
        sfm.camera_poses = vec![CameraPose {
            translation: [0.0, 0.0, -0.25],
            yaw_radians: 0.0,
        }];

        let near = camera_z_buffer_visibility([0.0, 0.0, 0.01], 0.04, &sfm);
        let hidden = camera_z_buffer_visibility([0.0, 0.0, 0.24], 0.04, &sfm);

        assert!(near > 0.95);
        assert!(hidden < 0.65);
    }

    #[test]
    fn low_visibility_texture_repair_pulls_from_confident_neighbors() {
        let width = 3;
        let height = 3;
        let mut data = vec![0_u8; (width * height * 4) as usize];
        let mut weight = vec![0.9_f32; (width * height) as usize];
        let mut visibility = vec![0.9_f32; (width * height) as usize];
        let chart = vec![0_u8; (width * height) as usize];

        for idx in 0..(width * height) as usize {
            data[idx * 4] = 220;
            data[idx * 4 + 1] = 40;
            data[idx * 4 + 2] = 30;
            data[idx * 4 + 3] = 255;
        }
        let center = 4_usize;
        data[center * 4] = 20;
        data[center * 4 + 1] = 20;
        data[center * 4 + 2] = 20;
        weight[center] = 0.05;
        visibility[center] = 0.05;

        repair_low_visibility_texture_regions(
            &mut data,
            &weight,
            &visibility,
            &chart,
            width,
            height,
            1,
        );

        assert!(data[center * 4] > 20);
        assert!(data[center * 4] > data[center * 4 + 1]);
    }

    #[test]
    fn low_visibility_texture_repair_respects_chart_boundaries() {
        let width = 3;
        let height = 3;
        let mut data = vec![0_u8; (width * height * 4) as usize];
        let mut weight = vec![0.9_f32; (width * height) as usize];
        let mut visibility = vec![0.9_f32; (width * height) as usize];
        let mut chart = vec![1_u8; (width * height) as usize];

        for idx in 0..(width * height) as usize {
            data[idx * 4] = 230;
            data[idx * 4 + 1] = 40;
            data[idx * 4 + 2] = 30;
            data[idx * 4 + 3] = 255;
            chart[idx] = 2;
        }
        let center = 4_usize;
        data[center * 4] = 10;
        data[center * 4 + 1] = 120;
        data[center * 4 + 2] = 20;
        weight[center] = 0.04;
        visibility[center] = 0.04;
        chart[center] = 1;

        repair_low_visibility_texture_regions(
            &mut data,
            &weight,
            &visibility,
            &chart,
            width,
            height,
            1,
        );

        assert_eq!(data[center * 4], 10);
        assert_eq!(data[center * 4 + 1], 120);
    }

    #[test]
    fn texture_diagnostics_report_seams_and_chart_exposure() {
        let width = 4;
        let height = 2;
        let mut data = vec![0_u8; (width * height * 4) as usize];
        let weight = vec![1.0_f32; (width * height) as usize];
        let visibility = vec![0.8_f32; (width * height) as usize];
        let mut chart = vec![0_u8; (width * height) as usize];

        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let data_idx = idx * 4;
                if x < 2 {
                    data[data_idx] = 230;
                    data[data_idx + 1] = 220;
                    data[data_idx + 2] = 210;
                    chart[idx] = 0;
                } else {
                    data[data_idx] = 40;
                    data[data_idx + 1] = 50;
                    data[data_idx + 2] = 60;
                    chart[idx] = 1;
                }
                data[data_idx + 3] = 255;
            }
        }

        let diagnostics = texture_diagnostics(&data, &weight, &visibility, &chart, width, height);

        assert!(diagnostics.seam_color_delta > 0.55);
        assert!(diagnostics.chart_exposure_variance > 0.25);
        assert!((diagnostics.chart_coverage_ratio - (2.0 / 6.0)).abs() < 1e-6);
        assert_eq!(diagnostics.chart_stats.len(), 6);
        assert_eq!(diagnostics.chart_stats[0].texel_count, 4);
        assert!(diagnostics.chart_stats[0].mean_visibility > 0.75);
    }
}
