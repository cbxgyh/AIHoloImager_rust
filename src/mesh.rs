use crate::error::{Error, Result};
use image::codecs::png::PngEncoder;
use image::{ColorType, ImageEncoder};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Debug, Clone, Copy)]
struct AtlasRect {
    u0: f32,
    v0: f32,
    width: f32,
    height: f32,
}

#[derive(Debug, Clone, Default)]
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    pub data_rgba8: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub albedo_texture: Option<TextureImage>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ComponentSummary {
    pub component_count: usize,
    pub largest_component_triangles: usize,
    pub triangle_count: usize,
    pub largest_component_ratio: f32,
}

impl Mesh {
    pub fn uv_sphere(latitude_segments: usize, longitude_segments: usize, radius: f32) -> Self {
        let lat_segments = latitude_segments.max(3);
        let lon_segments = longitude_segments.max(3);

        let mut vertices = Vec::with_capacity((lat_segments + 1) * (lon_segments + 1));
        let mut indices = Vec::with_capacity(lat_segments * lon_segments * 6);

        for y in 0..=lat_segments {
            let v = y as f32 / lat_segments as f32;
            let theta = v * PI;

            for x in 0..=lon_segments {
                let u = x as f32 / lon_segments as f32;
                let phi = u * PI * 2.0;

                let normal = [
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ];

                vertices.push(Vertex {
                    position: [normal[0] * radius, normal[1] * radius, normal[2] * radius],
                    normal,
                    uv: [u, 1.0 - v],
                });
            }
        }

        let row = lon_segments + 1;
        for y in 0..lat_segments {
            for x in 0..lon_segments {
                let i0 = (y * row + x) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + row as u32;
                let i3 = i2 + 1;

                if y != 0 {
                    indices.extend_from_slice(&[i0, i2, i1]);
                }
                if y != lat_segments - 1 {
                    indices.extend_from_slice(&[i1, i2, i3]);
                }
            }
        }

        Self {
            vertices,
            indices,
            albedo_texture: None,
        }
    }

    pub fn translate(&mut self, offset: [f32; 3]) {
        for vertex in &mut self.vertices {
            vertex.position[0] += offset[0];
            vertex.position[1] += offset[1];
            vertex.position[2] += offset[2];
        }
    }

    pub fn scale(&mut self, factor: f32) {
        for vertex in &mut self.vertices {
            vertex.position[0] *= factor;
            vertex.position[1] *= factor;
            vertex.position[2] *= factor;
        }
    }

    pub fn scale_non_uniform(&mut self, factors: [f32; 3]) {
        for vertex in &mut self.vertices {
            vertex.position[0] *= factors[0];
            vertex.position[1] *= factors[1];
            vertex.position[2] *= factors[2];
        }
    }

    pub fn rotate_y(&mut self, radians: f32) {
        let (sin_y, cos_y) = radians.sin_cos();
        for vertex in &mut self.vertices {
            let x = vertex.position[0];
            let z = vertex.position[2];
            vertex.position[0] = x * cos_y - z * sin_y;
            vertex.position[2] = x * sin_y + z * cos_y;

            let nx = vertex.normal[0];
            let nz = vertex.normal[2];
            vertex.normal[0] = nx * cos_y - nz * sin_y;
            vertex.normal[2] = nx * sin_y + nz * cos_y;
        }
    }

    pub fn recompute_normals(&mut self) {
        for vertex in &mut self.vertices {
            vertex.normal = [0.0, 0.0, 0.0];
        }

        for triangle in self.indices.chunks_exact(3) {
            let ia = triangle[0] as usize;
            let ib = triangle[1] as usize;
            let ic = triangle[2] as usize;

            let a = self.vertices[ia].position;
            let b = self.vertices[ib].position;
            let c = self.vertices[ic].position;
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let normal = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];

            accumulate_normal(&mut self.vertices[ia].normal, normal);
            accumulate_normal(&mut self.vertices[ib].normal, normal);
            accumulate_normal(&mut self.vertices[ic].normal, normal);
        }

        for vertex in &mut self.vertices {
            vertex.normal = normalize(vertex.normal);
        }
    }

    pub fn regenerate_uvs_from_bounds(&mut self) {
        if self.vertices.is_empty() {
            return;
        }

        let min = position_min(self);
        let max = position_max(self);
        let span_x = (max[0] - min[0]).max(1e-5);
        let span_z = (max[2] - min[2]).max(1e-5);

        for vertex in &mut self.vertices {
            vertex.uv = [
                (vertex.position[0] - min[0]) / span_x,
                (vertex.position[2] - min[2]) / span_z,
            ];
        }
    }

    pub fn regenerate_uvs_box_projected(&mut self, padding: f32) {
        if self.vertices.is_empty() {
            return;
        }

        let min = position_min(self);
        let max = position_max(self);
        let span = [
            (max[0] - min[0]).max(1e-5),
            (max[1] - min[1]).max(1e-5),
            (max[2] - min[2]).max(1e-5),
        ];
        let mut weights = [1.0_f32; 6];
        for vertex in &self.vertices {
            let (face, _, _) = dominant_axis_projection(vertex.position, vertex.normal, min, span);
            weights[face] += 1.0;
        }
        let rects = compute_box_chart_rects(weights, padding);

        for vertex in &mut self.vertices {
            let (face, _, _) = dominant_axis_projection(vertex.position, vertex.normal, min, span);
            vertex.uv = atlas_uv_for_face(vertex.position, face, min, span, &rects);
        }
    }

    pub fn split_vertices_for_box_projection(&mut self, padding: f32) {
        if self.vertices.is_empty() || self.indices.is_empty() {
            return;
        }

        let min = position_min(self);
        let max = position_max(self);
        let span = [
            (max[0] - min[0]).max(1e-5),
            (max[1] - min[1]).max(1e-5),
            (max[2] - min[2]).max(1e-5),
        ];

        let original_vertices = self.vertices.clone();
        let original_indices = self.indices.clone();
        let mut split_vertices = Vec::with_capacity(original_vertices.len());
        let mut split_indices = Vec::with_capacity(original_indices.len());
        let mut remap: HashMap<(usize, usize), u32> = HashMap::new();
        let mut weights = [1.0_f32; 6];

        for triangle in original_indices.chunks_exact(3) {
            let a = original_vertices[triangle[0] as usize];
            let b = original_vertices[triangle[1] as usize];
            let c = original_vertices[triangle[2] as usize];
            let face_normal = triangle_normal(a.position, b.position, c.position);
            let (face, _, _) = dominant_axis_projection(a.position, face_normal, min, span);
            weights[face] += triangle_area(a.position, b.position, c.position).max(1e-4);
        }
        let rects = compute_box_chart_rects(weights, padding);

        for triangle in original_indices.chunks_exact(3) {
            let a = original_vertices[triangle[0] as usize];
            let b = original_vertices[triangle[1] as usize];
            let c = original_vertices[triangle[2] as usize];
            let face_normal = triangle_normal(a.position, b.position, c.position);
            let (face, _, _) = dominant_axis_projection(a.position, face_normal, min, span);

            for &index in triangle {
                let original_index = index as usize;
                let key = (original_index, face);
                let split_index = if let Some(&cached) = remap.get(&key) {
                    cached
                } else {
                    let mut vertex = original_vertices[original_index];
                    vertex.uv = atlas_uv_for_face(vertex.position, face, min, span, &rects);
                    let created = split_vertices.len() as u32;
                    split_vertices.push(vertex);
                    remap.insert(key, created);
                    created
                };
                split_indices.push(split_index);
            }
        }

        self.vertices = split_vertices;
        self.indices = split_indices;
        self.recompute_normals();
    }

    pub fn relax_positions(&mut self, iterations: usize, factor: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 || iterations == 0 {
            return;
        }

        let adjacency = build_vertex_adjacency(self);
        let factor = factor.clamp(0.0, 1.0);
        if factor <= 0.0 {
            return;
        }

        for _ in 0..iterations {
            let prev_positions: Vec<[f32; 3]> =
                self.vertices.iter().map(|vertex| vertex.position).collect();
            for (index, vertex) in self.vertices.iter_mut().enumerate() {
                let neighbors = &adjacency[index];
                if neighbors.is_empty() {
                    continue;
                }

                let mut average = [0.0_f32; 3];
                for &neighbor in neighbors {
                    average[0] += prev_positions[neighbor][0];
                    average[1] += prev_positions[neighbor][1];
                    average[2] += prev_positions[neighbor][2];
                }
                let inv = 1.0 / neighbors.len() as f32;
                average[0] *= inv;
                average[1] *= inv;
                average[2] *= inv;

                vertex.position[0] =
                    prev_positions[index][0] * (1.0 - factor) + average[0] * factor;
                vertex.position[1] =
                    prev_positions[index][1] * (1.0 - factor) + average[1] * factor;
                vertex.position[2] =
                    prev_positions[index][2] * (1.0 - factor) + average[2] * factor;
            }
        }

        self.recompute_normals();
    }

    pub fn taubin_smooth(&mut self, iterations: usize, lambda: f32, mu: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 || iterations == 0 {
            return;
        }

        let adjacency = build_vertex_adjacency(self);
        let lambda = lambda.clamp(0.0, 1.0);
        let mu = mu.clamp(-1.0, 0.0);
        if lambda <= 0.0 || mu >= 0.0 {
            return;
        }

        for _ in 0..iterations {
            apply_laplacian_step(&mut self.vertices, &adjacency, lambda);
            apply_laplacian_step(&mut self.vertices, &adjacency, mu);
        }

        self.recompute_normals();
    }

    pub fn taubin_smooth_feature_preserving(
        &mut self,
        iterations: usize,
        lambda: f32,
        mu: f32,
        normal_threshold: f32,
    ) {
        if self.vertices.len() < 3 || self.indices.len() < 3 || iterations == 0 {
            return;
        }

        let adjacency = build_vertex_adjacency(self);
        let lambda = lambda.clamp(0.0, 1.0);
        let mu = mu.clamp(-1.0, 0.0);
        let normal_threshold = normal_threshold.clamp(0.0, 1.0);
        if lambda <= 0.0 || mu >= 0.0 {
            return;
        }

        for _ in 0..iterations {
            apply_feature_preserving_laplacian_step(
                &mut self.vertices,
                &adjacency,
                lambda,
                normal_threshold,
            );
            self.recompute_normals();
            apply_feature_preserving_laplacian_step(
                &mut self.vertices,
                &adjacency,
                mu,
                normal_threshold,
            );
            self.recompute_normals();
        }
    }

    pub fn taubin_smooth_feature_preserving_protected(
        &mut self,
        iterations: usize,
        lambda: f32,
        mu: f32,
        normal_threshold: f32,
        boundary_preservation: f32,
    ) {
        if self.vertices.len() < 3 || self.indices.len() < 3 || iterations == 0 {
            return;
        }

        let adjacency = build_vertex_adjacency(self);
        let boundary_mask = boundary_vertex_mask(self);
        let thickness_hint = local_thickness_hint(self);
        let lambda = lambda.clamp(0.0, 1.0);
        let mu = mu.clamp(-1.0, 0.0);
        let normal_threshold = normal_threshold.clamp(0.0, 1.0);
        let boundary_preservation = boundary_preservation.clamp(0.0, 1.0);
        if lambda <= 0.0 || mu >= 0.0 {
            return;
        }

        for _ in 0..iterations {
            apply_feature_preserving_laplacian_step_protected(
                &mut self.vertices,
                &adjacency,
                &boundary_mask,
                &thickness_hint,
                lambda,
                normal_threshold,
                boundary_preservation,
            );
            self.recompute_normals();
            apply_feature_preserving_laplacian_step_protected(
                &mut self.vertices,
                &adjacency,
                &boundary_mask,
                &thickness_hint,
                mu,
                normal_threshold,
                boundary_preservation,
            );
            self.recompute_normals();
        }
    }

    pub fn subdivide_large_triangles(&mut self, max_edge_length: f32, max_area: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return;
        }

        let max_edge_length = max_edge_length.max(1e-5);
        let max_area = max_area.max(1e-8);
        let original_vertices = self.vertices.clone();
        let original_indices = self.indices.clone();
        let mut refined_vertices = original_vertices.clone();
        let mut refined_indices = Vec::with_capacity(original_indices.len() * 2);
        let mut midpoint_cache: HashMap<(u32, u32), u32> = HashMap::new();

        for triangle in original_indices.chunks_exact(3) {
            let ia = triangle[0];
            let ib = triangle[1];
            let ic = triangle[2];
            let a = original_vertices[ia as usize];
            let b = original_vertices[ib as usize];
            let c = original_vertices[ic as usize];
            let area = triangle_area(a.position, b.position, c.position);
            let ab = edge_length(a.position, b.position);
            let bc = edge_length(b.position, c.position);
            let ca = edge_length(c.position, a.position);

            if area <= max_area
                && ab <= max_edge_length
                && bc <= max_edge_length
                && ca <= max_edge_length
            {
                refined_indices.extend_from_slice(triangle);
                continue;
            }

            let iab = midpoint_index(&mut refined_vertices, &mut midpoint_cache, ia, ib);
            let ibc = midpoint_index(&mut refined_vertices, &mut midpoint_cache, ib, ic);
            let ica = midpoint_index(&mut refined_vertices, &mut midpoint_cache, ic, ia);

            refined_indices.extend_from_slice(&[ia, iab, ica]);
            refined_indices.extend_from_slice(&[iab, ib, ibc]);
            refined_indices.extend_from_slice(&[ica, ibc, ic]);
            refined_indices.extend_from_slice(&[iab, ibc, ica]);
        }

        self.vertices = refined_vertices;
        self.indices = refined_indices;
        self.recompute_normals();
    }

    pub fn fill_small_boundary_loops(
        &mut self,
        max_vertices: usize,
        max_perimeter: f32,
        max_area: f32,
    ) -> usize {
        if self.vertices.len() < 3 || self.indices.len() < 3 || max_vertices < 3 {
            return 0;
        }

        let loops = collect_boundary_loops(self);
        if loops.is_empty() {
            return 0;
        }

        let max_perimeter = max_perimeter.max(1e-5);
        let max_area = max_area.max(1e-8);
        let mut filled = 0usize;

        for loop_vertices in loops {
            if loop_vertices.len() < 3 || loop_vertices.len() > max_vertices {
                continue;
            }

            let Some(closure) = evaluate_boundary_loop_closure(
                &self.vertices,
                &loop_vertices,
                max_perimeter,
                max_area,
            ) else {
                continue;
            };
            if closure.quality < 0.38 || closure.area <= 1e-8 || closure.perimeter <= 1e-5 {
                continue;
            }

            let mut centroid_position = [0.0_f32; 3];
            let mut centroid_normal = [0.0_f32; 3];
            let mut centroid_uv = [0.0_f32; 2];
            for &index in &loop_vertices {
                let vertex = self.vertices[index as usize];
                centroid_position[0] += vertex.position[0];
                centroid_position[1] += vertex.position[1];
                centroid_position[2] += vertex.position[2];
                centroid_normal[0] += vertex.normal[0];
                centroid_normal[1] += vertex.normal[1];
                centroid_normal[2] += vertex.normal[2];
                centroid_uv[0] += vertex.uv[0];
                centroid_uv[1] += vertex.uv[1];
            }

            let inv = 1.0 / loop_vertices.len() as f32;
            centroid_position[0] = centroid_position[0] * inv * (1.0 - closure.quality)
                + closure.centroid[0] * closure.quality;
            centroid_position[1] = centroid_position[1] * inv * (1.0 - closure.quality)
                + closure.centroid[1] * closure.quality;
            centroid_position[2] = centroid_position[2] * inv * (1.0 - closure.quality)
                + closure.centroid[2] * closure.quality;
            centroid_uv[0] *= inv;
            centroid_uv[1] *= inv;
            centroid_normal = if vector_length(centroid_normal) > 1e-6 {
                normalize([
                    normalize(centroid_normal)[0] * (1.0 - closure.quality)
                        + closure.normal[0] * closure.quality,
                    normalize(centroid_normal)[1] * (1.0 - closure.quality)
                        + closure.normal[1] * closure.quality,
                    normalize(centroid_normal)[2] * (1.0 - closure.quality)
                        + closure.normal[2] * closure.quality,
                ])
            } else {
                closure.normal
            };
            centroid_position = optimize_loop_fill_center(
                &self.vertices,
                &loop_vertices,
                centroid_position,
                centroid_normal,
                closure.quality,
            );

            let center_index = self.vertices.len() as u32;
            self.vertices.push(Vertex {
                position: centroid_position,
                normal: centroid_normal,
                uv: centroid_uv,
            });

            for i in 0..loop_vertices.len() {
                let a = loop_vertices[i];
                let b = loop_vertices[(i + 1) % loop_vertices.len()];
                let normal = triangle_normal(
                    self.vertices[a as usize].position,
                    self.vertices[b as usize].position,
                    centroid_position,
                );
                if dot3(normal, centroid_normal) >= 0.0 {
                    self.indices.extend_from_slice(&[a, b, center_index]);
                } else {
                    self.indices.extend_from_slice(&[b, a, center_index]);
                }
            }

            filled += 1;
        }

        if filled > 0 {
            self.recompute_normals();
        }

        filled
    }

    pub fn stabilize_thin_shell_normals(&mut self, strength: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return;
        }

        let strength = strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            return;
        }

        self.recompute_normals();
        let thickness = local_thickness_hint(self);
        let min = position_min(self);
        let max = position_max(self);
        let span = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let diagonal = vector_length(span).max(1e-4);
        let target_thickness = (diagonal * 0.14).clamp(0.03, 0.24);
        let search_radius = target_thickness * 2.4;
        let prev_vertices = self.vertices.clone();

        for (index, vertex) in self.vertices.iter_mut().enumerate() {
            if thickness[index] >= 0.95 {
                continue;
            }

            let normal = normalize(prev_vertices[index].normal);
            let mut opposite = [0.0_f32; 3];
            let mut weight_sum = 0.0_f32;

            for (other_index, other) in prev_vertices.iter().enumerate() {
                if index == other_index {
                    continue;
                }

                let offset = [
                    other.position[0] - prev_vertices[index].position[0],
                    other.position[1] - prev_vertices[index].position[1],
                    other.position[2] - prev_vertices[index].position[2],
                ];
                let distance = vector_length(offset);
                if distance <= 1e-5 || distance > search_radius {
                    continue;
                }

                let other_normal = normalize(other.normal);
                let alignment = dot3(normal, other_normal);
                if alignment > -0.2 {
                    continue;
                }

                let along_normal = dot3(offset, normal).abs();
                let tangential_sq = (distance * distance - along_normal * along_normal).max(0.0);
                let tangential = tangential_sq.sqrt();
                if tangential > target_thickness {
                    continue;
                }

                let distance_weight = 1.0 / (1.0 + distance * 10.0);
                let opposition_weight = (-alignment).clamp(0.0, 1.0);
                let shell_weight = (1.0 - thickness[index]).clamp(0.0, 1.0);
                let weight = distance_weight * opposition_weight * shell_weight;
                opposite[0] += -other_normal[0] * weight;
                opposite[1] += -other_normal[1] * weight;
                opposite[2] += -other_normal[2] * weight;
                weight_sum += weight;
            }

            if weight_sum <= 1e-6 {
                continue;
            }

            opposite[0] /= weight_sum;
            opposite[1] /= weight_sum;
            opposite[2] /= weight_sum;
            let target = normalize([
                normal[0] * (1.0 - strength) + opposite[0] * strength,
                normal[1] * (1.0 - strength) + opposite[1] * strength,
                normal[2] * (1.0 - strength) + opposite[2] * strength,
            ]);
            vertex.normal = target;
        }
    }

    pub fn stabilize_thin_shell_midlines(&mut self, strength: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return;
        }

        let strength = strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            return;
        }

        self.recompute_normals();
        let thickness = local_thickness_hint(self);
        let min = position_min(self);
        let max = position_max(self);
        let span = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let diagonal = vector_length(span).max(1e-4);
        let target_thickness = (diagonal * 0.14).clamp(0.03, 0.24);
        let search_radius = target_thickness * 2.4;
        let prev_vertices = self.vertices.clone();

        for (index, vertex) in self.vertices.iter_mut().enumerate() {
            if thickness[index] >= 0.95 {
                continue;
            }

            let normal = normalize(prev_vertices[index].normal);
            let mut midline_target = [0.0_f32; 3];
            let mut weight_sum = 0.0_f32;

            for (other_index, other) in prev_vertices.iter().enumerate() {
                if index == other_index {
                    continue;
                }

                let offset = [
                    other.position[0] - prev_vertices[index].position[0],
                    other.position[1] - prev_vertices[index].position[1],
                    other.position[2] - prev_vertices[index].position[2],
                ];
                let distance = vector_length(offset);
                if distance <= 1e-5 || distance > search_radius {
                    continue;
                }

                let other_normal = normalize(other.normal);
                let alignment = dot3(normal, other_normal);
                if alignment > -0.2 {
                    continue;
                }

                let along_normal = dot3(offset, normal).abs();
                let tangential_sq = (distance * distance - along_normal * along_normal).max(0.0);
                let tangential = tangential_sq.sqrt();
                if tangential > target_thickness {
                    continue;
                }

                let midpoint = [
                    (prev_vertices[index].position[0] + other.position[0]) * 0.5,
                    (prev_vertices[index].position[1] + other.position[1]) * 0.5,
                    (prev_vertices[index].position[2] + other.position[2]) * 0.5,
                ];
                let distance_weight = 1.0 / (1.0 + distance * 10.0);
                let opposition_weight = (-alignment).clamp(0.0, 1.0);
                let shell_weight = (1.0 - thickness[index]).clamp(0.0, 1.0);
                let weight = distance_weight * opposition_weight * shell_weight;
                midline_target[0] += midpoint[0] * weight;
                midline_target[1] += midpoint[1] * weight;
                midline_target[2] += midpoint[2] * weight;
                weight_sum += weight;
            }

            if weight_sum <= 1e-6 {
                continue;
            }

            midline_target[0] /= weight_sum;
            midline_target[1] /= weight_sum;
            midline_target[2] /= weight_sum;
            let shell_strength = strength * (1.0 - thickness[index]).clamp(0.0, 1.0);
            vertex.position[0] = prev_vertices[index].position[0] * (1.0 - shell_strength)
                + midline_target[0] * shell_strength;
            vertex.position[1] = prev_vertices[index].position[1] * (1.0 - shell_strength)
                + midline_target[1] * shell_strength;
            vertex.position[2] = prev_vertices[index].position[2] * (1.0 - shell_strength)
                + midline_target[2] * shell_strength;
        }

        self.recompute_normals();
    }

    pub fn equalize_thin_shell_thickness(&mut self, strength: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return;
        }

        let strength = strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            return;
        }

        self.recompute_normals();
        let thickness = local_thickness_hint(self);
        let min = position_min(self);
        let max = position_max(self);
        let span = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let diagonal = vector_length(span).max(1e-4);
        let target_thickness = (diagonal * 0.14).clamp(0.03, 0.24);
        let search_radius = target_thickness * 2.4;
        let prev_vertices = self.vertices.clone();

        for (index, vertex) in self.vertices.iter_mut().enumerate() {
            if thickness[index] >= 0.95 {
                continue;
            }

            let normal = normalize(prev_vertices[index].normal);
            let mut desired_position = prev_vertices[index].position;
            let mut weight_sum = 0.0_f32;

            for (other_index, other) in prev_vertices.iter().enumerate() {
                if index == other_index {
                    continue;
                }

                let offset = [
                    other.position[0] - prev_vertices[index].position[0],
                    other.position[1] - prev_vertices[index].position[1],
                    other.position[2] - prev_vertices[index].position[2],
                ];
                let distance = vector_length(offset);
                if distance <= 1e-5 || distance > search_radius {
                    continue;
                }

                let other_normal = normalize(other.normal);
                let alignment = dot3(normal, other_normal);
                if alignment > -0.2 {
                    continue;
                }

                let signed_gap = dot3(offset, normal);
                let along_normal = signed_gap.abs();
                let tangential_sq = (distance * distance - along_normal * along_normal).max(0.0);
                let tangential = tangential_sq.sqrt();
                if tangential > target_thickness {
                    continue;
                }

                let desired_gap = target_thickness * 0.5;
                let correction = (desired_gap - along_normal) * signed_gap.signum();
                let target = [
                    prev_vertices[index].position[0] - normal[0] * correction,
                    prev_vertices[index].position[1] - normal[1] * correction,
                    prev_vertices[index].position[2] - normal[2] * correction,
                ];
                let distance_weight = 1.0 / (1.0 + distance * 10.0);
                let opposition_weight = (-alignment).clamp(0.0, 1.0);
                let shell_weight = (1.0 - thickness[index]).clamp(0.0, 1.0);
                let weight = distance_weight * opposition_weight * shell_weight;
                desired_position[0] += target[0] * weight;
                desired_position[1] += target[1] * weight;
                desired_position[2] += target[2] * weight;
                weight_sum += weight;
            }

            if weight_sum <= 1e-6 {
                continue;
            }

            desired_position[0] /= 1.0 + weight_sum;
            desired_position[1] /= 1.0 + weight_sum;
            desired_position[2] /= 1.0 + weight_sum;
            let shell_strength = strength * (1.0 - thickness[index]).clamp(0.0, 1.0);
            vertex.position[0] = prev_vertices[index].position[0] * (1.0 - shell_strength)
                + desired_position[0] * shell_strength;
            vertex.position[1] = prev_vertices[index].position[1] * (1.0 - shell_strength)
                + desired_position[1] * shell_strength;
            vertex.position[2] = prev_vertices[index].position[2] * (1.0 - shell_strength)
                + desired_position[2] * shell_strength;
        }

        self.recompute_normals();
    }

    pub fn round_boundary_rims(&mut self, position_strength: f32, normal_strength: f32) -> usize {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return 0;
        }

        let position_strength = position_strength.clamp(0.0, 1.0);
        let normal_strength = normal_strength.clamp(0.0, 1.0);
        if position_strength <= 0.0 && normal_strength <= 0.0 {
            return 0;
        }

        self.recompute_normals();
        let loops = collect_boundary_loops(self);
        if loops.is_empty() {
            return 0;
        }

        let prev_vertices = self.vertices.clone();
        let mut touched = vec![false; self.vertices.len()];
        let mut loop_count = 0usize;

        for loop_vertices in loops {
            if loop_vertices.len() < 3 {
                continue;
            }

            let loop_normal = normalize(polygon_newell_normal(&prev_vertices, &loop_vertices));
            let centroid = polygon_centroid(&prev_vertices, &loop_vertices);
            loop_count += 1;

            for i in 0..loop_vertices.len() {
                let current_index = loop_vertices[i] as usize;
                let prev_index =
                    loop_vertices[(i + loop_vertices.len() - 1) % loop_vertices.len()] as usize;
                let next_index = loop_vertices[(i + 1) % loop_vertices.len()] as usize;
                let current = prev_vertices[current_index];
                let prev = prev_vertices[prev_index];
                let next = prev_vertices[next_index];

                if position_strength > 0.0 {
                    let neighbor_average = [
                        (prev.position[0] + next.position[0]) * 0.5,
                        (prev.position[1] + next.position[1]) * 0.5,
                        (prev.position[2] + next.position[2]) * 0.5,
                    ];
                    let mut delta = [
                        neighbor_average[0] - current.position[0],
                        neighbor_average[1] - current.position[1],
                        neighbor_average[2] - current.position[2],
                    ];
                    let planar_delta = dot3(delta, loop_normal);
                    delta[0] -= loop_normal[0] * planar_delta;
                    delta[1] -= loop_normal[1] * planar_delta;
                    delta[2] -= loop_normal[2] * planar_delta;

                    let mut inward = [
                        centroid[0] - current.position[0],
                        centroid[1] - current.position[1],
                        centroid[2] - current.position[2],
                    ];
                    let planar_inward = dot3(inward, loop_normal);
                    inward[0] -= loop_normal[0] * planar_inward;
                    inward[1] -= loop_normal[1] * planar_inward;
                    inward[2] -= loop_normal[2] * planar_inward;

                    let target = [
                        current.position[0] + delta[0] * 0.75 + inward[0] * 0.10,
                        current.position[1] + delta[1] * 0.75 + inward[1] * 0.10,
                        current.position[2] + delta[2] * 0.75 + inward[2] * 0.10,
                    ];
                    self.vertices[current_index].position[0] = current.position[0]
                        * (1.0 - position_strength)
                        + target[0] * position_strength;
                    self.vertices[current_index].position[1] = current.position[1]
                        * (1.0 - position_strength)
                        + target[1] * position_strength;
                    self.vertices[current_index].position[2] = current.position[2]
                        * (1.0 - position_strength)
                        + target[2] * position_strength;
                }

                if normal_strength > 0.0 {
                    let tangent = normalize([
                        next.position[0] - prev.position[0],
                        next.position[1] - prev.position[1],
                        next.position[2] - prev.position[2],
                    ]);
                    let mut rim_normal = normalize(cross3(loop_normal, tangent));
                    if dot3(rim_normal, current.normal) < 0.0 {
                        rim_normal = [-rim_normal[0], -rim_normal[1], -rim_normal[2]];
                    }

                    let neighbor_normal = normalize([
                        prev.normal[0] + next.normal[0],
                        prev.normal[1] + next.normal[1],
                        prev.normal[2] + next.normal[2],
                    ]);
                    let target_normal = normalize([
                        current.normal[0] * 0.55 + neighbor_normal[0] * 0.30 + rim_normal[0] * 0.15,
                        current.normal[1] * 0.55 + neighbor_normal[1] * 0.30 + rim_normal[1] * 0.15,
                        current.normal[2] * 0.55 + neighbor_normal[2] * 0.30 + rim_normal[2] * 0.15,
                    ]);
                    self.vertices[current_index].normal = normalize([
                        current.normal[0] * (1.0 - normal_strength)
                            + target_normal[0] * normal_strength,
                        current.normal[1] * (1.0 - normal_strength)
                            + target_normal[1] * normal_strength,
                        current.normal[2] * (1.0 - normal_strength)
                            + target_normal[2] * normal_strength,
                    ]);
                }

                touched[current_index] = true;
            }
        }

        if touched.iter().any(|flag| *flag) {
            self.recompute_normals();
        }

        loop_count
    }

    pub fn regularize_boundary_loop_sections(
        &mut self,
        position_strength: f32,
        normal_strength: f32,
    ) -> usize {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return 0;
        }

        let position_strength = position_strength.clamp(0.0, 1.0);
        let normal_strength = normal_strength.clamp(0.0, 1.0);
        if position_strength <= 0.0 && normal_strength <= 0.0 {
            return 0;
        }

        self.recompute_normals();
        let loops = collect_boundary_loops(self);
        if loops.is_empty() {
            return 0;
        }

        let prev_vertices = self.vertices.clone();
        let mut touched = vec![false; self.vertices.len()];
        let mut loop_count = 0usize;

        for loop_vertices in loops {
            if loop_vertices.len() < 3 {
                continue;
            }

            let raw_normal = polygon_newell_normal(&prev_vertices, &loop_vertices);
            if vector_length(raw_normal) <= 1e-6 {
                continue;
            }
            let loop_normal = normalize(raw_normal);
            let centroid = polygon_centroid(&prev_vertices, &loop_vertices);
            let Some((basis_x, basis_y)) =
                boundary_loop_basis(&prev_vertices, &loop_vertices, centroid, loop_normal)
            else {
                continue;
            };

            let mut planar_offsets = Vec::with_capacity(loop_vertices.len());
            let mut radii = Vec::with_capacity(loop_vertices.len());
            let mut mean_radius = 0.0_f32;
            for &index in &loop_vertices {
                let position = prev_vertices[index as usize].position;
                let planar = project_to_loop_plane(position, centroid, loop_normal);
                let radius = vector_length(planar);
                planar_offsets.push(planar);
                radii.push(radius);
                mean_radius += radius;
            }
            mean_radius /= loop_vertices.len() as f32;
            if mean_radius <= 1e-5 {
                continue;
            }

            loop_count += 1;
            for i in 0..loop_vertices.len() {
                let current_index = loop_vertices[i] as usize;
                let prev_index = (i + loop_vertices.len() - 1) % loop_vertices.len();
                let next_index = (i + 1) % loop_vertices.len();
                let current = prev_vertices[current_index];
                let current_planar = planar_offsets[i];
                let current_radius = radii[i];

                let radial_direction = if current_radius > 1e-5 {
                    [
                        current_planar[0] / current_radius,
                        current_planar[1] / current_radius,
                        current_planar[2] / current_radius,
                    ]
                } else {
                    basis_x
                };
                let neighbor_radius = (radii[prev_index] + radii[next_index]) * 0.5;
                let target_radius =
                    current_radius * 0.35 + neighbor_radius * 0.35 + mean_radius * 0.30;

                if position_strength > 0.0 {
                    let current_u = dot3(current_planar, basis_x);
                    let current_v = dot3(current_planar, basis_y);
                    let angle = current_v.atan2(current_u);
                    let smoothed_angle = {
                        let prev_planar = planar_offsets[prev_index];
                        let next_planar = planar_offsets[next_index];
                        let prev_angle =
                            dot3(prev_planar, basis_y).atan2(dot3(prev_planar, basis_x));
                        let next_angle =
                            dot3(next_planar, basis_y).atan2(dot3(next_planar, basis_x));
                        let neighbor_direction = [
                            angle.cos() + prev_angle.cos() * 0.2 + next_angle.cos() * 0.2,
                            angle.sin() + prev_angle.sin() * 0.2 + next_angle.sin() * 0.2,
                        ];
                        neighbor_direction[1].atan2(neighbor_direction[0])
                    };
                    let smoothed_direction = normalize([
                        basis_x[0] * smoothed_angle.cos() + basis_y[0] * smoothed_angle.sin(),
                        basis_x[1] * smoothed_angle.cos() + basis_y[1] * smoothed_angle.sin(),
                        basis_x[2] * smoothed_angle.cos() + basis_y[2] * smoothed_angle.sin(),
                    ]);
                    let blended_direction = normalize([
                        radial_direction[0] * 0.75 + smoothed_direction[0] * 0.25,
                        radial_direction[1] * 0.75 + smoothed_direction[1] * 0.25,
                        radial_direction[2] * 0.75 + smoothed_direction[2] * 0.25,
                    ]);
                    let target_position = [
                        centroid[0] + blended_direction[0] * target_radius,
                        centroid[1] + blended_direction[1] * target_radius,
                        centroid[2] + blended_direction[2] * target_radius,
                    ];
                    self.vertices[current_index].position[0] = current.position[0]
                        * (1.0 - position_strength)
                        + target_position[0] * position_strength;
                    self.vertices[current_index].position[1] = current.position[1]
                        * (1.0 - position_strength)
                        + target_position[1] * position_strength;
                    self.vertices[current_index].position[2] = current.position[2]
                        * (1.0 - position_strength)
                        + target_position[2] * position_strength;
                }

                if normal_strength > 0.0 {
                    let prev_planar = planar_offsets[prev_index];
                    let next_planar = planar_offsets[next_index];
                    let tangent = normalize([
                        next_planar[0] - prev_planar[0],
                        next_planar[1] - prev_planar[1],
                        next_planar[2] - prev_planar[2],
                    ]);
                    let mut section_normal = normalize(cross3(loop_normal, tangent));
                    if dot3(section_normal, radial_direction) < 0.0 {
                        section_normal =
                            [-section_normal[0], -section_normal[1], -section_normal[2]];
                    }
                    let neighbor_normal = normalize([
                        prev_vertices[loop_vertices[prev_index] as usize].normal[0]
                            + prev_vertices[loop_vertices[next_index] as usize].normal[0],
                        prev_vertices[loop_vertices[prev_index] as usize].normal[1]
                            + prev_vertices[loop_vertices[next_index] as usize].normal[1],
                        prev_vertices[loop_vertices[prev_index] as usize].normal[2]
                            + prev_vertices[loop_vertices[next_index] as usize].normal[2],
                    ]);
                    let target_normal = normalize([
                        current.normal[0] * 0.45
                            + neighbor_normal[0] * 0.25
                            + radial_direction[0] * 0.20
                            + section_normal[0] * 0.10,
                        current.normal[1] * 0.45
                            + neighbor_normal[1] * 0.25
                            + radial_direction[1] * 0.20
                            + section_normal[1] * 0.10,
                        current.normal[2] * 0.45
                            + neighbor_normal[2] * 0.25
                            + radial_direction[2] * 0.20
                            + section_normal[2] * 0.10,
                    ]);
                    self.vertices[current_index].normal = normalize([
                        current.normal[0] * (1.0 - normal_strength)
                            + target_normal[0] * normal_strength,
                        current.normal[1] * (1.0 - normal_strength)
                            + target_normal[1] * normal_strength,
                        current.normal[2] * (1.0 - normal_strength)
                            + target_normal[2] * normal_strength,
                    ]);
                }

                touched[current_index] = true;
            }
        }

        if touched.iter().any(|flag| *flag) {
            self.recompute_normals();
        }

        loop_count
    }

    pub fn stabilize_boundary_loop_shell_sections(
        &mut self,
        position_strength: f32,
        normal_strength: f32,
    ) -> usize {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return 0;
        }

        let position_strength = position_strength.clamp(0.0, 1.0);
        let normal_strength = normal_strength.clamp(0.0, 1.0);
        if position_strength <= 0.0 && normal_strength <= 0.0 {
            return 0;
        }

        self.recompute_normals();
        let loops = collect_boundary_loops(self);
        if loops.is_empty() {
            return 0;
        }

        let thickness = local_thickness_hint(self);
        let min = position_min(self);
        let max = position_max(self);
        let span = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let diagonal = vector_length(span).max(1e-4);
        let target_thickness = (diagonal * 0.14).clamp(0.03, 0.24);
        let search_radius = target_thickness * 2.4;
        let prev_vertices = self.vertices.clone();
        let mut touched = vec![false; self.vertices.len()];
        let mut loop_count = 0usize;

        for loop_vertices in loops {
            if loop_vertices.len() < 3 {
                continue;
            }

            let raw_normal = polygon_newell_normal(&prev_vertices, &loop_vertices);
            if vector_length(raw_normal) <= 1e-6 {
                continue;
            }
            let loop_normal = normalize(raw_normal);
            let centroid = polygon_centroid(&prev_vertices, &loop_vertices);
            let Some((basis_x, _basis_y)) =
                boundary_loop_basis(&prev_vertices, &loop_vertices, centroid, loop_normal)
            else {
                continue;
            };

            let mut planar_offsets = Vec::with_capacity(loop_vertices.len());
            for &index in &loop_vertices {
                planar_offsets.push(project_to_loop_plane(
                    prev_vertices[index as usize].position,
                    centroid,
                    loop_normal,
                ));
            }

            let mut partner_midpoints = vec![None; loop_vertices.len()];
            let mut partner_directions = vec![[0.0_f32; 3]; loop_vertices.len()];
            let mut partner_section_normals = vec![[0.0_f32; 3]; loop_vertices.len()];
            let mut partner_gaps = vec![0.0_f32; loop_vertices.len()];
            let mut partner_quality = vec![0.0_f32; loop_vertices.len()];
            let mut matched = 0usize;
            let mut mean_gap = 0.0_f32;
            let mut mean_quality = 0.0_f32;

            for i in 0..loop_vertices.len() {
                let current_index = loop_vertices[i] as usize;
                if thickness[current_index] >= 0.92 {
                    continue;
                }

                let current = prev_vertices[current_index];
                let prev_planar =
                    planar_offsets[(i + loop_vertices.len() - 1) % loop_vertices.len()];
                let next_planar = planar_offsets[(i + 1) % loop_vertices.len()];
                let current_planar = planar_offsets[i];
                let current_radius = vector_length(current_planar);
                let radial_direction = if current_radius > 1e-5 {
                    [
                        current_planar[0] / current_radius,
                        current_planar[1] / current_radius,
                        current_planar[2] / current_radius,
                    ]
                } else {
                    basis_x
                };
                let tangent = normalize([
                    next_planar[0] - prev_planar[0],
                    next_planar[1] - prev_planar[1],
                    next_planar[2] - prev_planar[2],
                ]);
                let mut section_normal = normalize(cross3(loop_normal, tangent));
                if dot3(section_normal, radial_direction) < 0.0 {
                    section_normal = [-section_normal[0], -section_normal[1], -section_normal[2]];
                }

                let Some(partner) = find_boundary_shell_partner(
                    &prev_vertices,
                    &thickness,
                    current_index,
                    current.normal,
                    tangent,
                    target_thickness,
                    search_radius,
                ) else {
                    continue;
                };

                if partner.quality < 0.28 {
                    continue;
                }

                let gap_direction = if dot3(partner.direction, current.normal) >= 0.0 {
                    partner.direction
                } else {
                    [
                        -partner.direction[0],
                        -partner.direction[1],
                        -partner.direction[2],
                    ]
                };
                let partner_vertex = prev_vertices[partner.index];
                let half_gap = partner.gap.max(
                    dot3(
                        [
                            partner_vertex.position[0] - partner.midpoint[0],
                            partner_vertex.position[1] - partner.midpoint[1],
                            partner_vertex.position[2] - partner.midpoint[2],
                        ],
                        gap_direction,
                    )
                    .abs(),
                );

                if half_gap <= 1e-5 {
                    continue;
                }

                partner_midpoints[i] = Some(partner.midpoint);
                partner_directions[i] = gap_direction;
                partner_section_normals[i] = section_normal;
                partner_gaps[i] = half_gap;
                partner_quality[i] = partner.quality;
                mean_gap += half_gap;
                mean_quality += partner.quality;
                matched += 1;
            }

            if matched == 0 {
                continue;
            }

            mean_gap /= matched as f32;
            mean_quality /= matched as f32;
            if mean_quality < 0.34 {
                continue;
            }
            loop_count += 1;

            for i in 0..loop_vertices.len() {
                let current_index = loop_vertices[i] as usize;
                let Some(midpoint) = partner_midpoints[i] else {
                    continue;
                };

                let current = prev_vertices[current_index];
                let direction = partner_directions[i];
                let _neighbor_gap = neighboring_loop_gap(&partner_gaps, &partner_midpoints, i);
                let target_gap = mean_gap;
                let shell_weight = (1.0 - thickness[current_index]).clamp(0.0, 1.0);
                let quality_weight = ((partner_quality[i] + mean_quality) * 0.5).clamp(0.0, 1.0);

                if position_strength > 0.0 {
                    let target_position = [
                        midpoint[0] + direction[0] * target_gap,
                        midpoint[1] + direction[1] * target_gap,
                        midpoint[2] + direction[2] * target_gap,
                    ];
                    let total_strength =
                        position_strength * (0.25 + shell_weight * 0.75) * quality_weight;
                    self.vertices[current_index].position[0] = current.position[0]
                        * (1.0 - total_strength)
                        + target_position[0] * total_strength;
                    self.vertices[current_index].position[1] = current.position[1]
                        * (1.0 - total_strength)
                        + target_position[1] * total_strength;
                    self.vertices[current_index].position[2] = current.position[2]
                        * (1.0 - total_strength)
                        + target_position[2] * total_strength;
                }

                if normal_strength > 0.0 {
                    let section_normal = partner_section_normals[i];
                    let target_normal = normalize([
                        current.normal[0] * 0.45
                            + direction[0] * 0.30
                            + section_normal[0] * 0.15
                            + loop_normal[0] * 0.10,
                        current.normal[1] * 0.45
                            + direction[1] * 0.30
                            + section_normal[1] * 0.15
                            + loop_normal[1] * 0.10,
                        current.normal[2] * 0.45
                            + direction[2] * 0.30
                            + section_normal[2] * 0.15
                            + loop_normal[2] * 0.10,
                    ]);
                    let total_strength =
                        normal_strength * (0.25 + shell_weight * 0.75) * quality_weight;
                    self.vertices[current_index].normal = normalize([
                        current.normal[0] * (1.0 - total_strength)
                            + target_normal[0] * total_strength,
                        current.normal[1] * (1.0 - total_strength)
                            + target_normal[1] * total_strength,
                        current.normal[2] * (1.0 - total_strength)
                            + target_normal[2] * total_strength,
                    ]);
                }

                touched[current_index] = true;
            }
        }

        if touched.iter().any(|flag| *flag) {
            self.recompute_normals();
        }

        loop_count
    }

    pub fn propagate_boundary_shell_transition(
        &mut self,
        position_strength: f32,
        normal_strength: f32,
        rings: usize,
    ) -> usize {
        if self.vertices.len() < 3 || self.indices.len() < 3 || rings == 0 {
            return 0;
        }

        let position_strength = position_strength.clamp(0.0, 1.0);
        let normal_strength = normal_strength.clamp(0.0, 1.0);
        if position_strength <= 0.0 && normal_strength <= 0.0 {
            return 0;
        }

        self.recompute_normals();
        let boundary_mask = boundary_vertex_mask(self);
        if !boundary_mask.iter().any(|is_boundary| *is_boundary) {
            return 0;
        }

        let adjacency = build_vertex_adjacency(self);
        let thickness = local_thickness_hint(self);
        let prev_vertices = self.vertices.clone();
        let ring_distance = boundary_ring_distance(&adjacency, &boundary_mask, rings);
        let transition_quality = boundary_shell_transition_quality(
            &prev_vertices,
            &adjacency,
            &boundary_mask,
            &thickness,
        );
        let mut touched = 0usize;

        for (index, steps) in ring_distance.iter().enumerate() {
            let Some(step) = *steps else {
                continue;
            };
            if step == 0 || step > rings {
                continue;
            }
            if thickness[index] >= 0.96 {
                continue;
            }

            let falloff = 1.0 - (step as f32 / (rings as f32 + 1.0));
            let shell_weight = (1.0 - thickness[index]).clamp(0.0, 1.0);
            let quality_weight = transition_quality[index];
            if quality_weight < 0.18 {
                continue;
            }
            let total_position_strength =
                position_strength * falloff * shell_weight * quality_weight;
            let total_normal_strength = normal_strength * falloff * shell_weight * quality_weight;
            if total_position_strength <= 1e-6 && total_normal_strength <= 1e-6 {
                continue;
            }

            let current = prev_vertices[index];
            let neighbors = &adjacency[index];
            if neighbors.is_empty() {
                continue;
            }

            let mut position_target = current.position;
            let mut normal_target = current.normal;
            let mut weight_sum = 0.0_f32;
            for &neighbor in neighbors {
                let Some(neighbor_step) = ring_distance[neighbor] else {
                    continue;
                };
                if neighbor_step >= step {
                    continue;
                }

                let neighbor_vertex = prev_vertices[neighbor];
                let offset = [
                    neighbor_vertex.position[0] - current.position[0],
                    neighbor_vertex.position[1] - current.position[1],
                    neighbor_vertex.position[2] - current.position[2],
                ];
                let distance = vector_length(offset).max(1e-5);
                let direction_alignment =
                    dot3(normalize(current.normal), normalize(neighbor_vertex.normal))
                        .clamp(-1.0, 1.0);
                let thickness_weight =
                    (1.0 - ((thickness[index] + thickness[neighbor]) * 0.5)).clamp(0.0, 1.0);
                let ring_weight = 1.0 / (1.0 + neighbor_step as f32);
                let spatial_weight = 1.0 / (1.0 + distance * 10.0);
                let normal_weight = ((direction_alignment + 1.0) * 0.5).clamp(0.1, 1.0);
                let weight = thickness_weight * ring_weight * spatial_weight * normal_weight;

                position_target[0] += neighbor_vertex.position[0] * weight;
                position_target[1] += neighbor_vertex.position[1] * weight;
                position_target[2] += neighbor_vertex.position[2] * weight;
                normal_target[0] += neighbor_vertex.normal[0] * weight;
                normal_target[1] += neighbor_vertex.normal[1] * weight;
                normal_target[2] += neighbor_vertex.normal[2] * weight;
                weight_sum += weight;
            }

            if weight_sum <= 1e-6 {
                continue;
            }

            position_target[0] /= 1.0 + weight_sum;
            position_target[1] /= 1.0 + weight_sum;
            position_target[2] /= 1.0 + weight_sum;
            normal_target = normalize(normal_target);

            if total_position_strength > 1e-6 {
                self.vertices[index].position[0] = current.position[0]
                    * (1.0 - total_position_strength)
                    + position_target[0] * total_position_strength;
                self.vertices[index].position[1] = current.position[1]
                    * (1.0 - total_position_strength)
                    + position_target[1] * total_position_strength;
                self.vertices[index].position[2] = current.position[2]
                    * (1.0 - total_position_strength)
                    + position_target[2] * total_position_strength;
            }

            if total_normal_strength > 1e-6 {
                self.vertices[index].normal = normalize([
                    current.normal[0] * (1.0 - total_normal_strength)
                        + normal_target[0] * total_normal_strength,
                    current.normal[1] * (1.0 - total_normal_strength)
                        + normal_target[1] * total_normal_strength,
                    current.normal[2] * (1.0 - total_normal_strength)
                        + normal_target[2] * total_normal_strength,
                ]);
            }

            touched += 1;
        }

        if touched > 0 {
            self.recompute_normals();
        }

        touched
    }

    pub fn remove_small_triangles(&mut self, min_area: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return;
        }

        let min_area = min_area.max(0.0);
        let mut filtered = Vec::with_capacity(self.indices.len());
        for triangle in self.indices.chunks_exact(3) {
            let ia = triangle[0] as usize;
            let ib = triangle[1] as usize;
            let ic = triangle[2] as usize;
            if ia == ib || ib == ic || ia == ic {
                continue;
            }

            let area = triangle_area(
                self.vertices[ia].position,
                self.vertices[ib].position,
                self.vertices[ic].position,
            );
            if area >= min_area {
                filtered.extend_from_slice(triangle);
            }
        }

        self.indices = filtered;
        self.compact_vertices();
        self.recompute_normals();
    }

    pub fn retain_significant_components(&mut self, min_triangles: usize, min_ratio: f32) {
        if self.vertices.len() < 3 || self.indices.len() < 3 {
            return;
        }

        let component_ids = triangle_components(self);
        if component_ids.is_empty() {
            return;
        }

        let component_count = component_ids.iter().copied().max().unwrap_or(0) + 1;
        let mut sizes = vec![0usize; component_count];
        for &component in &component_ids {
            sizes[component] += 1;
        }

        let largest = sizes.iter().copied().max().unwrap_or(0);
        if largest == 0 {
            self.indices.clear();
            self.vertices.clear();
            return;
        }

        let min_triangles = min_triangles.max(1);
        let min_ratio = min_ratio.clamp(0.0, 1.0);
        let mut filtered = Vec::with_capacity(self.indices.len());
        for (triangle_index, triangle) in self.indices.chunks_exact(3).enumerate() {
            let size = sizes[component_ids[triangle_index]];
            if size >= min_triangles && (size as f32) / (largest as f32) >= min_ratio {
                filtered.extend_from_slice(triangle);
            }
        }

        self.indices = filtered;
        self.compact_vertices();
        self.recompute_normals();
    }

    pub fn component_summary(&self) -> ComponentSummary {
        let component_ids = triangle_components(self);
        if component_ids.is_empty() {
            return ComponentSummary::default();
        }

        let component_count = component_ids.iter().copied().max().unwrap_or(0) + 1;
        let mut sizes = vec![0usize; component_count];
        for component in &component_ids {
            sizes[*component] += 1;
        }
        let largest_component_triangles = sizes.iter().copied().max().unwrap_or(0);
        let triangle_count = component_ids.len();
        ComponentSummary {
            component_count,
            largest_component_triangles,
            triangle_count,
            largest_component_ratio: if triangle_count > 0 {
                largest_component_triangles as f32 / triangle_count as f32
            } else {
                0.0
            },
        }
    }

    pub fn weld_vertices(&mut self, tolerance: f32) {
        if self.vertices.is_empty() || self.indices.is_empty() {
            return;
        }

        let tolerance = tolerance.max(1e-6);
        let mut remap = vec![0usize; self.vertices.len()];
        let mut unique = Vec::<Vertex>::new();
        let mut buckets: HashMap<(i32, i32, i32), usize> = HashMap::new();

        for (index, vertex) in self.vertices.iter().copied().enumerate() {
            let key = quantize_position_with_tolerance(vertex.position, tolerance);
            if let Some(&existing) = buckets.get(&key) {
                remap[index] = existing;
            } else {
                let new_index = unique.len();
                buckets.insert(key, new_index);
                remap[index] = new_index;
                unique.push(vertex);
            }
        }

        let mut welded_indices = Vec::with_capacity(self.indices.len());
        for triangle in self.indices.chunks_exact(3) {
            let ia = remap[triangle[0] as usize] as u32;
            let ib = remap[triangle[1] as usize] as u32;
            let ic = remap[triangle[2] as usize] as u32;
            if ia == ib || ib == ic || ia == ic {
                continue;
            }
            welded_indices.extend_from_slice(&[ia, ib, ic]);
        }

        self.vertices = unique;
        self.indices = welded_indices;
        self.recompute_normals();
    }

    pub fn compact_vertices(&mut self) {
        if self.vertices.is_empty() || self.indices.is_empty() {
            if self.indices.is_empty() {
                self.vertices.clear();
            }
            return;
        }

        let mut used = vec![false; self.vertices.len()];
        for &index in &self.indices {
            let idx = index as usize;
            if idx < used.len() {
                used[idx] = true;
            }
        }

        let mut remap = vec![u32::MAX; self.vertices.len()];
        let mut compacted = Vec::with_capacity(used.iter().filter(|used| **used).count());
        for (index, vertex) in self.vertices.iter().copied().enumerate() {
            if used[index] {
                remap[index] = compacted.len() as u32;
                compacted.push(vertex);
            }
        }

        for index in &mut self.indices {
            *index = remap[*index as usize];
        }

        self.vertices = compacted;
    }
}

pub fn save_mesh(mesh: &Mesh, path: &Path) -> Result<()> {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("obj") => save_obj(mesh, path),
        Some(ext) if ext.eq_ignore_ascii_case("glb") => save_glb(mesh, path),
        _ => Err(Error::UnsupportedOutputFormat(path.display().to_string())),
    }
}

fn save_obj(mesh: &Mesh, path: &Path) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let material_name = "AIHoloImagerMaterial";

    if let Some(texture) = &mesh.albedo_texture {
        let mtl_path = obj_material_path(path);
        let texture_path = obj_texture_path(path);
        save_texture_png(texture, &texture_path)?;

        let mut mtl_writer = BufWriter::new(File::create(&mtl_path)?);
        writeln!(mtl_writer, "newmtl {material_name}")?;
        writeln!(mtl_writer, "Kd 1.000000 1.000000 1.000000")?;
        writeln!(mtl_writer, "Ka 0.000000 0.000000 0.000000")?;
        writeln!(mtl_writer, "Ks 0.000000 0.000000 0.000000")?;
        writeln!(mtl_writer, "d 1.0")?;
        writeln!(
            mtl_writer,
            "map_Kd {}",
            texture_path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("Mesh_albedo.png")
        )?;
        mtl_writer.flush()?;

        writeln!(
            writer,
            "mtllib {}",
            mtl_path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("Mesh.mtl")
        )?;
        writeln!(writer, "usemtl {material_name}")?;
    }

    writeln!(writer, "# AIHoloImager_rust mesh")?;
    for vertex in &mesh.vertices {
        writeln!(
            writer,
            "v {} {} {}",
            vertex.position[0], vertex.position[1], vertex.position[2]
        )?;
    }
    for vertex in &mesh.vertices {
        writeln!(writer, "vt {} {}", vertex.uv[0], vertex.uv[1])?;
    }
    for vertex in &mesh.vertices {
        writeln!(
            writer,
            "vn {} {} {}",
            vertex.normal[0], vertex.normal[1], vertex.normal[2]
        )?;
    }

    for triangle in mesh.indices.chunks_exact(3) {
        let a = triangle[0] + 1;
        let b = triangle[1] + 1;
        let c = triangle[2] + 1;
        writeln!(writer, "f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}", a, b, c)?;
    }

    Ok(())
}

fn save_glb(mesh: &Mesh, path: &Path) -> Result<()> {
    let mut bin = Vec::new();
    let pos_view = append_positions(&mut bin, mesh);
    let nrm_view = append_normals(&mut bin, mesh);
    let uv_view = append_uvs(&mut bin, mesh);
    let idx_view = append_indices(&mut bin, mesh);
    let texture_view = mesh
        .albedo_texture
        .as_ref()
        .map(|texture| append_texture_png(&mut bin, texture));
    pad_to_4(&mut bin, 0);

    let min = position_min(mesh);
    let max = position_max(mesh);
    let has_texture = texture_view.is_some();
    let buffer_views_json = if let Some((offset, len)) = texture_view {
        format!(
            "[{{\"buffer\":0,\"byteOffset\":{pos_off},\"byteLength\":{pos_len},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{nrm_off},\"byteLength\":{nrm_len},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{uv_off},\"byteLength\":{uv_len},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{idx_off},\"byteLength\":{idx_len},\"target\":34963}},{{\"buffer\":0,\"byteOffset\":{tex_off},\"byteLength\":{tex_len}}}]",
            pos_off = pos_view.0,
            pos_len = pos_view.1,
            nrm_off = nrm_view.0,
            nrm_len = nrm_view.1,
            uv_off = uv_view.0,
            uv_len = uv_view.1,
            idx_off = idx_view.0,
            idx_len = idx_view.1,
            tex_off = offset,
            tex_len = len,
        )
    } else {
        format!(
            "[{{\"buffer\":0,\"byteOffset\":{pos_off},\"byteLength\":{pos_len},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{nrm_off},\"byteLength\":{nrm_len},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{uv_off},\"byteLength\":{uv_len},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{idx_off},\"byteLength\":{idx_len},\"target\":34963}}]",
            pos_off = pos_view.0,
            pos_len = pos_view.1,
            nrm_off = nrm_view.0,
            nrm_len = nrm_view.1,
            uv_off = uv_view.0,
            uv_len = uv_view.1,
            idx_off = idx_view.0,
            idx_len = idx_view.1,
        )
    };
    let material_json = if has_texture {
        "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0.0,\"roughnessFactor\":1.0}}"
            .to_string()
    } else {
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1.0,1.0,1.0,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":1.0}}"
            .to_string()
    };
    let image_json = if has_texture {
        ",\"images\":[{\"bufferView\":4,\"mimeType\":\"image/png\"}],\"samplers\":[{\"magFilter\":9729,\"minFilter\":9729,\"wrapS\":10497,\"wrapT\":10497}],\"textures\":[{\"sampler\":0,\"source\":0}]".to_string()
    } else {
        String::new()
    };

    let json = format!(
        concat!(
            "{{",
            "\"asset\":{{\"version\":\"2.0\",\"generator\":\"AIHoloImager_rust\"}},",
            "\"buffers\":[{{\"byteLength\":{buffer_len}}}],",
            "\"bufferViews\":{buffer_views},",
            "\"accessors\":[",
            "{{\"bufferView\":0,\"componentType\":5126,\"count\":{vertex_count},\"type\":\"VEC3\",\"min\":[{min_x},{min_y},{min_z}],\"max\":[{max_x},{max_y},{max_z}]}},",
            "{{\"bufferView\":1,\"componentType\":5126,\"count\":{vertex_count},\"type\":\"VEC3\"}},",
            "{{\"bufferView\":2,\"componentType\":5126,\"count\":{vertex_count},\"type\":\"VEC2\"}},",
            "{{\"bufferView\":3,\"componentType\":5125,\"count\":{index_count},\"type\":\"SCALAR\"}}",
            "],",
            "\"materials\":[{material}],",
            "{image_json}",
            "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2}},\"indices\":3,\"material\":0,\"mode\":4}}]}}],",
            "\"nodes\":[{{\"mesh\":0}}],",
            "\"scenes\":[{{\"nodes\":[0]}}],",
            "\"scene\":0",
            "}}"
        ),
        buffer_len = bin.len(),
        buffer_views = buffer_views_json,
        vertex_count = mesh.vertices.len(),
        index_count = mesh.indices.len(),
        min_x = min[0],
        min_y = min[1],
        min_z = min[2],
        max_x = max[0],
        max_y = max[1],
        max_z = max[2],
        material = material_json,
        image_json = image_json,
    );

    let mut json_bytes = json.into_bytes();
    pad_to_4(&mut json_bytes, b' ');

    let total_length = 12 + 8 + json_bytes.len() as u32 + 8 + bin.len() as u32;
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(b"glTF")?;
    writer.write_all(&2u32.to_le_bytes())?;
    writer.write_all(&total_length.to_le_bytes())?;
    writer.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    writer.write_all(&0x4E4F534Au32.to_le_bytes())?;
    writer.write_all(&json_bytes)?;
    writer.write_all(&(bin.len() as u32).to_le_bytes())?;
    writer.write_all(&0x004E4942u32.to_le_bytes())?;
    writer.write_all(&bin)?;
    writer.flush()?;
    Ok(())
}

fn append_positions(bin: &mut Vec<u8>, mesh: &Mesh) -> (usize, usize) {
    let offset = align_offset(bin);
    for vertex in &mesh.vertices {
        write_f32(bin, vertex.position[0]);
        write_f32(bin, vertex.position[1]);
        write_f32(bin, vertex.position[2]);
    }
    (offset, mesh.vertices.len() * 12)
}

fn append_normals(bin: &mut Vec<u8>, mesh: &Mesh) -> (usize, usize) {
    let offset = align_offset(bin);
    for vertex in &mesh.vertices {
        write_f32(bin, vertex.normal[0]);
        write_f32(bin, vertex.normal[1]);
        write_f32(bin, vertex.normal[2]);
    }
    (offset, mesh.vertices.len() * 12)
}

fn append_uvs(bin: &mut Vec<u8>, mesh: &Mesh) -> (usize, usize) {
    let offset = align_offset(bin);
    for vertex in &mesh.vertices {
        write_f32(bin, vertex.uv[0]);
        write_f32(bin, vertex.uv[1]);
    }
    (offset, mesh.vertices.len() * 8)
}

fn append_indices(bin: &mut Vec<u8>, mesh: &Mesh) -> (usize, usize) {
    let offset = align_offset(bin);
    for index in &mesh.indices {
        write_u32(bin, *index);
    }
    (offset, mesh.indices.len() * 4)
}

fn append_texture_png(bin: &mut Vec<u8>, texture: &TextureImage) -> (usize, usize) {
    let offset = align_offset(bin);
    let encoded = encode_texture_png(texture);
    bin.extend_from_slice(&encoded);
    (offset, encoded.len())
}

fn save_texture_png(texture: &TextureImage, path: &Path) -> Result<()> {
    let encoded = encode_texture_png(texture);
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(&encoded)?;
    writer.flush()?;
    Ok(())
}

fn encode_texture_png(texture: &TextureImage) -> Vec<u8> {
    let mut encoded = Vec::new();
    let encoder = PngEncoder::new(&mut encoded);
    encoder
        .write_image(
            &texture.data_rgba8,
            texture.width,
            texture.height,
            ColorType::Rgba8.into(),
        )
        .expect("png encoding should succeed");
    encoded
}

fn obj_material_path(path: &Path) -> PathBuf {
    path.with_extension("mtl")
}

fn obj_texture_path(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("Mesh");
    path.with_file_name(format!("{stem}_albedo.png"))
}

fn align_offset(bin: &mut Vec<u8>) -> usize {
    pad_to_4(bin, 0);
    bin.len()
}

fn pad_to_4(buffer: &mut Vec<u8>, fill: u8) {
    while buffer.len() % 4 != 0 {
        buffer.push(fill);
    }
}

fn write_f32(bin: &mut Vec<u8>, value: f32) {
    bin.extend_from_slice(&value.to_le_bytes());
}

fn write_u32(bin: &mut Vec<u8>, value: u32) {
    bin.extend_from_slice(&value.to_le_bytes());
}

fn position_min(mesh: &Mesh) -> [f32; 3] {
    let mut min = [f32::INFINITY; 3];
    for vertex in &mesh.vertices {
        for axis in 0..3 {
            min[axis] = min[axis].min(vertex.position[axis]);
        }
    }
    min
}

fn position_max(mesh: &Mesh) -> [f32; 3] {
    let mut max = [f32::NEG_INFINITY; 3];
    for vertex in &mesh.vertices {
        for axis in 0..3 {
            max[axis] = max[axis].max(vertex.position[axis]);
        }
    }
    max
}

fn accumulate_normal(dst: &mut [f32; 3], normal: [f32; 3]) {
    dst[0] += normal[0];
    dst[1] += normal[1];
    dst[2] += normal[2];
}

fn normalize(vector: [f32; 3]) -> [f32; 3] {
    let length = vector_length(vector);
    if length <= 1e-6 {
        [0.0, 1.0, 0.0]
    } else {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    }
}

fn vector_length(vector: [f32; 3]) -> f32 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn local_curvature_hint(mesh: &Mesh) -> Vec<f32> {
    let adjacency = build_vertex_adjacency(mesh);
    let mut curvature = vec![0.0_f32; mesh.vertices.len()];
    for (index, neighbors) in adjacency.iter().enumerate() {
        curvature[index] = local_curvature_estimate(&mesh.vertices, neighbors, index);
    }
    curvature
}

pub fn local_thickness_hint(mesh: &Mesh) -> Vec<f32> {
    if mesh.vertices.is_empty() {
        return Vec::new();
    }

    let min = position_min(mesh);
    let max = position_max(mesh);
    let span = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    let diagonal = vector_length(span).max(1e-4);
    let target_thickness = (diagonal * 0.14).clamp(0.03, 0.24);
    let search_radius = target_thickness * 2.4;
    let mut hints = vec![1.0_f32; mesh.vertices.len()];

    for (index, vertex) in mesh.vertices.iter().enumerate() {
        let normal = normalize(vertex.normal);
        let mut best_gap = f32::INFINITY;

        for (other_index, other) in mesh.vertices.iter().enumerate() {
            if index == other_index {
                continue;
            }

            let offset = [
                other.position[0] - vertex.position[0],
                other.position[1] - vertex.position[1],
                other.position[2] - vertex.position[2],
            ];
            let distance = vector_length(offset);
            if distance <= 1e-5 || distance > search_radius {
                continue;
            }

            let normal_alignment = dot3(normal, normalize(other.normal));
            if normal_alignment > -0.1 {
                continue;
            }

            let along_normal = dot3(offset, normal).abs();
            let tangential_sq = (distance * distance - along_normal * along_normal).max(0.0);
            let tangential = tangential_sq.sqrt();
            if tangential > target_thickness * 0.9 {
                continue;
            }

            best_gap = best_gap.min(along_normal);
        }

        if best_gap.is_finite() {
            hints[index] = (best_gap / target_thickness).clamp(0.0, 1.0);
        }
    }

    hints
}

fn dominant_axis_projection(
    position: [f32; 3],
    normal: [f32; 3],
    min: [f32; 3],
    span: [f32; 3],
) -> (usize, f32, f32) {
    let ax = normal[0].abs();
    let ay = normal[1].abs();
    let az = normal[2].abs();

    if ax >= ay && ax >= az {
        if normal[0] >= 0.0 {
            (
                0,
                (position[2] - min[2]) / span[2],
                (position[1] - min[1]) / span[1],
            )
        } else {
            (
                1,
                1.0 - (position[2] - min[2]) / span[2],
                (position[1] - min[1]) / span[1],
            )
        }
    } else if ay >= ax && ay >= az {
        if normal[1] >= 0.0 {
            (
                2,
                (position[0] - min[0]) / span[0],
                (position[2] - min[2]) / span[2],
            )
        } else {
            (
                3,
                (position[0] - min[0]) / span[0],
                1.0 - (position[2] - min[2]) / span[2],
            )
        }
    } else if normal[2] >= 0.0 {
        (
            4,
            (position[0] - min[0]) / span[0],
            (position[1] - min[1]) / span[1],
        )
    } else {
        (
            5,
            1.0 - (position[0] - min[0]) / span[0],
            (position[1] - min[1]) / span[1],
        )
    }
}

fn atlas_uv_for_face(
    position: [f32; 3],
    face: usize,
    min: [f32; 3],
    span: [f32; 3],
    rects: &[AtlasRect; 6],
) -> [f32; 2] {
    let (local_u, local_v) = match face {
        0 => (
            (position[2] - min[2]) / span[2],
            (position[1] - min[1]) / span[1],
        ),
        1 => (
            1.0 - (position[2] - min[2]) / span[2],
            (position[1] - min[1]) / span[1],
        ),
        2 => (
            (position[0] - min[0]) / span[0],
            (position[2] - min[2]) / span[2],
        ),
        3 => (
            (position[0] - min[0]) / span[0],
            1.0 - (position[2] - min[2]) / span[2],
        ),
        4 => (
            (position[0] - min[0]) / span[0],
            (position[1] - min[1]) / span[1],
        ),
        _ => (
            1.0 - (position[0] - min[0]) / span[0],
            (position[1] - min[1]) / span[1],
        ),
    };
    let rect = rects[face];
    [
        rect.u0 + local_u.clamp(0.0, 1.0) * rect.width,
        rect.v0 + local_v.clamp(0.0, 1.0) * rect.height,
    ]
}

fn triangle_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    normalize([
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ])
}

fn triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt() * 0.5
}

fn edge_length(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn compute_box_chart_rects(weights: [f32; 6], padding: f32) -> [AtlasRect; 6] {
    let padding = padding.clamp(0.0, 0.12);
    let paired = [
        (weights[0] + weights[1]).max(1e-4),
        (weights[2] + weights[3]).max(1e-4),
        (weights[4] + weights[5]).max(1e-4),
    ];
    let total_width = paired[0] + paired[1] + paired[2];
    let mut columns = [0.0_f32; 4];
    for i in 0..3 {
        columns[i + 1] = columns[i] + paired[i] / total_width.max(1e-4);
    }
    columns[3] = 1.0;

    let mut rects = [AtlasRect {
        u0: 0.0,
        v0: 0.0,
        width: 0.0,
        height: 0.0,
    }; 6];

    for col in 0..3 {
        let face_a = col * 2;
        let face_b = face_a + 1;
        let u0 = columns[col];
        let u1 = columns[col + 1];
        let col_width = (u1 - u0).max(1e-4);
        let inner_u0 = u0 + col_width * padding;
        let inner_width = col_width * (1.0 - padding * 2.0);
        let total_height = (weights[face_a] + weights[face_b]).max(1e-4);
        let split = weights[face_a] / total_height;
        let split = split.clamp(0.2, 0.8);

        let top_h = split;
        let bottom_h = 1.0 - split;

        rects[face_a] = AtlasRect {
            u0: inner_u0,
            v0: top_h * padding,
            width: inner_width.max(1e-4),
            height: (top_h * (1.0 - padding * 2.0)).max(1e-4),
        };
        rects[face_b] = AtlasRect {
            u0: inner_u0,
            v0: top_h + bottom_h * padding,
            width: inner_width.max(1e-4),
            height: (bottom_h * (1.0 - padding * 2.0)).max(1e-4),
        };
    }

    rects
}

fn triangle_components(mesh: &Mesh) -> Vec<usize> {
    let triangle_count = mesh.indices.len() / 3;
    if triangle_count == 0 {
        return Vec::new();
    }

    let mut vertex_to_triangles = vec![Vec::<usize>::new(); mesh.vertices.len()];
    for (triangle_index, triangle) in mesh.indices.chunks_exact(3).enumerate() {
        for &vertex in triangle {
            vertex_to_triangles[vertex as usize].push(triangle_index);
        }
    }

    let mut components = vec![usize::MAX; triangle_count];
    let mut stack = Vec::new();
    let mut next_component = 0usize;

    for triangle_index in 0..triangle_count {
        if components[triangle_index] != usize::MAX {
            continue;
        }

        components[triangle_index] = next_component;
        stack.push(triangle_index);
        while let Some(current) = stack.pop() {
            let base = current * 3;
            for offset in 0..3 {
                let vertex = mesh.indices[base + offset] as usize;
                for &neighbor in &vertex_to_triangles[vertex] {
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

fn collect_boundary_loops(mesh: &Mesh) -> Vec<Vec<u32>> {
    let mut directed_edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut undirected_counts: HashMap<(u32, u32), usize> = HashMap::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let edges = [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ];
        for &(a, b) in &edges {
            *directed_edges.entry((a, b)).or_insert(0) += 1;
            let undirected = if a < b { (a, b) } else { (b, a) };
            *undirected_counts.entry(undirected).or_insert(0) += 1;
        }
    }

    let mut adjacency: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(a, b), &count) in &directed_edges {
        let undirected = if a < b { (a, b) } else { (b, a) };
        if count > 0 && undirected_counts.get(&undirected).copied().unwrap_or(0) == 1 {
            adjacency.entry(a).or_default().push(b);
        }
    }

    let mut visited: HashMap<(u32, u32), bool> = HashMap::new();
    let mut loops = Vec::new();
    for (&start, neighbors) in &adjacency {
        for &next in neighbors {
            if visited.get(&(start, next)).copied().unwrap_or(false) {
                continue;
            }

            let mut loop_vertices = vec![start];
            let mut current = start;
            let mut candidate = next;
            let mut closed = false;

            for _ in 0..adjacency.len().saturating_mul(4).max(8) {
                visited.insert((current, candidate), true);
                current = candidate;
                if current == start {
                    closed = true;
                    break;
                }
                loop_vertices.push(current);

                let Some(options) = adjacency.get(&current) else {
                    break;
                };
                let mut chosen = None;
                for &option in options {
                    if !visited.get(&(current, option)).copied().unwrap_or(false) {
                        chosen = Some(option);
                        break;
                    }
                }
                let Some(option) = chosen else {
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

fn boundary_vertex_mask(mesh: &Mesh) -> Vec<bool> {
    let mut boundary = vec![false; mesh.vertices.len()];
    let mut directed_edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut undirected_counts: HashMap<(u32, u32), usize> = HashMap::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let edges = [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ];
        for &(a, b) in &edges {
            *directed_edges.entry((a, b)).or_insert(0) += 1;
            let undirected = if a < b { (a, b) } else { (b, a) };
            *undirected_counts.entry(undirected).or_insert(0) += 1;
        }
    }

    for (&(a, b), &count) in &directed_edges {
        let undirected = if a < b { (a, b) } else { (b, a) };
        if count > 0 && undirected_counts.get(&undirected).copied().unwrap_or(0) == 1 {
            boundary[a as usize] = true;
            boundary[b as usize] = true;
        }
    }

    boundary
}

fn apply_laplacian_step(vertices: &mut [Vertex], adjacency: &[Vec<usize>], factor: f32) {
    if factor.abs() <= 1e-6 {
        return;
    }

    let prev_positions: Vec<[f32; 3]> = vertices.iter().map(|vertex| vertex.position).collect();
    for (index, vertex) in vertices.iter_mut().enumerate() {
        let neighbors = &adjacency[index];
        if neighbors.is_empty() {
            continue;
        }

        let mut average = [0.0_f32; 3];
        for &neighbor in neighbors {
            average[0] += prev_positions[neighbor][0];
            average[1] += prev_positions[neighbor][1];
            average[2] += prev_positions[neighbor][2];
        }
        let inv = 1.0 / neighbors.len() as f32;
        average[0] *= inv;
        average[1] *= inv;
        average[2] *= inv;

        vertex.position[0] =
            prev_positions[index][0] + (average[0] - prev_positions[index][0]) * factor;
        vertex.position[1] =
            prev_positions[index][1] + (average[1] - prev_positions[index][1]) * factor;
        vertex.position[2] =
            prev_positions[index][2] + (average[2] - prev_positions[index][2]) * factor;
    }
}

fn apply_feature_preserving_laplacian_step(
    vertices: &mut [Vertex],
    adjacency: &[Vec<usize>],
    factor: f32,
    normal_threshold: f32,
) {
    if factor.abs() <= 1e-6 {
        return;
    }

    let prev_vertices = vertices.to_vec();
    for (index, vertex) in vertices.iter_mut().enumerate() {
        let neighbors = &adjacency[index];
        if neighbors.is_empty() {
            continue;
        }

        let current = prev_vertices[index];
        let mut average = [0.0_f32; 3];
        let mut weight_sum = 0.0_f32;
        for &neighbor in neighbors {
            let sample = prev_vertices[neighbor];
            let normal_alignment = dot3(current.normal, sample.normal).clamp(-1.0, 1.0);
            if normal_alignment < normal_threshold {
                continue;
            }

            let delta = [
                sample.position[0] - current.position[0],
                sample.position[1] - current.position[1],
                sample.position[2] - current.position[2],
            ];
            let distance = vector_length(delta).max(1e-5);
            let normal_weight = ((normal_alignment - normal_threshold)
                / (1.0 - normal_threshold).max(1e-5))
            .clamp(0.0, 1.0);
            let spatial_weight = 1.0 / (1.0 + distance * 8.0);
            let weight = normal_weight * spatial_weight;
            average[0] += sample.position[0] * weight;
            average[1] += sample.position[1] * weight;
            average[2] += sample.position[2] * weight;
            weight_sum += weight;
        }

        if weight_sum <= 1e-6 {
            continue;
        }

        average[0] /= weight_sum;
        average[1] /= weight_sum;
        average[2] /= weight_sum;
        vertex.position[0] = current.position[0] + (average[0] - current.position[0]) * factor;
        vertex.position[1] = current.position[1] + (average[1] - current.position[1]) * factor;
        vertex.position[2] = current.position[2] + (average[2] - current.position[2]) * factor;
    }
}

fn apply_feature_preserving_laplacian_step_protected(
    vertices: &mut [Vertex],
    adjacency: &[Vec<usize>],
    boundary_mask: &[bool],
    thickness_hint: &[f32],
    factor: f32,
    normal_threshold: f32,
    boundary_preservation: f32,
) {
    if factor.abs() <= 1e-6 {
        return;
    }

    let prev_vertices = vertices.to_vec();
    for (index, vertex) in vertices.iter_mut().enumerate() {
        let neighbors = &adjacency[index];
        if neighbors.is_empty() {
            continue;
        }

        let current = prev_vertices[index];
        let mut average = [0.0_f32; 3];
        let mut weight_sum = 0.0_f32;
        for &neighbor in neighbors {
            let sample = prev_vertices[neighbor];
            let normal_alignment = dot3(current.normal, sample.normal).clamp(-1.0, 1.0);
            if normal_alignment < normal_threshold {
                continue;
            }

            let delta = [
                sample.position[0] - current.position[0],
                sample.position[1] - current.position[1],
                sample.position[2] - current.position[2],
            ];
            let distance = vector_length(delta).max(1e-5);
            let normal_weight = ((normal_alignment - normal_threshold)
                / (1.0 - normal_threshold).max(1e-5))
            .clamp(0.0, 1.0);
            let spatial_weight = 1.0 / (1.0 + distance * 8.0);
            let edge_protection = if boundary_mask[index] || boundary_mask[neighbor] {
                1.0 - boundary_preservation * 0.85
            } else {
                1.0
            };
            let valence_term =
                (neighbors.len().min(adjacency[neighbor].len()) as f32 / 6.0).clamp(0.35, 1.0);
            let weight = normal_weight * spatial_weight * edge_protection * valence_term;
            average[0] += sample.position[0] * weight;
            average[1] += sample.position[1] * weight;
            average[2] += sample.position[2] * weight;
            weight_sum += weight;
        }

        if weight_sum <= 1e-6 {
            continue;
        }

        average[0] /= weight_sum;
        average[1] /= weight_sum;
        average[2] /= weight_sum;

        let curvature = local_curvature_estimate(&prev_vertices, neighbors, index);
        let protection = if boundary_mask[index] {
            1.0 - boundary_preservation * 0.92
        } else {
            1.0 - boundary_preservation * curvature * 0.65
        }
        .clamp(0.08, 1.0);
        let thickness_protection = (0.12 + thickness_hint[index] * 0.88).clamp(0.12, 1.0);
        let total_protection = protection * thickness_protection;

        vertex.position[0] =
            current.position[0] + (average[0] - current.position[0]) * factor * total_protection;
        vertex.position[1] =
            current.position[1] + (average[1] - current.position[1]) * factor * total_protection;
        vertex.position[2] =
            current.position[2] + (average[2] - current.position[2]) * factor * total_protection;
    }
}

fn midpoint_index(
    vertices: &mut Vec<Vertex>,
    midpoint_cache: &mut HashMap<(u32, u32), u32>,
    a: u32,
    b: u32,
) -> u32 {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&index) = midpoint_cache.get(&key) {
        return index;
    }

    let va = vertices[a as usize];
    let vb = vertices[b as usize];
    let midpoint = Vertex {
        position: [
            (va.position[0] + vb.position[0]) * 0.5,
            (va.position[1] + vb.position[1]) * 0.5,
            (va.position[2] + vb.position[2]) * 0.5,
        ],
        normal: normalize([
            (va.normal[0] + vb.normal[0]) * 0.5,
            (va.normal[1] + vb.normal[1]) * 0.5,
            (va.normal[2] + vb.normal[2]) * 0.5,
        ]),
        uv: [(va.uv[0] + vb.uv[0]) * 0.5, (va.uv[1] + vb.uv[1]) * 0.5],
    };
    let index = vertices.len() as u32;
    vertices.push(midpoint);
    midpoint_cache.insert(key, index);
    index
}

fn local_curvature_estimate(vertices: &[Vertex], neighbors: &[usize], index: usize) -> f32 {
    if neighbors.is_empty() {
        return 0.0;
    }

    let normal = vertices[index].normal;
    let mut deviation = 0.0_f32;
    for &neighbor in neighbors {
        let alignment = dot3(normal, vertices[neighbor].normal).clamp(-1.0, 1.0);
        deviation += 1.0 - alignment.max(0.0);
    }
    (deviation / neighbors.len() as f32).clamp(0.0, 1.0)
}

fn polygon_perimeter(vertices: &[Vertex], loop_vertices: &[u32]) -> f32 {
    let mut perimeter = 0.0_f32;
    for i in 0..loop_vertices.len() {
        let a = vertices[loop_vertices[i] as usize].position;
        let b = vertices[loop_vertices[(i + 1) % loop_vertices.len()] as usize].position;
        perimeter += edge_length(a, b);
    }
    perimeter
}

fn polygon_newell_normal(vertices: &[Vertex], loop_vertices: &[u32]) -> [f32; 3] {
    let mut normal = [0.0_f32; 3];
    for i in 0..loop_vertices.len() {
        let current = vertices[loop_vertices[i] as usize].position;
        let next = vertices[loop_vertices[(i + 1) % loop_vertices.len()] as usize].position;
        normal[0] += (current[1] - next[1]) * (current[2] + next[2]);
        normal[1] += (current[2] - next[2]) * (current[0] + next[0]);
        normal[2] += (current[0] - next[0]) * (current[1] + next[1]);
    }
    normal
}

fn polygon_centroid(vertices: &[Vertex], loop_vertices: &[u32]) -> [f32; 3] {
    let mut centroid = [0.0_f32; 3];
    for &index in loop_vertices {
        centroid[0] += vertices[index as usize].position[0];
        centroid[1] += vertices[index as usize].position[1];
        centroid[2] += vertices[index as usize].position[2];
    }
    let inv = 1.0 / loop_vertices.len().max(1) as f32;
    centroid[0] *= inv;
    centroid[1] *= inv;
    centroid[2] *= inv;
    centroid
}

fn evaluate_boundary_loop_closure(
    vertices: &[Vertex],
    loop_vertices: &[u32],
    max_perimeter: f32,
    max_area: f32,
) -> Option<BoundaryLoopClosure> {
    let perimeter = polygon_perimeter(vertices, loop_vertices);
    if perimeter > max_perimeter {
        return None;
    }

    let loop_normal_raw = polygon_newell_normal(vertices, loop_vertices);
    let area = vector_length(loop_normal_raw) * 0.5;
    if area <= 1e-8 || area > max_area {
        return None;
    }

    let normal = normalize(loop_normal_raw);
    let centroid = polygon_centroid(vertices, loop_vertices);
    let mut radii = Vec::with_capacity(loop_vertices.len());
    let mut mean_radius = 0.0_f32;
    let mut wobble = 0.0_f32;
    for &index in loop_vertices {
        let planar = project_to_loop_plane(vertices[index as usize].position, centroid, normal);
        let radius = vector_length(planar);
        radii.push(radius);
        mean_radius += radius;
        wobble += dot3(
            [
                vertices[index as usize].position[0] - centroid[0],
                vertices[index as usize].position[1] - centroid[1],
                vertices[index as usize].position[2] - centroid[2],
            ],
            normal,
        )
        .abs();
    }
    mean_radius /= loop_vertices.len() as f32;
    wobble /= loop_vertices.len() as f32;
    if mean_radius <= 1e-6 {
        return None;
    }

    let radius_variation = radii
        .iter()
        .map(|radius| (radius - mean_radius).abs())
        .sum::<f32>()
        / radii.len() as f32;

    let radius_term = 1.0 - (radius_variation / mean_radius.max(1e-5)).clamp(0.0, 1.0);
    let planar_term = 1.0 - (wobble / mean_radius.max(1e-5)).clamp(0.0, 1.0);
    let perimeter_term = 1.0 - (perimeter / max_perimeter.max(1e-5)).clamp(0.0, 1.0);
    let area_term = 1.0 - (area / max_area.max(1e-5)).clamp(0.0, 1.0);
    let compactness =
        (4.0 * std::f32::consts::PI * area / (perimeter * perimeter).max(1e-5)).clamp(0.0, 1.0);
    let quality = (radius_term * 0.24
        + planar_term * 0.38
        + compactness * 0.20
        + perimeter_term * 0.09
        + area_term * 0.09)
        .clamp(0.0, 1.0);

    Some(BoundaryLoopClosure {
        centroid,
        normal,
        area,
        perimeter,
        quality,
    })
}

fn optimize_loop_fill_center(
    vertices: &[Vertex],
    loop_vertices: &[u32],
    center: [f32; 3],
    target_normal: [f32; 3],
    quality: f32,
) -> [f32; 3] {
    if loop_vertices.len() < 3 {
        return center;
    }

    let mut position_sum = [0.0_f32; 3];
    let mut weight_sum = 0.0_f32;
    for i in 0..loop_vertices.len() {
        let a = vertices[loop_vertices[i] as usize].position;
        let b = vertices[loop_vertices[(i + 1) % loop_vertices.len()] as usize].position;
        let edge = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let edge_len = vector_length(edge).max(1e-5);
        let midpoint = [
            (a[0] + b[0]) * 0.5,
            (a[1] + b[1]) * 0.5,
            (a[2] + b[2]) * 0.5,
        ];
        let triangle_n = triangle_normal(a, b, center);
        let normal_alignment = dot3(triangle_n, target_normal).clamp(-1.0, 1.0);
        let edge_weight = 1.0 / edge_len;
        let normal_weight = ((normal_alignment + 1.0) * 0.5).clamp(0.1, 1.0);
        let weight = edge_weight * normal_weight;

        position_sum[0] += midpoint[0] * weight;
        position_sum[1] += midpoint[1] * weight;
        position_sum[2] += midpoint[2] * weight;
        weight_sum += weight;
    }

    if weight_sum <= 1e-6 {
        return center;
    }

    let averaged_midpoint = [
        position_sum[0] / weight_sum,
        position_sum[1] / weight_sum,
        position_sum[2] / weight_sum,
    ];
    let mut planar_target = [
        averaged_midpoint[0] - center[0],
        averaged_midpoint[1] - center[1],
        averaged_midpoint[2] - center[2],
    ];
    let normal_component = dot3(planar_target, target_normal);
    planar_target[0] -= target_normal[0] * normal_component;
    planar_target[1] -= target_normal[1] * normal_component;
    planar_target[2] -= target_normal[2] * normal_component;
    let optimize_strength = (0.10 + quality * 0.18).clamp(0.10, 0.26);

    [
        center[0] + planar_target[0] * optimize_strength,
        center[1] + planar_target[1] * optimize_strength,
        center[2] + planar_target[2] * optimize_strength,
    ]
}

fn boundary_loop_basis(
    vertices: &[Vertex],
    loop_vertices: &[u32],
    centroid: [f32; 3],
    loop_normal: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    for &index in loop_vertices {
        let planar =
            project_to_loop_plane(vertices[index as usize].position, centroid, loop_normal);
        if vector_length(planar) > 1e-5 {
            let basis_x = normalize(planar);
            let basis_y = normalize(cross3(loop_normal, basis_x));
            if vector_length(basis_y) > 1e-5 {
                return Some((basis_x, basis_y));
            }
        }
    }
    None
}

fn project_to_loop_plane(
    position: [f32; 3],
    centroid: [f32; 3],
    loop_normal: [f32; 3],
) -> [f32; 3] {
    let mut planar = [
        position[0] - centroid[0],
        position[1] - centroid[1],
        position[2] - centroid[2],
    ];
    let normal_component = dot3(planar, loop_normal);
    planar[0] -= loop_normal[0] * normal_component;
    planar[1] -= loop_normal[1] * normal_component;
    planar[2] -= loop_normal[2] * normal_component;
    planar
}

#[derive(Debug, Clone, Copy)]
struct ShellPartner {
    index: usize,
    midpoint: [f32; 3],
    direction: [f32; 3],
    gap: f32,
    quality: f32,
}

#[derive(Debug, Clone, Copy)]
struct BoundaryLoopClosure {
    centroid: [f32; 3],
    normal: [f32; 3],
    area: f32,
    perimeter: f32,
    quality: f32,
}

fn find_boundary_shell_partner(
    vertices: &[Vertex],
    thickness: &[f32],
    current_index: usize,
    current_normal: [f32; 3],
    tangent: [f32; 3],
    target_thickness: f32,
    search_radius: f32,
) -> Option<ShellPartner> {
    let current_position = vertices[current_index].position;
    let current_normal = normalize(current_normal);
    let tangent = normalize(tangent);
    let mut best = None;
    let mut best_score = f32::INFINITY;

    for (other_index, other) in vertices.iter().enumerate() {
        if current_index == other_index {
            continue;
        }

        let offset = [
            other.position[0] - current_position[0],
            other.position[1] - current_position[1],
            other.position[2] - current_position[2],
        ];
        let distance = vector_length(offset);
        if distance <= 1e-5 || distance > search_radius {
            continue;
        }

        let other_normal = normalize(other.normal);
        let alignment = dot3(current_normal, other_normal);
        if alignment > -0.15 {
            continue;
        }

        let tangent_offset = dot3(offset, tangent).abs();
        if tangent_offset > target_thickness * 0.85 {
            continue;
        }

        let midpoint = [
            (current_position[0] + other.position[0]) * 0.5,
            (current_position[1] + other.position[1]) * 0.5,
            (current_position[2] + other.position[2]) * 0.5,
        ];
        let mut gap_direction = normalize([
            current_position[0] - midpoint[0],
            current_position[1] - midpoint[1],
            current_position[2] - midpoint[2],
        ]);
        if dot3(gap_direction, current_normal) < 0.0 {
            gap_direction = [-gap_direction[0], -gap_direction[1], -gap_direction[2]];
        }
        let gap = dot3(
            [
                current_position[0] - midpoint[0],
                current_position[1] - midpoint[1],
                current_position[2] - midpoint[2],
            ],
            gap_direction,
        )
        .abs();
        if gap <= 1e-5 {
            continue;
        }

        let thickness_bias = thickness.get(other_index).copied().unwrap_or(1.0);
        let target_gap = target_thickness * 0.5;
        let score = tangent_offset * 2.5
            + (gap - target_gap).abs()
            + (alignment + 1.0).abs() * 0.08
            + thickness_bias * 0.04;
        if score < best_score {
            best_score = score;
            best = Some((
                other_index,
                midpoint,
                gap_direction,
                gap,
                alignment,
                tangent_offset,
            ));
        }
    }

    best.map(
        |(index, midpoint, direction, gap, alignment, tangent_offset)| ShellPartner {
            index,
            midpoint,
            direction,
            gap,
            quality: shell_partner_quality(
                gap,
                alignment,
                tangent_offset,
                target_thickness,
                search_radius,
            ),
        },
    )
}

fn shell_partner_quality(
    gap: f32,
    alignment: f32,
    tangent_offset: f32,
    target_thickness: f32,
    search_radius: f32,
) -> f32 {
    let target_gap = target_thickness * 0.5;
    let gap_term = 1.0 - ((gap - target_gap).abs() / target_gap.max(1e-5)).clamp(0.0, 1.0);
    let alignment_term = ((-alignment - 0.15) / 0.85).clamp(0.0, 1.0);
    let tangent_term = 1.0 - (tangent_offset / (target_thickness * 0.85).max(1e-5)).clamp(0.0, 1.0);
    let radius_term = 1.0 - (gap / (search_radius * 0.5).max(1e-5)).clamp(0.0, 1.0);
    (gap_term * 0.35 + alignment_term * 0.25 + tangent_term * 0.25 + radius_term * 0.15)
        .clamp(0.0, 1.0)
}

fn neighboring_loop_gap(gaps: &[f32], midpoints: &[Option<[f32; 3]>], index: usize) -> f32 {
    if gaps.is_empty() {
        return 0.0;
    }

    let len = gaps.len();
    let prev = (0..len)
        .map(|step| (index + len - step - 1) % len)
        .find(|&candidate| midpoints[candidate].is_some() && gaps[candidate] > 1e-6);
    let next = (0..len)
        .map(|step| (index + step + 1) % len)
        .find(|&candidate| midpoints[candidate].is_some() && gaps[candidate] > 1e-6);

    match (prev, next) {
        (Some(a), Some(b)) => (gaps[a] + gaps[b]) * 0.5,
        (Some(a), None) => gaps[a],
        (None, Some(b)) => gaps[b],
        (None, None) => gaps[index],
    }
}

fn boundary_ring_distance(
    adjacency: &[Vec<usize>],
    boundary_mask: &[bool],
    max_rings: usize,
) -> Vec<Option<usize>> {
    let mut distances = vec![None; adjacency.len()];
    if max_rings == 0 {
        return distances;
    }

    let mut frontier = Vec::new();
    for (index, is_boundary) in boundary_mask.iter().enumerate() {
        if *is_boundary {
            distances[index] = Some(0);
            frontier.push(index);
        }
    }

    let mut cursor = 0usize;
    while cursor < frontier.len() {
        let current = frontier[cursor];
        cursor += 1;
        let Some(step) = distances[current] else {
            continue;
        };
        if step >= max_rings {
            continue;
        }

        for &neighbor in &adjacency[current] {
            if distances[neighbor].is_some() {
                continue;
            }
            distances[neighbor] = Some(step + 1);
            frontier.push(neighbor);
        }
    }

    distances
}

fn boundary_shell_transition_quality(
    vertices: &[Vertex],
    adjacency: &[Vec<usize>],
    boundary_mask: &[bool],
    thickness: &[f32],
) -> Vec<f32> {
    let mut quality = vec![0.0_f32; vertices.len()];
    let mesh_like = Mesh {
        vertices: vertices.to_vec(),
        indices: Vec::new(),
        albedo_texture: None,
    };
    let min = position_min(&mesh_like);
    let max = position_max(&mesh_like);
    let span = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    let diagonal = vector_length(span).max(1e-4);
    let target_thickness = (diagonal * 0.14).clamp(0.03, 0.24);
    let search_radius = target_thickness * 2.4;

    for (index, is_boundary) in boundary_mask.iter().enumerate() {
        if !*is_boundary || adjacency[index].len() < 2 || thickness[index] >= 0.92 {
            continue;
        }

        let anchor = vertices[index];
        let tangent = normalize([
            vertices[adjacency[index][0]].position[0] - vertices[adjacency[index][1]].position[0],
            vertices[adjacency[index][0]].position[1] - vertices[adjacency[index][1]].position[1],
            vertices[adjacency[index][0]].position[2] - vertices[adjacency[index][1]].position[2],
        ]);
        if let Some(partner) = find_boundary_shell_partner(
            vertices,
            thickness,
            index,
            anchor.normal,
            tangent,
            target_thickness,
            search_radius,
        ) {
            quality[index] = partner.quality;
        }
    }

    let boundary_distance = boundary_ring_distance(adjacency, boundary_mask, 2);
    for (index, steps) in boundary_distance.iter().enumerate() {
        let Some(step) = *steps else {
            continue;
        };
        if step == 0 {
            continue;
        }

        let mut sum = 0.0_f32;
        let mut weight_sum = 0.0_f32;
        for &neighbor in &adjacency[index] {
            let Some(neighbor_step) = boundary_distance[neighbor] else {
                continue;
            };
            if neighbor_step >= step {
                continue;
            }
            let weight = 1.0 / (1.0 + neighbor_step as f32);
            sum += quality[neighbor] * weight;
            weight_sum += weight;
        }
        if weight_sum > 1e-6 {
            let inherited = (sum / weight_sum) * (1.0 - step as f32 * 0.25);
            quality[index] = quality[index].max(inherited.clamp(0.0, 1.0));
        }
    }

    quality
}

fn build_vertex_adjacency(mesh: &Mesh) -> Vec<Vec<usize>> {
    let mut adjacency = vec![Vec::<usize>::new(); mesh.vertices.len()];
    for triangle in mesh.indices.chunks_exact(3) {
        let ia = triangle[0] as usize;
        let ib = triangle[1] as usize;
        let ic = triangle[2] as usize;
        link_neighbors(&mut adjacency, ia, ib);
        link_neighbors(&mut adjacency, ib, ic);
        link_neighbors(&mut adjacency, ic, ia);
    }

    let mut buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (index, vertex) in mesh.vertices.iter().enumerate() {
        buckets
            .entry(quantize_position(vertex.position))
            .or_default()
            .push(index);
    }

    for bucket in buckets.values() {
        if bucket.len() < 2 {
            continue;
        }
        let anchor = bucket[0];
        for &index in &bucket[1..] {
            link_neighbors(&mut adjacency, anchor, index);
        }
    }

    adjacency
}

fn link_neighbors(adjacency: &mut [Vec<usize>], a: usize, b: usize) {
    if a == b {
        return;
    }
    if !adjacency[a].contains(&b) {
        adjacency[a].push(b);
    }
    if !adjacency[b].contains(&a) {
        adjacency[b].push(a);
    }
}

fn quantize_position(position: [f32; 3]) -> (i32, i32, i32) {
    quantize_position_with_tolerance(position, 1e-4)
}

fn quantize_position_with_tolerance(position: [f32; 3], tolerance: f32) -> (i32, i32, i32) {
    let scale = (1.0 / tolerance.max(1e-6)).round();
    (
        (position[0] * scale).round() as i32,
        (position[1] * scale).round() as i32,
        (position[2] * scale).round() as i32,
    )
}

#[cfg(test)]
mod tests {
    use super::{Mesh, local_curvature_hint, local_thickness_hint, save_mesh};
    use std::fs::File;
    use std::io::Read;

    #[test]
    fn saves_glb_with_valid_header() {
        let mesh = Mesh::uv_sphere(8, 12, 1.0);
        let path = std::env::temp_dir().join("aiholoimager_rust_test.glb");
        save_mesh(&mesh, &path).expect("glb save should succeed");

        let mut header = [0u8; 4];
        let mut file = File::open(&path).expect("glb file should exist");
        file.read_exact(&mut header).expect("should read header");
        assert_eq!(&header, b"glTF");

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn saves_obj_with_texture_sidecars() {
        let mut mesh = Mesh::uv_sphere(6, 8, 1.0);
        mesh.albedo_texture = Some(super::TextureImage {
            width: 2,
            height: 2,
            data_rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        });

        let path = std::env::temp_dir().join("aiholoimager_rust_test.obj");
        let mtl_path = path.with_extension("mtl");
        let texture_path = path.with_file_name("aiholoimager_rust_test_albedo.png");
        save_mesh(&mesh, &path).expect("obj save should succeed");

        let mut obj = String::new();
        File::open(&path)
            .expect("obj file should exist")
            .read_to_string(&mut obj)
            .expect("should read obj");
        assert!(obj.contains("mtllib aiholoimager_rust_test.mtl"));
        assert!(obj.contains("usemtl AIHoloImagerMaterial"));
        assert!(mtl_path.exists());
        assert!(texture_path.exists());

        let mut header = [0u8; 4];
        let mut texture_file = File::open(&texture_path).expect("texture should exist");
        texture_file
            .read_exact(&mut header)
            .expect("should read texture header");
        assert_eq!(&header, b"\x89PNG");

        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(mtl_path);
        let _ = std::fs::remove_file(texture_path);
    }

    #[test]
    fn relaxes_mesh_without_changing_topology() {
        let mut mesh = Mesh::uv_sphere(8, 12, 1.0);
        let vertex_count = mesh.vertices.len();
        let index_count = mesh.indices.len();

        mesh.relax_positions(2, 0.2);

        assert_eq!(mesh.vertices.len(), vertex_count);
        assert_eq!(mesh.indices.len(), index_count);
        for vertex in &mesh.vertices {
            let normal_len = (vertex.normal[0] * vertex.normal[0]
                + vertex.normal[1] * vertex.normal[1]
                + vertex.normal[2] * vertex.normal[2])
                .sqrt();
            assert!(normal_len > 0.9);
        }
    }

    #[test]
    fn taubin_smoothing_keeps_topology_and_limits_shrinkage() {
        let mut mesh = Mesh::uv_sphere(8, 12, 1.0);
        let vertex_count = mesh.vertices.len();
        let index_count = mesh.indices.len();
        let avg_radius_before = mesh
            .vertices
            .iter()
            .map(|vertex| {
                (vertex.position[0] * vertex.position[0]
                    + vertex.position[1] * vertex.position[1]
                    + vertex.position[2] * vertex.position[2])
                    .sqrt()
            })
            .sum::<f32>()
            / mesh.vertices.len() as f32;

        mesh.taubin_smooth(3, 0.33, -0.34);

        let avg_radius_after = mesh
            .vertices
            .iter()
            .map(|vertex| {
                (vertex.position[0] * vertex.position[0]
                    + vertex.position[1] * vertex.position[1]
                    + vertex.position[2] * vertex.position[2])
                    .sqrt()
            })
            .sum::<f32>()
            / mesh.vertices.len() as f32;

        assert_eq!(mesh.vertices.len(), vertex_count);
        assert_eq!(mesh.indices.len(), index_count);
        assert!((avg_radius_after - avg_radius_before).abs() < 0.08);
    }

    #[test]
    fn feature_preserving_smoothing_keeps_sharp_separation() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [1.0, 0.0, 0.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 1.0],
                    normal: [1.0, 0.0, 0.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 1.0],
                    normal: [1.0, 0.0, 0.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 4, 5, 1, 3, 2],
            albedo_texture: None,
        };
        let z_before = mesh.vertices[1].position[2];

        mesh.taubin_smooth_feature_preserving(2, 0.28, -0.29, 0.55);

        let z_after = mesh.vertices[1].position[2];
        assert!(z_after - z_before < 0.2);
        assert_eq!(mesh.indices.len(), 9);
    }

    #[test]
    fn protected_feature_smoothing_limits_boundary_motion() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            albedo_texture: None,
        };
        mesh.indices = vec![0, 1, 2];
        let before = mesh.vertices[0].position;

        mesh.taubin_smooth_feature_preserving_protected(2, 0.28, -0.29, 0.4, 0.9);

        let after = mesh.vertices[0].position;
        let motion = ((after[0] - before[0]).powi(2)
            + (after[1] - before[1]).powi(2)
            + (after[2] - before[2]).powi(2))
        .sqrt();
        assert!(motion < 0.08);
    }

    #[test]
    fn local_curvature_hint_detects_normal_change() {
        let mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [1.0, 0.0, 0.0],
                    uv: [0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            albedo_texture: None,
        };

        let curvature = local_curvature_hint(&mesh);

        assert_eq!(curvature.len(), 4);
        assert!(curvature[0] > 0.1);
        assert!(curvature[1] < curvature[0]);
    }

    #[test]
    fn local_thickness_hint_detects_thin_opposing_layers() {
        let mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.05, 0.0, 0.01],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 0.05, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 0.0, 0.04],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.05, 0.0, 0.03],
                    normal: [0.0, 0.0, -1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 0.05, 0.04],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [1.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 5, 4],
            albedo_texture: None,
        };

        let thickness = local_thickness_hint(&mesh);

        assert_eq!(thickness.len(), 7);
        assert!(thickness[0] < thickness[6]);
        assert!(thickness[3] < thickness[6]);
    }

    #[test]
    fn stabilize_thin_shell_normals_aligns_opposite_layers() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.00],
                    normal: [0.2, 0.0, 0.98],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.05, 0.0, 0.01],
                    normal: [0.0, 0.1, 0.99],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 0.05, 0.00],
                    normal: [-0.1, 0.0, 0.99],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 0.0, 0.04],
                    normal: [0.1, 0.0, -0.99],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.05, 0.0, 0.03],
                    normal: [0.0, -0.2, -0.98],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 0.05, 0.04],
                    normal: [-0.15, 0.0, -0.98],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 5, 4],
            albedo_texture: None,
        };

        let before = super::dot3(mesh.vertices[0].normal, mesh.vertices[3].normal);
        mesh.stabilize_thin_shell_normals(0.3);
        let after = super::dot3(mesh.vertices[0].normal, mesh.vertices[3].normal);

        assert!(after < -0.6);
        assert!((after - before).abs() < 0.5);
    }

    #[test]
    fn stabilize_thin_shell_midlines_pulls_layers_toward_shared_center() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.00, 0.0, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.06, 0.0, 0.01],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.00, 0.06, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.02, 0.0, 0.05],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.08, 0.0, 0.04],
                    normal: [0.0, 0.0, -1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.02, 0.06, 0.05],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 5, 4],
            albedo_texture: None,
        };

        let before_mid = (mesh.vertices[0].position[0] + mesh.vertices[3].position[0]) * 0.5;
        let before_gap = (mesh.vertices[3].position[0] - mesh.vertices[0].position[0]).abs();
        mesh.stabilize_thin_shell_midlines(0.25);
        let after_mid = (mesh.vertices[0].position[0] + mesh.vertices[3].position[0]) * 0.5;
        let after_gap = (mesh.vertices[3].position[0] - mesh.vertices[0].position[0]).abs();

        assert!((after_mid - before_mid).abs() < 0.03);
        assert!(after_gap <= before_gap);
    }

    #[test]
    fn equalize_thin_shell_thickness_reduces_gap_variation() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.00, 0.0, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.06, 0.0, 0.01],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.00, 0.06, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.00, 0.0, 0.07],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.06, 0.0, 0.03],
                    normal: [0.0, 0.0, -1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.00, 0.06, 0.07],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 5, 4],
            albedo_texture: None,
        };

        let before_gap_a = (mesh.vertices[3].position[2] - mesh.vertices[0].position[2]).abs();
        let before_gap_b = (mesh.vertices[4].position[2] - mesh.vertices[1].position[2]).abs();
        let before_mean = (before_gap_a + before_gap_b) * 0.5;
        mesh.equalize_thin_shell_thickness(0.25);
        let after_gap_a = (mesh.vertices[3].position[2] - mesh.vertices[0].position[2]).abs();
        let after_gap_b = (mesh.vertices[4].position[2] - mesh.vertices[1].position[2]).abs();
        let after_delta = (after_gap_a - after_gap_b).abs();
        let after_mean = (after_gap_a + after_gap_b) * 0.5;

        assert!((after_mean - before_mean).abs() < 0.03);
        assert!(after_delta < 0.08);
    }

    #[test]
    fn round_boundary_rims_adjusts_open_boundary_vertices() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [1.2, 0.8, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            albedo_texture: None,
        };
        mesh.indices = vec![0, 1, 2];
        let before = mesh.vertices[2].position;

        let rounded = mesh.round_boundary_rims(0.2, 0.2);
        let after = mesh.vertices[2].position;

        assert!(rounded >= 1);
        assert!((after[0] - before[0]).abs() > 1e-4 || (after[1] - before[1]).abs() > 1e-4);
    }

    #[test]
    fn regularize_boundary_loop_sections_reduces_radius_variation() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.25, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.7, 1.05, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [-0.1, 1.15, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            albedo_texture: None,
        };
        mesh.indices = vec![0, 1, 2];

        let centroid_before = super::polygon_centroid(&mesh.vertices, &[0, 1, 2]);
        let radii_before = mesh
            .vertices
            .iter()
            .take(3)
            .map(|vertex| {
                let delta = [
                    vertex.position[0] - centroid_before[0],
                    vertex.position[1] - centroid_before[1],
                    vertex.position[2] - centroid_before[2],
                ];
                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
            })
            .collect::<Vec<_>>();
        let mean_before = radii_before.iter().sum::<f32>() / radii_before.len() as f32;
        let variation_before = radii_before
            .iter()
            .map(|radius| (radius - mean_before).abs())
            .sum::<f32>()
            / radii_before.len() as f32;

        let regularized = mesh.regularize_boundary_loop_sections(0.35, 0.2);

        let centroid_after = super::polygon_centroid(&mesh.vertices, &[0, 1, 2]);
        let radii_after = mesh
            .vertices
            .iter()
            .take(3)
            .map(|vertex| {
                let delta = [
                    vertex.position[0] - centroid_after[0],
                    vertex.position[1] - centroid_after[1],
                    vertex.position[2] - centroid_after[2],
                ];
                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
            })
            .collect::<Vec<_>>();
        let mean_after = radii_after.iter().sum::<f32>() / radii_after.len() as f32;
        let variation_after = radii_after
            .iter()
            .map(|radius| (radius - mean_after).abs())
            .sum::<f32>()
            / radii_after.len() as f32;
        let centroid_shift = ((centroid_after[0] - centroid_before[0]).powi(2)
            + (centroid_after[1] - centroid_before[1]).powi(2)
            + (centroid_after[2] - centroid_before[2]).powi(2))
        .sqrt();

        assert!(regularized >= 1);
        assert!(variation_after < variation_before);
        assert!(centroid_shift < 0.12);
        assert_eq!(mesh.indices.len(), 3);
    }

    #[test]
    fn regularize_boundary_loop_sections_reduces_loop_wobble() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.05],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.2, 0.1, -0.04],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.65, 1.1, 0.06],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [-0.05, 1.0, -0.03],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            albedo_texture: None,
        };

        let loop_vertices = vec![0_u32, 1, 2];
        let normal_before =
            super::normalize(super::polygon_newell_normal(&mesh.vertices, &loop_vertices));
        let centroid_before = super::polygon_centroid(&mesh.vertices, &loop_vertices);
        let wobble_before = loop_vertices
            .iter()
            .map(|&index| {
                super::dot3(
                    [
                        mesh.vertices[index as usize].position[0] - centroid_before[0],
                        mesh.vertices[index as usize].position[1] - centroid_before[1],
                        mesh.vertices[index as usize].position[2] - centroid_before[2],
                    ],
                    normal_before,
                )
                .abs()
            })
            .sum::<f32>()
            / loop_vertices.len() as f32;

        let regularized = mesh.regularize_boundary_loop_sections(0.4, 0.15);

        let normal_after =
            super::normalize(super::polygon_newell_normal(&mesh.vertices, &loop_vertices));
        let centroid_after = super::polygon_centroid(&mesh.vertices, &loop_vertices);
        let wobble_after = loop_vertices
            .iter()
            .map(|&index| {
                super::dot3(
                    [
                        mesh.vertices[index as usize].position[0] - centroid_after[0],
                        mesh.vertices[index as usize].position[1] - centroid_after[1],
                        mesh.vertices[index as usize].position[2] - centroid_after[2],
                    ],
                    normal_after,
                )
                .abs()
            })
            .sum::<f32>()
            / loop_vertices.len() as f32;

        assert!(regularized >= 1);
        assert!(wobble_after <= wobble_before + 1e-5);
        assert_eq!(mesh.indices.len(), 3);
    }

    #[test]
    fn stabilize_boundary_loop_shell_sections_adjusts_boundary_shells_without_drifting_midline() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.85, 0.0, 0.01],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.30, 0.78, -0.01],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.5, 1.0],
                },
                super::Vertex {
                    position: [0.0, 0.01, 0.10],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.85, -0.01, 0.06],
                    normal: [0.0, 0.0, -1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.30, 0.77, 0.11],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.5, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 5, 4],
            albedo_texture: None,
        };

        let before_positions = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position)
            .collect::<Vec<_>>();
        let mid_before = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position[2])
            .sum::<f32>()
            / mesh.vertices.len() as f32;

        let stabilized = mesh.stabilize_boundary_loop_shell_sections(0.35, 0.2);

        let moved = mesh
            .vertices
            .iter()
            .zip(before_positions.iter())
            .map(|(after, before)| {
                ((after.position[0] - before[0]).powi(2)
                    + (after.position[1] - before[1]).powi(2)
                    + (after.position[2] - before[2]).powi(2))
                .sqrt()
            })
            .sum::<f32>()
            / mesh.vertices.len() as f32;
        let mid_after = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position[2])
            .sum::<f32>()
            / mesh.vertices.len() as f32;

        assert!(stabilized >= 1);
        assert!(moved > 1e-4);
        assert!((mid_after - mid_before).abs() < 0.04);
        assert_eq!(mesh.indices.len(), 6);
    }

    #[test]
    fn shell_partner_quality_prefers_aligned_opposing_pairs() {
        let vertices = vec![
            super::Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            super::Vertex {
                position: [0.0, 0.02, 0.10],
                normal: [0.0, 0.0, -1.0],
                uv: [0.0, 0.0],
            },
            super::Vertex {
                position: [0.08, 0.09, 0.03],
                normal: [0.8, 0.0, 0.2],
                uv: [0.0, 0.0],
            },
        ];
        let thickness = vec![0.2, 0.2, 0.9];

        let good = super::find_boundary_shell_partner(
            &vertices,
            &thickness,
            0,
            vertices[0].normal,
            [1.0, 0.0, 0.0],
            0.12,
            0.24,
        )
        .expect("good partner");
        let noisy = super::shell_partner_quality(good.gap * 1.8, -0.25, 0.08, 0.12, 0.24);

        assert!(good.quality > noisy);
        assert!(good.quality > 0.45);
    }

    #[test]
    fn boundary_ring_distance_marks_interior_layers() {
        let adjacency = vec![
            vec![1, 3],
            vec![0, 2, 4],
            vec![1, 5],
            vec![0, 4, 6],
            vec![1, 3, 5, 7],
            vec![2, 4, 8],
            vec![3, 7],
            vec![4, 6, 8],
            vec![5, 7],
        ];
        let boundary = vec![true, true, true, true, false, true, true, true, true];

        let distances = super::boundary_ring_distance(&adjacency, &boundary, 2);

        assert_eq!(distances[0], Some(0));
        assert_eq!(distances[4], Some(1));
        assert_eq!(distances[8], Some(0));
    }

    #[test]
    fn boundary_shell_transition_quality_inherits_into_inner_ring() {
        let vertices = vec![
            super::Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            super::Vertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            super::Vertex {
                position: [0.5, 0.5, 0.03],
                normal: [0.0, 0.0, 1.0],
                uv: [0.5, 0.5],
            },
            super::Vertex {
                position: [0.0, 0.0, 0.10],
                normal: [0.0, 0.0, -1.0],
                uv: [0.0, 0.0],
            },
            super::Vertex {
                position: [1.0, 0.0, 0.11],
                normal: [0.0, 0.0, -1.0],
                uv: [1.0, 0.0],
            },
        ];
        let adjacency = vec![vec![1, 2], vec![0, 2], vec![0, 1], vec![4], vec![3]];
        let boundary = vec![true, true, false, true, true];
        let thickness = vec![0.2, 0.2, 0.45, 0.2, 0.2];

        let quality =
            super::boundary_shell_transition_quality(&vertices, &adjacency, &boundary, &thickness);

        assert!(quality[0] > 0.2 || quality[1] > 0.2);
        assert!(quality[2] > 0.05);
    }

    #[test]
    fn propagate_boundary_shell_transition_adjusts_inner_ring_vertices() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 1.0, 0.02],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.00],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.45, 0.45, 0.05],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.5, 0.5],
                },
                super::Vertex {
                    position: [0.0, 0.0, 0.10],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.11],
                    normal: [0.0, 0.0, -1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 1.0, 0.09],
                    normal: [0.0, 0.0, -1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.10],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.55, 0.55, 0.06],
                    normal: [0.0, 0.0, -1.0],
                    uv: [0.5, 0.5],
                },
            ],
            indices: vec![
                0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4, 5, 9, 6, 6, 9, 7, 7, 9, 8, 8, 9, 5,
            ],
            albedo_texture: None,
        };

        let before_inner = mesh.vertices[4].position;
        let touched = mesh.propagate_boundary_shell_transition(0.12, 0.08, 2);
        let after_inner = mesh.vertices[4].position;
        let moved = ((after_inner[0] - before_inner[0]).powi(2)
            + (after_inner[1] - before_inner[1]).powi(2)
            + (after_inner[2] - before_inner[2]).powi(2))
        .sqrt();

        assert!(touched >= 1);
        assert!(moved > 1e-4);
        assert_eq!(mesh.indices.len(), 24);
    }

    #[test]
    fn subdivides_large_triangles_and_preserves_extent() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [2.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 2.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            albedo_texture: None,
        };

        mesh.subdivide_large_triangles(1.0, 0.5);

        assert_eq!(mesh.indices.len(), 12);
        assert_eq!(mesh.vertices.len(), 6);
        let max_extent = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position[0].max(vertex.position[1]))
            .fold(0.0_f32, f32::max);
        assert!(max_extent >= 2.0);
    }

    #[test]
    fn fills_small_boundary_loops() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            albedo_texture: None,
        };

        let filled = mesh.fill_small_boundary_loops(6, 8.0, 2.0);

        assert!(filled >= 1);
        assert!(mesh.indices.len() > 3);
        assert!(mesh.vertices.len() > 4);
    }

    #[test]
    fn quality_gated_loop_fill_rejects_wobbly_boundary() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.2, 0.0, 1.4],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [1.4, 1.2, -1.3],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [-0.2, 1.3, 1.6],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            albedo_texture: None,
        };

        let filled = mesh.fill_small_boundary_loops(6, 8.0, 2.0);

        assert_eq!(filled, 0);
        assert_eq!(mesh.indices.len(), 3);
        assert_eq!(mesh.vertices.len(), 4);
    }

    #[test]
    fn boundary_loop_closure_quality_prefers_compact_planar_loops() {
        let good_vertices = vec![
            super::Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            super::Vertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            super::Vertex {
                position: [1.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            super::Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        let bad_vertices = vec![
            super::Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            super::Vertex {
                position: [1.0, 0.0, 0.5],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            super::Vertex {
                position: [1.3, 1.0, -0.6],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            super::Vertex {
                position: [0.0, 1.2, 0.7],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];

        let good = super::evaluate_boundary_loop_closure(&good_vertices, &[0, 1, 2, 3], 8.0, 2.0)
            .expect("good closure");
        let bad = super::evaluate_boundary_loop_closure(&bad_vertices, &[0, 1, 2, 3], 8.0, 2.0)
            .expect("bad closure");

        assert!(good.quality > bad.quality);
        assert!(good.quality > 0.5);
    }

    #[test]
    fn loop_fill_center_optimization_adjusts_center_in_plane() {
        let vertices = vec![
            super::Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            super::Vertex {
                position: [1.4, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            super::Vertex {
                position: [1.0, 1.1, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            super::Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        let loop_vertices = [0_u32, 1, 2, 3];
        let centroid = super::polygon_centroid(&vertices, &loop_vertices);
        let optimized = super::optimize_loop_fill_center(
            &vertices,
            &loop_vertices,
            centroid,
            [0.0, 0.0, 1.0],
            0.8,
        );
        let delta = [
            optimized[0] - centroid[0],
            optimized[1] - centroid[1],
            optimized[2] - centroid[2],
        ];
        let move_len = super::vector_length(delta);

        assert!(move_len > 1e-5);
        assert!(delta[2].abs() < 1e-5);
    }

    #[test]
    fn welds_duplicate_vertices_and_keeps_triangles_valid() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 1, 2],
            albedo_texture: None,
        };

        mesh.weld_vertices(1e-5);

        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices.len(), 6);
        for triangle in mesh.indices.chunks_exact(3) {
            assert_ne!(triangle[0], triangle[1]);
            assert_ne!(triangle[1], triangle[2]);
            assert_ne!(triangle[0], triangle[2]);
        }
    }

    #[test]
    fn generates_box_projected_uvs_within_zero_one() {
        let mut mesh = Mesh::uv_sphere(8, 12, 1.0);
        mesh.regenerate_uvs_box_projected(0.05);

        for vertex in &mesh.vertices {
            assert!((0.0..=1.0).contains(&vertex.uv[0]));
            assert!((0.0..=1.0).contains(&vertex.uv[1]));
        }
    }

    #[test]
    fn splits_vertices_for_box_projection_and_keeps_uvs_valid() {
        let mut mesh = Mesh::uv_sphere(8, 12, 1.0);
        let original_triangle_count = mesh.indices.len() / 3;

        mesh.split_vertices_for_box_projection(0.05);

        assert_eq!(mesh.indices.len() / 3, original_triangle_count);
        assert!(mesh.vertices.len() < mesh.indices.len());
        for vertex in &mesh.vertices {
            assert!((0.0..=1.0).contains(&vertex.uv[0]));
            assert!((0.0..=1.0).contains(&vertex.uv[1]));
        }
    }

    #[test]
    fn removes_small_triangles_and_unused_vertices() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [0.001, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 0.001, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 4, 5],
            albedo_texture: None,
        };

        mesh.remove_small_triangles(0.01);

        assert_eq!(mesh.indices.len(), 3);
        assert_eq!(mesh.vertices.len(), 3);
    }

    #[test]
    fn retains_only_significant_components() {
        let mut mesh = Mesh {
            vertices: vec![
                super::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                },
                super::Vertex {
                    position: [1.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 1.0],
                },
                super::Vertex {
                    position: [3.0, 3.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
                super::Vertex {
                    position: [3.2, 3.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                super::Vertex {
                    position: [3.0, 3.2, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2, 1, 3, 2, 4, 5, 6],
            albedo_texture: None,
        };

        mesh.retain_significant_components(2, 0.5);

        assert_eq!(mesh.indices.len(), 6);
        assert_eq!(mesh.vertices.len(), 4);
    }
}
