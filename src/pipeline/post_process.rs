use crate::mesh::Mesh;
use crate::pipeline::sfm::SfmResult;

#[derive(Debug, Clone)]
pub struct PostProcessor {
    verbose: bool,
}

impl PostProcessor {
    pub fn new(verbose: bool) -> Self {
        Self { verbose }
    }

    pub fn finalize(&self, mut mesh: Mesh, sfm_result: &SfmResult) -> Mesh {
        let trajectory_span = sfm_result
            .camera_poses
            .last()
            .map(|pose| pose.translation[2])
            .unwrap_or(0.0);
        let mean_pair_score = if sfm_result.pair_matches.is_empty() {
            0.0
        } else {
            sfm_result
                .pair_matches
                .iter()
                .map(|pair| pair.mean_score)
                .sum::<f32>()
                / sfm_result.pair_matches.len() as f32
        };
        let rotation = if sfm_result.delight_applied {
            0.15
        } else {
            0.3
        } + sfm_result.feature_strength * 0.08
            + mean_pair_score * 0.04
            + sfm_result.pose_stability * 0.03;
        mesh.rotate_y(rotation);
        mesh.translate(sfm_result.center_offset);
        mesh.translate([0.0, trajectory_span * 0.02, 0.0]);
        mesh.translate([0.0, sfm_result.track_consistency * 0.01, 0.0]);
        let smooth_iterations = if mesh.indices.len() / 3 > 24 { 2 } else { 1 };
        let lambda = (0.22 + sfm_result.pose_stability * 0.10).clamp(0.20, 0.34);
        let mu = (-(lambda + 0.02)).clamp(-0.36, -0.22);
        let normal_threshold = (0.42 + sfm_result.track_consistency * 0.18).clamp(0.42, 0.72);
        let boundary_preservation =
            (0.55 + (1.0 - sfm_result.reconstruction_quality) * 0.20).clamp(0.45, 0.78);
        mesh.taubin_smooth_feature_preserving_protected(
            smooth_iterations,
            lambda,
            mu,
            normal_threshold,
            boundary_preservation,
        );
        let shell_normal_strength =
            (0.18 + (1.0 - sfm_result.reconstruction_quality) * 0.20).clamp(0.16, 0.34);
        mesh.stabilize_thin_shell_normals(shell_normal_strength);
        let shell_midline_strength =
            (0.12 + (1.0 - sfm_result.reconstruction_quality) * 0.16).clamp(0.10, 0.26);
        mesh.stabilize_thin_shell_midlines(shell_midline_strength);
        let shell_thickness_strength =
            (0.10 + (1.0 - sfm_result.reconstruction_quality) * 0.14).clamp(0.08, 0.22);
        mesh.equalize_thin_shell_thickness(shell_thickness_strength);
        let rim_position_strength =
            (0.10 + (1.0 - sfm_result.reconstruction_quality) * 0.10).clamp(0.08, 0.18);
        let rim_normal_strength =
            (0.16 + (1.0 - sfm_result.reconstruction_quality) * 0.12).clamp(0.14, 0.26);
        let rounded_rims = mesh.round_boundary_rims(rim_position_strength, rim_normal_strength);
        let loop_section_position_strength =
            (0.08 + (1.0 - sfm_result.reconstruction_quality) * 0.08).clamp(0.06, 0.16);
        let loop_section_normal_strength =
            (0.10 + (1.0 - sfm_result.reconstruction_quality) * 0.10).clamp(0.08, 0.20);
        let regularized_loops = mesh.regularize_boundary_loop_sections(
            loop_section_position_strength,
            loop_section_normal_strength,
        );
        let loop_shell_position_strength =
            (0.06 + (1.0 - sfm_result.reconstruction_quality) * 0.08).clamp(0.05, 0.14);
        let loop_shell_normal_strength =
            (0.08 + (1.0 - sfm_result.reconstruction_quality) * 0.08).clamp(0.06, 0.16);
        let shell_regularized_loops = mesh.stabilize_boundary_loop_shell_sections(
            loop_shell_position_strength,
            loop_shell_normal_strength,
        );
        let transition_position_strength =
            (0.04 + (1.0 - sfm_result.reconstruction_quality) * 0.06).clamp(0.03, 0.10);
        let transition_normal_strength =
            (0.05 + (1.0 - sfm_result.reconstruction_quality) * 0.07).clamp(0.04, 0.12);
        let transition_shell_vertices = mesh.propagate_boundary_shell_transition(
            transition_position_strength,
            transition_normal_strength,
            2,
        );

        if self.verbose {
            println!(
                "Post stage: rotated {:.2} rad, translated by [{:.3}, {:.3}, {:.3}], trajectory_span={:.3}, pair_score={:.3}, pose_stability={:.3}, track_consistency={:.3}, smooth_iters={}, lambda={:.2}, mu={:.2}, normal_threshold={:.2}, boundary_preservation={:.2}, shell_normal_strength={:.2}, shell_midline_strength={:.2}, shell_thickness_strength={:.2}, rounded_rims={}, rim_position_strength={:.2}, rim_normal_strength={:.2}, regularized_loops={}, loop_section_position_strength={:.2}, loop_section_normal_strength={:.2}, shell_regularized_loops={}, loop_shell_position_strength={:.2}, loop_shell_normal_strength={:.2}, transition_shell_vertices={}, transition_position_strength={:.2}, transition_normal_strength={:.2}",
                rotation,
                sfm_result.center_offset[0],
                sfm_result.center_offset[1],
                sfm_result.center_offset[2],
                trajectory_span,
                mean_pair_score,
                sfm_result.pose_stability,
                sfm_result.track_consistency,
                smooth_iterations,
                lambda,
                mu,
                normal_threshold,
                boundary_preservation,
                shell_normal_strength,
                shell_midline_strength,
                shell_thickness_strength,
                rounded_rims,
                rim_position_strength,
                rim_normal_strength,
                regularized_loops,
                loop_section_position_strength,
                loop_section_normal_strength,
                shell_regularized_loops,
                loop_shell_position_strength,
                loop_shell_normal_strength,
                transition_shell_vertices,
                transition_position_strength,
                transition_normal_strength
            );
        }

        mesh
    }
}
