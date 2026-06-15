use aiholoimager_rust::Mesh;

fn main() {
    let mut mesh = Mesh {
        vertices: vec![
            aiholoimager_rust::mesh::Vertex {
                position: [0.0, 0.0, 0.05],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [1.2, 0.1, -0.04],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [0.65, 1.1, 0.06],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
        ],
        indices: vec![0, 1, 2],
        albedo_texture: None,
    };

    let before = mesh.vertices[1].position;
    let loops = mesh.regularize_boundary_loop_sections(0.4, 0.15);
    let after = mesh.vertices[1].position;
    println!(
        "regularized_loops={}, moved=({:.4},{:.4},{:.4})",
        loops,
        after[0] - before[0],
        after[1] - before[1],
        after[2] - before[2]
    );
}
