use aiholoimager_rust::Mesh;

fn main() {
    let mut mesh = Mesh {
        vertices: vec![
            aiholoimager_rust::mesh::Vertex {
                position: [0.0, 0.0, 0.00],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [1.0, 0.0, 0.00],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [1.0, 1.0, 0.02],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [0.0, 1.0, 0.00],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [0.45, 0.45, 0.05],
                normal: [0.0, 0.0, 1.0],
                uv: [0.5, 0.5],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [0.0, 0.0, 0.10],
                normal: [0.0, 0.0, -1.0],
                uv: [0.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [1.0, 0.0, 0.11],
                normal: [0.0, 0.0, -1.0],
                uv: [1.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [1.0, 1.0, 0.09],
                normal: [0.0, 0.0, -1.0],
                uv: [1.0, 1.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [0.0, 1.0, 0.10],
                normal: [0.0, 0.0, -1.0],
                uv: [0.0, 1.0],
            },
            aiholoimager_rust::mesh::Vertex {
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

    let before = mesh.vertices[4].position;
    let touched = mesh.propagate_boundary_shell_transition(0.12, 0.08, 2);
    let after = mesh.vertices[4].position;
    println!(
        "transition_vertices={}, inner_move=({:.4},{:.4},{:.4})",
        touched,
        after[0] - before[0],
        after[1] - before[1],
        after[2] - before[2]
    );
}
