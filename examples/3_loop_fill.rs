use aiholoimager_rust::Mesh;

fn main() {
    let mut mesh = Mesh {
        vertices: vec![
            aiholoimager_rust::mesh::Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [1.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            aiholoimager_rust::mesh::Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ],
        indices: vec![0, 1, 2],
        albedo_texture: None,
    };

    let filled = mesh.fill_small_boundary_loops(6, 8.0, 2.0);
    println!(
        "filled_loops={}, vertices={}, triangles={}",
        filled,
        mesh.vertices.len(),
        mesh.indices.len() / 3
    );
}
