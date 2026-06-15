use std::path::PathBuf;

fn main() {
    let mut mesh = aiholoimager_rust::Mesh::uv_sphere(12, 18, 1.0);
    mesh.regenerate_uvs_box_projected(0.04);
    mesh.albedo_texture = Some(aiholoimager_rust::mesh::TextureImage {
        width: 2,
        height: 2,
        data_rgba8: vec![
            255, 180, 120, 255, 120, 180, 255, 255, 120, 255, 180, 255, 255, 255, 255, 255,
        ],
    });

    let output = PathBuf::from("sample_input")
        .join("Output")
        .join("example_sphere.obj");
    aiholoimager_rust::save_mesh(&mesh, &output).expect("obj export should succeed");
    println!("Saved {}", output.display());
}
