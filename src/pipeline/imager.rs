use crate::error::Result;
use crate::mesh::Mesh;
use crate::pipeline::mesh_generator::{MeshGenerationReport, MeshGenerator};
use crate::pipeline::post_process::PostProcessor;
use crate::pipeline::sfm::{CameraOverride, SfmResult, StructureFromMotion};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    Cpu,
    Cuda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    D3D12,
    Vulkan,
    Auto,
}

#[derive(Debug, Clone)]
pub struct AIHoloImager {
    device: DeviceType,
    api: Api,
    tmp_dir: PathBuf,
    gpu_debug: bool,
    camera_override: Option<CameraOverride>,
}

impl AIHoloImager {
    pub fn new(device: DeviceType, api: Api, tmp_dir: PathBuf, gpu_debug: bool) -> Self {
        Self {
            device,
            api,
            tmp_dir,
            gpu_debug,
            camera_override: None,
        }
    }

    pub fn with_camera_override(mut self, camera_override: Option<CameraOverride>) -> Self {
        self.camera_override = camera_override;
        self
    }

    pub fn generate(
        &self,
        input_path: &Path,
        texture_size: u32,
        no_delight: bool,
    ) -> Result<(Mesh, SfmResult, MeshGenerationReport)> {
        if self.gpu_debug {
            println!(
                "Pipeline config: device={:?}, api={:?}, tmp_dir={}",
                self.device,
                self.api,
                self.tmp_dir.display()
            );
        }

        let sfm = StructureFromMotion::new(self.tmp_dir.clone(), self.gpu_debug)
            .with_camera_override(self.camera_override);
        let sfm_result = sfm.process(input_path, !no_delight)?;
        self.generate_from_sfm_result(sfm_result, texture_size)
    }

    pub fn generate_from_sfm_result(
        &self,
        sfm_result: SfmResult,
        texture_size: u32,
    ) -> Result<(Mesh, SfmResult, MeshGenerationReport)> {
        let mesh_generator = MeshGenerator::new(self.device, self.api, self.gpu_debug);
        let generated_mesh = mesh_generator.generate(&sfm_result, texture_size);

        let post_process = PostProcessor::new(self.gpu_debug);
        let mesh = post_process.finalize(generated_mesh.mesh, &sfm_result);
        Ok((mesh, sfm_result, generated_mesh.report))
    }
}
