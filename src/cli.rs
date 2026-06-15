use crate::error::{Error, Result};
use crate::pipeline::{Api, CameraIntrinsicsSource, CameraOverride, DeviceType};
use std::ffi::OsString;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct CliOptions {
    pub input_path: Option<PathBuf>,
    pub dataset_root: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub device: DeviceType,
    pub api: Api,
    pub no_delight: bool,
    pub gpu_debug: bool,
    pub camera_override: Option<CameraOverride>,
    pub show_help: bool,
    pub show_version: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            input_path: None,
            dataset_root: None,
            output_path: None,
            device: DeviceType::Cuda,
            api: Api::Auto,
            no_delight: false,
            gpu_debug: false,
            camera_override: None,
            show_help: false,
            show_version: false,
        }
    }
}

pub fn parse_args<I>(args: I) -> Result<CliOptions>
where
    I: IntoIterator<Item = OsString>,
{
    let mut options = CliOptions::default();
    let mut iter = args.into_iter();
    let _program_name = iter.next();

    while let Some(arg) = iter.next() {
        let arg = arg
            .into_string()
            .map_err(|_| Error::Argument("Arguments must be valid UTF-8".to_string()))?;

        match arg.as_str() {
            "-H" | "--help" => options.show_help = true,
            "-v" | "--version" => options.show_version = true,
            "--no-delight" => options.no_delight = true,
            "--gpu-debug" => options.gpu_debug = true,
            "-I" | "--input-path" => {
                options.input_path = Some(next_path(&mut iter, &arg)?);
            }
            "--dataset-root" => {
                options.dataset_root = Some(next_path(&mut iter, &arg)?);
            }
            "-O" | "--output-path" => {
                options.output_path = Some(next_path(&mut iter, &arg)?);
            }
            "-D" | "--device" => {
                let value = next_string(&mut iter, &arg)?;
                options.device = parse_device(&value)?;
            }
            "--api" => {
                let value = next_string(&mut iter, &arg)?;
                options.api = parse_api(&value)?;
            }
            "--focal-length-mm" => {
                let value = next_string(&mut iter, &arg)?;
                let camera = camera_override_mut(&mut options);
                camera.focal_length_mm = Some(parse_positive_f32(&value, "--focal-length-mm")?);
                camera.focal_length_source = Some(CameraIntrinsicsSource::PhysicalFocalOverride);
            }
            "--equiv-focal-length-mm" => {
                let value = next_string(&mut iter, &arg)?;
                let camera = camera_override_mut(&mut options);
                camera.equivalent_focal_length_mm =
                    Some(parse_positive_f32(&value, "--equiv-focal-length-mm")?);
                camera.equivalent_focal_length_source =
                    Some(CameraIntrinsicsSource::EquivalentFocalOverride);
            }
            "--radial-k1" => {
                let value = next_string(&mut iter, &arg)?;
                camera_override_mut(&mut options).radial_k1 =
                    Some(parse_finite_f32(&value, "--radial-k1")?);
            }
            "--radial-k2" => {
                let value = next_string(&mut iter, &arg)?;
                camera_override_mut(&mut options).radial_k2 =
                    Some(parse_finite_f32(&value, "--radial-k2")?);
            }
            _ => {
                return Err(Error::Argument(format!(
                    "Unsupported argument {arg}. Use --help for usage."
                )));
            }
        }
    }

    Ok(options)
}

pub fn help_text() -> &'static str {
    concat!(
        "AIHoloImager_rust: Rust recreation of the AIHoloImager pipeline.\n\n",
        "Usage:\n",
        "  AIHoloImager_rust --input-path <path> [options]\n\n",
        "  AIHoloImager_rust --dataset-root <dir> [options]\n\n",
        "Options:\n",
        "  -H, --help              Produce help message.\n",
        "  -I, --input-path        Input image directory or a single image file.\n",
        "      --dataset-root      Batch-regression root containing image-set subdirectories.\n",
        "  -O, --output-path       Output mesh path (default: <input-dir>/Output/Mesh.glb).\n",
        "                          In --dataset-root mode this is an output directory\n",
        "                          (default: <dataset-root>/BatchOutput).\n",
        "                          Also writes ReconstructionReport.json, SparsePoints.ply,\n",
        "                          DensePoints.ply, DenseDepthGrid.csv, DenseTsdfVoxels.csv,\n",
        "                          DenseTsdfSurface.ply, DenseTsdfMesh.ply,\n",
        "                          DatasetRegressionSummary.json, and CameraPoses.csv beside the mesh.\n",
        "  -D, --device            Inference device (cuda or cpu; cuda by default).\n",
        "      --no-delight        Disable delight stage metadata.\n",
        "      --gpu-debug         Enable verbose pipeline logging.\n",
        "      --api               Select api metadata (auto, d3d12, or vulkan).\n",
        "      --focal-length-mm   Physical focal length metadata override.\n",
        "      --equiv-focal-length-mm\n",
        "                          35mm-equivalent focal length for pinhole intrinsics.\n",
        "      --radial-k1         Radial distortion k1 placeholder for normalized coordinates.\n",
        "      --radial-k2         Radial distortion k2 placeholder for normalized coordinates.\n",
        "  -v, --version           Version.\n"
    )
}

fn camera_override_mut(options: &mut CliOptions) -> &mut CameraOverride {
    options
        .camera_override
        .get_or_insert_with(CameraOverride::default)
}

fn next_path<I>(iter: &mut I, flag: &str) -> Result<PathBuf>
where
    I: Iterator<Item = OsString>,
{
    iter.next()
        .ok_or_else(|| Error::Argument(format!("Missing value for {flag}")))
        .map(PathBuf::from)
}

fn next_string<I>(iter: &mut I, flag: &str) -> Result<String>
where
    I: Iterator<Item = OsString>,
{
    iter.next()
        .ok_or_else(|| Error::Argument(format!("Missing value for {flag}")))?
        .into_string()
        .map_err(|_| Error::Argument(format!("Value for {flag} must be valid UTF-8")))
}

fn parse_device(value: &str) -> Result<DeviceType> {
    match value.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceType::Cpu),
        "cuda" => Ok(DeviceType::Cuda),
        _ => Err(Error::Argument(format!(
            "Unsupported device {value}. Use cpu or cuda."
        ))),
    }
}

fn parse_api(value: &str) -> Result<Api> {
    match value.to_ascii_lowercase().as_str() {
        "auto" => Ok(Api::Auto),
        "d3d12" => Ok(Api::D3D12),
        "vulkan" => Ok(Api::Vulkan),
        _ => Err(Error::Argument(format!(
            "Unsupported API {value}. Use auto, d3d12, or vulkan."
        ))),
    }
}

fn parse_positive_f32(value: &str, flag: &str) -> Result<f32> {
    let parsed = parse_finite_f32(value, flag)?;
    if parsed.is_finite() && parsed > 0.0 {
        Ok(parsed)
    } else {
        Err(Error::Argument(format!(
            "Value for {flag} must be a positive finite number"
        )))
    }
}

fn parse_finite_f32(value: &str, flag: &str) -> Result<f32> {
    let parsed = value
        .parse::<f32>()
        .map_err(|_| Error::Argument(format!("Value for {flag} must be a number")))?;
    if parsed.is_finite() {
        Ok(parsed)
    } else {
        Err(Error::Argument(format!(
            "Value for {flag} must be a finite number"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::parse_args;
    use crate::pipeline::{Api, CameraIntrinsicsSource, DeviceType};
    use std::ffi::OsString;
    use std::path::PathBuf;

    #[test]
    fn parses_original_style_flags() {
        let args = vec![
            OsString::from("AIHoloImager_rust"),
            OsString::from("-I"),
            OsString::from("images"),
            OsString::from("-D"),
            OsString::from("cpu"),
            OsString::from("--dataset-root"),
            OsString::from("dataset"),
            OsString::from("--api"),
            OsString::from("vulkan"),
            OsString::from("--no-delight"),
            OsString::from("--focal-length-mm"),
            OsString::from("4.941"),
            OsString::from("--equiv-focal-length-mm"),
            OsString::from("26"),
            OsString::from("--radial-k1"),
            OsString::from("-0.12"),
            OsString::from("--radial-k2"),
            OsString::from("0.03"),
        ];

        let options = parse_args(args).expect("cli parsing should succeed");
        assert_eq!(
            options.input_path.expect("input path"),
            PathBuf::from("images")
        );
        assert_eq!(
            options.dataset_root.expect("dataset root"),
            PathBuf::from("dataset")
        );
        assert_eq!(options.device, DeviceType::Cpu);
        assert_eq!(options.api, Api::Vulkan);
        assert!(options.no_delight);
        let camera = options.camera_override.expect("camera override");
        assert_eq!(camera.focal_length_mm, Some(4.941));
        assert_eq!(camera.equivalent_focal_length_mm, Some(26.0));
        assert_eq!(
            camera.focal_length_source,
            Some(CameraIntrinsicsSource::PhysicalFocalOverride)
        );
        assert_eq!(
            camera.equivalent_focal_length_source,
            Some(CameraIntrinsicsSource::EquivalentFocalOverride)
        );
        assert_eq!(camera.radial_k1, Some(-0.12));
        assert_eq!(camera.radial_k2, Some(0.03));
    }
}
