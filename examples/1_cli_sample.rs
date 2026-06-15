use std::ffi::OsString;

fn main() {
    let args = vec![
        OsString::from("AIHoloImager_rust"),
        OsString::from("--input-path"),
        OsString::from("sample_input"),
        OsString::from("--gpu-debug"),
    ];

    aiholoimager_rust::run(args).expect("sample pipeline run should succeed");
}
