use std::process::ExitCode;

fn main() -> ExitCode {
    match aiholoimager_rust::run(std::env::args_os()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::from(1)
        }
    }
}
