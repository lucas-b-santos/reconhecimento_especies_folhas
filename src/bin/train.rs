use trabalho_folhas::pipeline::{train};

use train::{run_pipeline};

use std::path::{Path};



fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_pipeline(
        &Path::new("/home/lucas/material/PID/images/recortes"),
        &Path::new("consolidated.csv"),
    )?;
    Ok(())
}