use std::fs::ReadDir;
use std::path::{Path, PathBuf};

use reqwest::IntoUrl;
use tokio::io::AsyncWriteExt;
use tokio::runtime::Runtime;
use tokio_stream::StreamExt;
use zip::ZipArchive;

use crate::TripletLossPreprocessingError;

static KEYSTROKE_FILE_ENDINGS: [&str; 2] = [".csv", ".txt"];
static KEYSTROKE_FILE_NAMES: [&str; 2] = ["_keystrokes.csv", "_keystrokes.txt"];

pub fn get_keystroke_file_names(
    data_dir: ReadDir,
) -> Result<Vec<PathBuf>, TripletLossPreprocessingError> {
    let mut res = Vec::new();
    for entry in data_dir {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let file = entry.file_name().to_str().unwrap().to_string();
            for file_ext in KEYSTROKE_FILE_NAMES {
                if file.ends_with(file_ext) {
                    res.push(entry.path());
                }
            }
        }
    }
    Ok(res)
}

pub fn traverse_until_data_found(
    zip_target_dir: impl AsRef<Path> + Sized,
) -> Result<PathBuf, TripletLossPreprocessingError> {
    let mut file_path = zip_target_dir.as_ref().to_path_buf();
    loop {
        let dir = std::fs::read_dir(file_path.as_path())?.collect::<Vec<_>>();
        if dir.is_empty() {
            return Err(TripletLossPreprocessingError::FindingFilesError);
        }
        for entry in dir {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                file_path = entry.path();
                continue;
            } else if entry.file_type()?.is_file() {
                let file = entry.file_name().to_str().unwrap().to_string();
                for file_ext in KEYSTROKE_FILE_ENDINGS {
                    if file.ends_with(file_ext) {
                        return Ok(file_path);
                    }
                }
            }
        }
    }
}

pub fn download_zip(
    url: impl IntoUrl,
    file_path: impl AsRef<Path>,
) -> Result<(), TripletLossPreprocessingError> {
    if let Some(parent) = file_path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    // doing it async saves ram
    let rt = Runtime::new()?;
    rt.block_on(async {
        let mut file = tokio::fs::File::create(file_path).await?;
        let mut stream = reqwest::get(url).await?.bytes_stream();
        println!("Downloading dataset file");
        while let Some(chunk_result) = stream.next().await {
            let chunk = chunk_result?;
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        println!("Download complete");
        Ok(())
    })
}

pub fn extract_zip(
    zip_path: impl AsRef<Path>,
    target_dir: impl AsRef<Path>,
) -> Result<(), TripletLossPreprocessingError> {
    let file = std::fs::File::open(&zip_path)?;
    let mut archive = ZipArchive::new(file)?;
    println!("Extracting file");
    archive.extract(&target_dir)?;
    println!("Extraction complete");
    Ok(())
}
