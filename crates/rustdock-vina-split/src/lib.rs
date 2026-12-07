use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Seek, Write};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SplitModel {
    pub ligand: Vec<String>,
    pub flex: Vec<String>,
}

pub fn default_prefix(input_name: &str, add: &str) -> String {
    let stem = input_name.strip_suffix(".pdbqt").unwrap_or(input_name);
    format!("{stem}{add}")
}

pub fn parse_multimodel_pdbqt_reader<R: BufRead>(reader: R) -> Result<Vec<SplitModel>, String> {
    let mut models = Vec::new();
    let mut parsing_model = false;
    let mut parsing_ligand = true;

    for (line_index, line) in reader.lines().enumerate() {
        let count = line_index + 1;
        let line = line.map_err(|err| err.to_string())?;
        if line.starts_with("MODEL") {
            if parsing_model || !parsing_ligand {
                return Err(format!("Misplaced MODEL tag at line {count}."));
            }
            models.push(SplitModel::default());
            parsing_model = true;
        } else if line.starts_with("ENDMDL") {
            if !parsing_model || !parsing_ligand {
                return Err(format!("Misplaced ENDMDL tag at line {count}."));
            }
            parsing_model = false;
        } else if line.starts_with("BEGIN_RES") {
            if !parsing_model || !parsing_ligand {
                return Err(format!("Misplaced BEGIN_RES tag at line {count}."));
            }
            parsing_ligand = false;
            models.last_mut().expect("model exists").flex.push(line);
        } else if line.starts_with("END_RES") {
            if !parsing_model || parsing_ligand {
                return Err(format!("Misplaced END_RES tag at line {count}."));
            }
            parsing_ligand = true;
            models.last_mut().expect("model exists").flex.push(line);
        } else {
            if !parsing_model {
                return Err(format!("Input occurs outside MODEL at line {count}."));
            }
            if parsing_ligand {
                models.last_mut().expect("model exists").ligand.push(line);
            } else {
                models.last_mut().expect("model exists").flex.push(line);
            }
        }
    }

    if parsing_model {
        return Err("Missing ENDMDL tag at line EOF.".to_string());
    }
    Ok(models)
}

pub fn parse_multimodel_pdbqt(path: impl AsRef<Path>) -> Result<Vec<SplitModel>, String> {
    let input = File::open(path).map_err(|err| err.to_string())?;
    parse_multimodel_pdbqt_reader(BufReader::new(input))
}

pub fn write_pdbqt(lines: &[String], name: impl AsRef<Path>) -> Result<(), String> {
    if lines.is_empty() {
        return Ok(());
    }
    let file = File::create(name).map_err(|err| err.to_string())?;
    let mut out = BufWriter::new(file);
    for line in lines {
        writeln!(out, "{line}").map_err(|err| err.to_string())?;
    }
    out.flush().map_err(|err| err.to_string())
}

fn trim_line_end(line: &str) -> &str {
    let line = line.strip_suffix('\n').unwrap_or(line);
    line.strip_suffix('\r').unwrap_or(line)
}

/// Validates a multi-model PDBQT stream and returns the number of `MODEL` blocks
/// without retaining model lines in memory.
fn count_and_validate_models<R: BufRead>(reader: &mut R) -> Result<usize, String> {
    let mut models = 0usize;
    let mut parsing_model = false;
    let mut parsing_ligand = true;
    let mut line = String::new();
    let mut count = 0usize;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|err| err.to_string())?;
        if n == 0 {
            break;
        }
        count += 1;
        let text = trim_line_end(&line);
        if text.starts_with("MODEL") {
            if parsing_model || !parsing_ligand {
                return Err(format!("Misplaced MODEL tag at line {count}."));
            }
            models += 1;
            parsing_model = true;
        } else if text.starts_with("ENDMDL") {
            if !parsing_model || !parsing_ligand {
                return Err(format!("Misplaced ENDMDL tag at line {count}."));
            }
            parsing_model = false;
        } else if text.starts_with("BEGIN_RES") {
            if !parsing_model || !parsing_ligand {
                return Err(format!("Misplaced BEGIN_RES tag at line {count}."));
            }
            parsing_ligand = false;
        } else if text.starts_with("END_RES") {
            if !parsing_model || parsing_ligand {
                return Err(format!("Misplaced END_RES tag at line {count}."));
            }
            parsing_ligand = true;
        } else if !parsing_model {
            return Err(format!("Input occurs outside MODEL at line {count}."));
        }
    }

    if parsing_model {
        return Err("Missing ENDMDL tag at line EOF.".to_string());
    }
    Ok(models)
}

/// Streams a multi-model PDBQT file directly into buffered output files without
/// buffering all models in memory.
///
/// Pass 1 validates syntax and counts `MODEL` blocks so output filenames are
/// zero-padded identically to [`output_names`] and no partial output files are
/// created on parse errors. Pass 2 streams each model line-by-line to buffered
/// ligand/flex output files.
pub fn split_multimodel_pdbqt_streaming(
    input: impl AsRef<Path>,
    ligand_prefix: &str,
    flex_prefix: &str,
) -> Result<usize, String> {
    let file = File::open(input.as_ref()).map_err(|err| err.to_string())?;
    let mut reader = BufReader::new(file);
    let model_count = count_and_validate_models(&mut reader)?;
    if model_count == 0 {
        return Ok(0);
    }

    reader.rewind().map_err(|err| err.to_string())?;
    let width = model_count.to_string().len();

    let mut model_index = 0usize;
    let mut parsing_ligand = true;
    let mut ligand_out: Option<BufWriter<File>> = None;
    let mut flex_out: Option<BufWriter<File>> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|err| err.to_string())?;
        if n == 0 {
            break;
        }
        let text = trim_line_end(&line);
        if text.starts_with("MODEL") {
            model_index += 1;
            parsing_ligand = true;
        } else if text.starts_with("ENDMDL") {
            if let Some(mut w) = ligand_out.take() {
                w.flush().map_err(|err| err.to_string())?;
            }
            if let Some(mut w) = flex_out.take() {
                w.flush().map_err(|err| err.to_string())?;
            }
        } else if text.starts_with("BEGIN_RES") {
            parsing_ligand = false;
            let writer = match flex_out.as_mut() {
                Some(w) => w,
                None => {
                    let name = format!("{flex_prefix}{model_index:0width$}.pdbqt");
                    let f = File::create(&name).map_err(|err| err.to_string())?;
                    flex_out.insert(BufWriter::new(f))
                }
            };
            writeln!(writer, "{text}").map_err(|err| err.to_string())?;
        } else if text.starts_with("END_RES") {
            parsing_ligand = true;
            let writer = flex_out.as_mut().expect("flex writer exists");
            writeln!(writer, "{text}").map_err(|err| err.to_string())?;
        } else if parsing_ligand {
            let writer = match ligand_out.as_mut() {
                Some(w) => w,
                None => {
                    let name = format!("{ligand_prefix}{model_index:0width$}.pdbqt");
                    let f = File::create(&name).map_err(|err| err.to_string())?;
                    ligand_out.insert(BufWriter::new(f))
                }
            };
            writeln!(writer, "{text}").map_err(|err| err.to_string())?;
        } else {
            let writer = flex_out.as_mut().expect("flex writer exists");
            writeln!(writer, "{text}").map_err(|err| err.to_string())?;
        }
    }

    Ok(model_count)
}

pub fn output_names(count: usize, ligand_prefix: &str, flex_prefix: &str) -> Vec<(String, String)> {
    let width = count.to_string().len();
    (1..=count)
        .map(|index| {
            let add = format!("{index:0width$}.pdbqt");
            (
                format!("{ligand_prefix}{add}"),
                format!("{flex_prefix}{add}"),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ligand_and_flex_blocks() {
        let input = "MODEL 1\nLIG\nBEGIN_RES\nFLEX\nEND_RES\nENDMDL\n";
        let models = parse_multimodel_pdbqt_reader(input.as_bytes()).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].ligand, vec!["LIG"]);
        assert_eq!(models[0].flex, vec!["BEGIN_RES", "FLEX", "END_RES"]);
    }

    #[test]
    fn derives_prefix_and_numbered_outputs() {
        assert_eq!(default_prefix("x.pdbqt", "_ligand_"), "x_ligand_");
        assert_eq!(
            output_names(12, "lig_", "flex_")[0],
            ("lig_01.pdbqt".to_string(), "flex_01.pdbqt".to_string())
        );
    }

    #[test]
    fn streaming_split_matches_buffered_parse_and_write() {
        let dir = std::env::temp_dir().join(format!(
            "rustdock-vina-split-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let input_path = dir.join("multi.pdbqt");
        let mut content = String::new();
        for i in 1..=10 {
            content.push_str(&format!("MODEL {i}\nLIG_LINE_{i}\n"));
            if i % 2 == 0 {
                content.push_str(&format!("BEGIN_RES\nFLEX_LINE_{i}\nEND_RES\n"));
            }
            content.push_str("ENDMDL\n");
        }
        std::fs::write(&input_path, &content).unwrap();

        let stream_lig = dir.join("stream_lig_").to_string_lossy().into_owned();
        let stream_flex = dir.join("stream_flex_").to_string_lossy().into_owned();
        let count =
            split_multimodel_pdbqt_streaming(&input_path, &stream_lig, &stream_flex).unwrap();
        assert_eq!(count, 10);

        let ref_lig = dir.join("ref_lig_").to_string_lossy().into_owned();
        let ref_flex = dir.join("ref_flex_").to_string_lossy().into_owned();
        let models = parse_multimodel_pdbqt(&input_path).unwrap();
        assert_eq!(models.len(), count);
        for (model, (l_name, f_name)) in
            models
                .iter()
                .zip(output_names(models.len(), &ref_lig, &ref_flex))
        {
            write_pdbqt(&model.ligand, &l_name).unwrap();
            write_pdbqt(&model.flex, &f_name).unwrap();
        }

        for ((sl, sf), (rl, rf)) in output_names(count, &stream_lig, &stream_flex)
            .into_iter()
            .zip(output_names(count, &ref_lig, &ref_flex))
        {
            assert_eq!(
                std::fs::read_to_string(&sl).unwrap(),
                std::fs::read_to_string(&rl).unwrap()
            );
            assert_eq!(Path::new(&sf).exists(), Path::new(&rf).exists());
            if Path::new(&rf).exists() {
                assert_eq!(
                    std::fs::read_to_string(&sf).unwrap(),
                    std::fs::read_to_string(&rf).unwrap()
                );
            }
        }

        // Parse error must fail in Pass 1 without creating any partial files.
        let bad_path = dir.join("bad.pdbqt");
        std::fs::write(&bad_path, "MODEL 1\nLIG\nENDMDL\nMODEL 2\nUNCLOSED\n").unwrap();
        let bad_lig = dir.join("bad_lig_").to_string_lossy().into_owned();
        let bad_flex = dir.join("bad_flex_").to_string_lossy().into_owned();
        assert!(split_multimodel_pdbqt_streaming(&bad_path, &bad_lig, &bad_flex).is_err());
        assert!(!Path::new(&format!("{bad_lig}1.pdbqt")).exists());

        std::fs::remove_dir_all(dir).unwrap();
    }
}
