use rustdock_vina_split::{default_prefix, split_multimodel_pdbqt_streaming};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut input = None;
    let mut ligand_prefix = None;
    let mut flex_prefix = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => input = args.next(),
            "--ligand" => ligand_prefix = args.next(),
            "--flex" => flex_prefix = args.next(),
            "--help" => {
                println!("Usage: vina_split --input <PDBQT> [--ligand <prefix>] [--flex <prefix>]");
                return;
            }
            "--version" => {
                println!("AutoDock Vina PDBQT Split rust-port");
                return;
            }
            _ => {
                eprintln!("Unknown argument: {arg}");
                std::process::exit(1);
            }
        }
    }

    let Some(input) = input else {
        eprintln!("Missing input.");
        std::process::exit(1);
    };

    let ligand_prefix = ligand_prefix.unwrap_or_else(|| default_prefix(&input, "_ligand_"));
    let flex_prefix = flex_prefix.unwrap_or_else(|| default_prefix(&input, "_flex_"));
    if let Err(err) = split_multimodel_pdbqt_streaming(&input, &ligand_prefix, &flex_prefix) {
        eprintln!("\n\nPDBQT split error: {err}\n");
        std::process::exit(1);
    }
}
