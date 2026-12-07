//! Single-threaded inner-loop benchmark.
//!
//! cargo run --release -p rustdock-vina-core --example evalbench -- \
//!     RECEPTOR LIGAND CENTER_X CENTER_Y CENTER_Z SIZE_X SIZE_Y SIZE_Z [STEPS]
use rustdock_vina_core::common::Vec3;
use rustdock_vina_core::vina::Vina;
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 8 {
        return Err("usage: evalbench RECEPTOR LIGAND CX CY CZ SX SY SZ [STEPS]".into());
    }
    let num = |i: usize| args[i].parse::<f64>().map_err(|e| e.to_string());
    let steps = args.get(8).map(|s| s.parse::<u32>().unwrap());
    let mut vina = Vina::new("vina", 1, 42, false)?;
    vina.set_receptor(&args[0], "")?;
    vina.set_ligand_from_file(&args[1])?;
    let t = Instant::now();
    vina.compute_vina_maps(
        Vec3::new(num(2)?, num(3)?, num(4)?),
        Vec3::new(num(5)?, num(6)?, num(7)?),
        0.375,
        false,
    )?;
    println!(
        "maps                 {:>10.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    for (name, ns) in vina.bench_eval_parts(200_000)? {
        println!("{name:<20} {ns:>10.1} ns/eval");
    }
    let t = Instant::now();
    let e = vina.bench_single_chain(7, steps)?;
    println!(
        "single MC chain      {:>10.1} ms  best e = {e:.9}",
        t.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}
