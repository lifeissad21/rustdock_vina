use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn compile_metallib(out_dir: &Path, variant: &str, math_flag: &str) -> bool {
    let air = out_dir.join(format!("grid_score_{variant}.air"));
    let metallib = out_dir.join(format!("grid_score_{variant}.metallib"));

    let compiled = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-c",
            "metal/grid_score.metal",
            "-O2",
            "-mmacosx-version-min=13.0",
            math_flag,
            "-o",
        ])
        .arg(&air)
        .status()
        .is_ok_and(|s| s.success());
    if !compiled {
        return false;
    }

    Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air)
        .arg("-o")
        .arg(&metallib)
        .status()
        .is_ok_and(|s| s.success())
        && metallib.is_file()
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_metal)");
    println!("cargo:rustc-check-cfg=cfg(has_precompiled_metallib)");
    println!("cargo:rerun-if-changed=metal/grid_score.metal");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        || env::var_os("CARGO_FEATURE_METAL").is_none()
    {
        return;
    }

    // In-process objc2-metal links directly against macOS's system Metal.framework,
    // so Metal is always available on macOS builds with the `metal` feature.
    println!("cargo:rustc-cfg=has_metal");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let exact_ok = compile_metallib(&out_dir, "exact", "-fno-fast-math");
    let fast_ok = compile_metallib(&out_dir, "fast", "-ffast-math");
    if exact_ok && fast_ok {
        println!("cargo:rustc-cfg=has_precompiled_metallib");
    } else {
        println!("cargo:warning=xcrun metal/metallib unavailable; Metal shaders will compile on first use with MTLBinaryArchive disk caching.");
    }
}
