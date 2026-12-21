use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/chonk_ane_bridge.m");
    println!("cargo:rerun-if-changed=src/chonk_ane_bridge.h");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("chonk_ane_bridge.o");
    let lib_path = out_dir.join("libchonk_ane_bridge.a");

    let status = Command::new("/usr/bin/clang")
        .args([
            "-c",
            "-O3",
            "-fobjc-arc",
            "-x",
            "objective-c",
            "-I",
            "src",
            "src/chonk_ane_bridge.m",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke /usr/bin/clang for chonk_ane_bridge.m");
    assert!(status.success(), "clang failed compiling chonk_ane_bridge.m");

    let status = Command::new("/usr/bin/ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke /usr/bin/ar");
    assert!(status.success(), "ar failed archiving libchonk_ane_bridge.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=chonk_ane_bridge");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=IOSurface");
}
