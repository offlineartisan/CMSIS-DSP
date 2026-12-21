use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    if env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .join("../../..")
        .canonicalize()
        .expect("canonicalize repo root");
    let prototypes_dir = repo_root.join("prototypes");
    let proto_pkg = prototypes_dir.join("cmsis_dsp");

    for rel in [
        "BUILD.bazel",
        "src/lib.rt",
        "proofs/Lib.antt",
        "base/BUILD.bazel",
        "base/src/lib.rt",
        "base/specs/Lib.antt",
        "base/proofs/Lib.antt",
        "base/proofs/Invariants.antt",
        "base/proofs/CmsisTheorems.antt",
        "opt/BUILD.bazel",
        "opt/src/lib.rt",
        "opt/specs/Lib.antt",
        "opt/proofs/Lib.antt",
        "opt/proofs/Invariants.antt",
    ] {
        println!("cargo:rerun-if-changed={}", proto_pkg.join(rel).display());
    }

    let status = Command::new("bazel")
        .current_dir(&prototypes_dir)
        .args([
            "build",
            "//cmsis_dsp:cmsis_dsp_bridge",
            "//cmsis_dsp:libcmsis_dsp_rattle.so",
        ])
        .status()
        .expect("spawn bazel for cmsis_dsp");
    assert!(status.success(), "bazel build for cmsis_dsp failed");

    let built_so = prototypes_dir.join("bazel-bin/cmsis_dsp/libcmsis_dsp_rattle.so");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let staged_so = out_dir.join("libcmsis_dsp_rattle.so");
    let _ = fs::remove_file(&staged_so);
    fs::copy(&built_so, &staged_so).expect("stage libcmsis_dsp_rattle.so");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=cmsis_dsp_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}
