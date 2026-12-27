fn main() {
    println!("cargo:rerun-if-env-changed=SDKROOT");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var_os("NIX_BUILD_TOP").is_none()
        && let Ok(out) = std::process::Command::new("xcrun").arg("--show-sdk-path").output()
        && out.status.success()
    {
        let sdk = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !sdk.is_empty() {
            println!("cargo:rustc-link-search=native={sdk}/usr/lib");
        }
    }
}
