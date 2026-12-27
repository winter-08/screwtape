{
  description = "screwtape — minimal pure-Rust local voice dictation engine (Parakeet GGUF + Metal/SIMD + SQLite FTS5)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      inherit (nixpkgs) lib;
      inherit (lib.attrsets) genAttrs;
      inherit (lib.generators) toPlist;
      inherit (lib.lists) optionals singleton;
      inherit (lib.strings) makeBinPath optionalString;

      version = "0.1.0";
      nightlyDate = "2026-12-27";

      systems = [
        "aarch64-darwin"
        "x86_64-linux"
        "aarch64-linux"
      ];

      forAllSystems =
        f:
        genAttrs systems (
          system:
          let
            pkgs = import nixpkgs {
              inherit system;
              overlays = singleton (import rust-overlay);
            };
          in
          f {
            inherit pkgs system;
          }
        );
    in
    {
      packages = forAllSystems (
        { pkgs, ... }:
        let
          isDarwin = pkgs.stdenv.hostPlatform.isDarwin;
          isLinux = pkgs.stdenv.hostPlatform.isLinux;

          nightlyRust = (pkgs.rust-bin.nightly.${nightlyDate} or pkgs.rust-bin.nightly.latest).minimal;
          rustPlatform = pkgs.makeRustPlatform {
            cargo = nightlyRust;
            rustc = nightlyRust;
          };

          linuxRuntimeDeps = [
            pkgs.pipewire
            pkgs.wl-clipboard
            pkgs.wtype
            pkgs.xdotool
          ];

          infoPlist = pkgs.writeText "Screwtape-Info.plist" (
            toPlist { escape = true; } {
              CFBundleDevelopmentRegion = "en";
              CFBundleDisplayName = "Screwtape";
              CFBundleExecutable = "Screwtape";
              CFBundleIconFile = "AppIcon";
              CFBundleIdentifier = "dev.screwtape.app";
              CFBundleInfoDictionaryVersion = "6.0";
              CFBundleName = "Screwtape";
              CFBundlePackageType = "APPL";
              CFBundleShortVersionString = version;
              CFBundleVersion = version;
              LSMinimumSystemVersion = "14.0";
              LSUIElement = true;
              NSHighResolutionCapable = true;
              NSMicrophoneUsageDescription = "Screwtape records voice audio locally for speech-to-text dictation.";
            }
          );

          desktopItem = pkgs.makeDesktopItem {
            name = "screwtape";
            desktopName = "Screwtape";
            comment = "Minimal pure-Rust local voice dictation engine";
            exec = "screwtape daemon";
            icon = "screwtape";
            categories = [
              "Audio"
              "Utility"
            ];
            terminal = false;
          };
        in
        {
          default = rustPlatform.buildRustPackage {
            pname = "screwtape";
            inherit version;
            src = self;
            cargoLock.lockFile = ./Cargo.lock;

            nativeBuildInputs =
              singleton pkgs.imagemagick
              ++ optionals isDarwin [
                pkgs.darwin.cctools
                pkgs.darwin.sigtool
                pkgs.libicns
              ]
              ++ optionals isLinux (singleton pkgs.makeWrapper);

            buildInputs =
              (singleton pkgs.sqlite)
              ++ optionals isDarwin (singleton pkgs.apple-sdk_15)
              ++ optionals isLinux (singleton pkgs.pipewire);

            # Release builds always use LLVM with Cargo.toml release settings
            # (lto = "fat", codegen-units = 1, panic = "abort", strip = true).
            # Unit tests run in `checks.unit-tests` and CPU smoke tests in `checks.smoke`.
            doCheck = false;
            postInstall =
              /* bash */ ''
                "$out/bin/screwtape" --help >/dev/null
                mkdir --parents "$out/share/icons/hicolor/scalable/apps"
                install --mode=644 assets/icon.svg "$out/share/icons/hicolor/scalable/apps/screwtape.svg"
              ''
              + optionalString isDarwin /* bash */ ''
                app="$out/Applications/Screwtape.app"
                mkdir --parents "$app/Contents/MacOS" "$app/Contents/Resources"

                install --mode=644 "${infoPlist}" "$app/Contents/Info.plist"

                for size in 16 32 128 256 512 1024; do
                  magick -background none assets/icon.svg \
                    -resize "''${size}x''${size}" \
                    "$TMPDIR/icon-''${size}.png"
                done
                png2icns "$app/Contents/Resources/AppIcon.icns" \
                  "$TMPDIR/icon-16.png" \
                  "$TMPDIR/icon-32.png" \
                  "$TMPDIR/icon-128.png" \
                  "$TMPDIR/icon-256.png" \
                  "$TMPDIR/icon-512.png" \
                  "$TMPDIR/icon-1024.png"

                # Place the real binary inside the bundle (not a wrapper that execv's
                # out into /nix/store) so macOS TCC matches Accessibility & Mic grants
                # to Screwtape.app's CFBundleIdentifier.
                install --mode=755 "$out/bin/screwtape" "$app/Contents/MacOS/Screwtape"
              ''
              + optionalString isLinux /* bash */ ''
                mkdir --parents "$out/share/applications"
                install --mode=644 "${desktopItem}/share/applications/screwtape.desktop" \
                  "$out/share/applications/screwtape.desktop"

                for size in 256 512; do
                  iconDir="$out/share/icons/hicolor/''${size}x''${size}/apps"
                  mkdir --parents "$iconDir"
                  magick -background none assets/icon.svg \
                    -resize "''${size}x''${size}" \
                    "$iconDir/screwtape.png"
                done

                wrapProgram "$out/bin/screwtape" \
                  --prefix PATH : "${makeBinPath linuxRuntimeDeps}"
              '';

            postFixup = optionalString isDarwin /* bash */ ''
              codesign --force --sign - --identifier "dev.screwtape.app" "$out/Applications/Screwtape.app"
            '';

            meta = {
              description = "Minimal pure-Rust local voice dictation engine";
              mainProgram = "screwtape";
            };
          };
        }
      );

      checks = forAllSystems (
        { pkgs, system }:
        let
          pkg = self.packages.${system}.default;
          isDarwin = pkgs.stdenv.hostPlatform.isDarwin;
          isLinux = pkgs.stdenv.hostPlatform.isLinux;
          nightlyRust = (pkgs.rust-bin.nightly.${nightlyDate} or pkgs.rust-bin.nightly.latest).minimal;
          rustPlatform = pkgs.makeRustPlatform {
            cargo = nightlyRust;
            rustc = nightlyRust;
          };
        in
        {
          smoke = pkgs.runCommand "screwtape-smoke-check" { } /* bash */ ''
            set -euo pipefail
            "${pkg}/bin/screwtape" --help >/dev/null
            "${pkg}/bin/screwtape" self-test --cpu-only
            db="$TMPDIR/smoke.sqlite3"
            "${pkg}/bin/screwtape" history --db "$db" --add "Parakeet Nix sandbox smoke test" >/dev/null
            "${pkg}/bin/screwtape" history --db "$db" --search "Parakeet" | grep --quiet "Parakeet"
            "${pkg}/bin/screwtape" history --db "$db" --search "   " >/dev/null
            touch "$out"
          '';

          unit-tests = rustPlatform.buildRustPackage {
            pname = "screwtape-unit-tests";
            inherit version;
            src = self;
            cargoLock.lockFile = ./Cargo.lock;
            buildInputs =
              (singleton pkgs.sqlite)
              ++ optionals isDarwin (singleton pkgs.apple-sdk_15)
              ++ optionals isLinux (singleton pkgs.pipewire);
            doBuild = false;
            doCheck = true;
            installPhase = /* bash */ ''
              touch "$out"
            '';
          };
        }
      );

      devShells = forAllSystems (
        { pkgs, ... }:
        let
          isLinux = pkgs.stdenv.hostPlatform.isLinux;

          devRust = (pkgs.rust-bin.nightly.${nightlyDate} or pkgs.rust-bin.nightly.latest).default.override {
            extensions = [
              "clippy"
              "rustfmt"
              "rust-src"
              "rustc-codegen-cranelift-preview"
            ];
          };

          commonPackages =
            [
              devRust
              pkgs.cargo-nextest
              pkgs.pkg-config
              pkgs.sqlite
            ]
            ++ optionals isLinux [
              pkgs.pipewire
              pkgs.wl-clipboard
              pkgs.wtype
              pkgs.xdotool
            ];
        in
        {
          default = pkgs.mkShell {
            packages = commonPackages;

            CARGO_UNSTABLE_CODEGEN_BACKEND = "true";
            CARGO_PROFILE_DEV_CODEGEN_BACKEND = "llvm";
            CARGO_PROFILE_RELEASE_CODEGEN_BACKEND = "llvm";

            shellHook = /* bash */ ''
              echo "screwtape devShell: nightly-${nightlyDate} (dev=llvm, release=llvm LTO=fat)"
              echo "  fmt  : cargo fmt --check"
              echo "  lint : cargo clippy --all-targets -- -D warnings"
              echo "  test : cargo nextest run && cargo run --release -- self-test"
            '';
          };

          cranelift = pkgs.mkShell {
            packages = commonPackages;

            CARGO_UNSTABLE_CODEGEN_BACKEND = "true";
            CARGO_PROFILE_DEV_CODEGEN_BACKEND = "cranelift";
            CARGO_PROFILE_RELEASE_CODEGEN_BACKEND = "llvm";
            RUSTFLAGS = "--cfg screwtape_cranelift";

            shellHook = /* bash */ ''
              echo "screwtape devShell (cranelift): nightly-${nightlyDate} (dev=cranelift, release=llvm LTO=fat)"
            '';
          };
        }
      );
    };
}
