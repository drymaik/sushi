# Zig is NOT a brew dep: `scripts/fetch-zig.sh` stages the pinned, sha256-checked
# release into .zig-toolchain/ (CI: same script), so every build uses one compiler.
#
# Brewfile can't pin versions, so this floor is enforced at build time:
#   webp >= 1.6.0   build.zig verifyBrewDeps
# Guard: tests/test_brewfile_covers_build_tools.sh.
brew "webp"
