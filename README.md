# Toucan's Brass

Native Linux PengVIn mod (ABI v1.6) for **title Build 1.0.2.1** that makes ejected brass casings and shotgun hulls stay on the ground with realistic surface-aware 3D acoustics and interactive per-boot kick physics.

## Features

- **Engine-Native PTFX Persistence (Physics-Preserving):**
  - Hooks `ptxEmitterInst::UpdatePoints` (`+0x04F3D510`) on `weap_eject_*_shell` emitters without modifying `.ypt` asset rules.
  - Casings run **100% vanilla physics of the title** while airborne, colliding, bouncing, and settling (`life_ratio 0.00 → 0.80`), then smoothly extend their remaining life to your configured **Casing lifetime (s)** (default `180 s`, range `10–600 s`) with zero spinning or floating.
- **Interactive Per-Boot Ground-Kick Physics:**
  - Tracks `SKEL_L_Foot` (`0x3EC3BB37`) and `SKEL_R_Foot` (`0xAFCE3373`) independently via `PED::GET_PED_BONE_COORDS`.
  - Walking or sprinting through settled brass physically kicks individual shells with explicit `-9.81 m/s²` gravity, floor-Z bounce, air drag, ground friction, and speed-linked tumble — directly synced to 3D scuff/skitter audio at the kicked shell's exact coordinates.
- **Surface-Aware & Sub-Material 3D Acoustics:**
  - Live-indexes all **653 physics materials in the title** from `g_materialMgr` (`+0x0A9B33C0`) across 7 surface classes (`Concrete`, `Metal`, `Wood`, `DirtGravel`, `Soft`, `Water`, and `Cabin`) plus 4 acoustic sub-material tones (`SheetMetal` car hoods, `HardGlaze` tile/glass/linoleum, `CoarseAsphalt` tarmac, `HollowWood`).
  - Ballistic drop timing from real fall height (`12 m` probe + ped-underfoot fallback), caliber-specific bounce physics (`SmallBrass`, `LargeBrass`, `ShotgunHull`), brass-on-brass pile pings, pump-shotgun (`0.34 s`) & bolt-action (`0.42 s`) cycle delays, revolver reload dumps, and moving-car cabin clinks (`PED::IS_PED_IN_ANY_VEHICLE`).
  - Load-time WAV conditioning (leading-silence trim, single-hit transient extraction, active-RMS normalization to `-22 dBFS` / `-6 dBFS` peak ceiling), shuffle-bag no-immediate-repeat playback, rapid-fire burst limiter (`3 / 45 ms`), and subtle gunshot transient ducking.
- **Performance:**
  - Lock-free 128-entry negative cache & 64-entry positive cache on the PTFX hook, zero-alloc steady-state `tick()`, `lto = "thin"`, `codegen-units = 1`, stripped release `.so` (~500 KB), and built-in procedural fallback synthesis if no WAVs are installed.

## Mod Settings

All settings update live in PengVIn's Mod Settings menu:

| Setting | Default | Range | Description |
| --- | --- | --- | --- |
| **Enabled** | `true` | bool | Master switch |
| **Persistent brass** | `true` | bool | Track and extend ejected casings |
| **Include NPCs** | `true` | bool | Casings & clinks from nearby shooters |
| **Surface clinks** | `true` | bool | 3D surface-aware casing audio |
| **Walk-over brass scuff** | `true` | bool | Interactive boot-kick physics & scuff clinks |
| **Revolver dump on reload** | `true` | bool | Drop spent revolver brass on reload |
| **Clink volume** | `0.55` | `0.0–1.5` | Spatial clink loudness |
| **NPC radius (m)** | `15.0` | `5.0–60.0` | Max distance for NPC casings |
| **Casing lifetime (s)** | `180` | `10–600` | Visual ground persistence duration |
| **Max casings** | `250` | `50–1000` | Tracked audio/scuff casing pool size |
| **Clear casings** | button | — | Clear settled visual brass and pending clinks |

## Building & Installing

Requires Rust (2024 edition). The `pengvin-mod` crate is vendored in `sdk/pengvin-mod` (MIT):

```bash
cargo test --release --locked
cargo clippy --all-targets -- -D warnings
cargo build --release --locked
```

Copy `mod.toml` and `target/release/libtoucans_brass.so` into:

```text
~/.local/share/PengVIn/mods/toucans-brass/
```

### Sounds

Bundled CC0 studio foley installs into `<mod_dir>/sounds/`. You can override it per file in `<data_dir>/sounds/`; any user file for a slot, even a generic one, takes priority over bundled files for that slot. Slots with neither use the built-in procedural synthesis.

To override, install 48 kHz mono WAVs into `~/.local/share/PengVIn/mods/.pengvin/data/toucans-brass/sounds/` using `./install-sounds.sh` (supports `brass_small_<surface>`, `brass_large_<surface>`, and `hull_<surface>` across `concrete`, `metal`, `wood`, `dirt`, `soft`, `water`, and `cabin`).

## License

MIT License — see [LICENSE](LICENSE).
