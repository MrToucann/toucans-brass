//! Toucan's Brass: lasting shell casings with surface-aware clinks.

mod audio;
mod brass;
mod config;
mod materials;
mod natives;
mod ptfx_brass;
mod synth;
mod weapons;

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use pengvin_mod::config::ConfigId;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};

use audio::{Bank, CasingKind};
use brass::{Bounce, Casing, CasingPool, Cylinders, Fall};
use config::{Ids, SETTINGS};
use natives::{Entity, Game, SKEL_L_FOOT, SKEL_R_FOOT};
use ptfx_brass::{Foot, KickEvent};
use weapons::{WeaponClass, classify};

const NPC_SCAN_S: f64 = 0.5;
const NPC_COOLDOWN_S: f64 = 0.12;
const PLAYER_DEBOUNCE_S: f64 = 0.025;
const PROP_MAX_FAILURES: u32 = 3;
const PROP_PAUSE_S: f64 = 5.0;
const MODEL_RETRY_S: f64 = 2.0;
const MODEL_ATTEMPTS: u8 = 5;
const PROBE_DEPTH_M: f32 = 12.0;
/// Clinks are pulled down under the player's own gunshot for this long.
const DUCK_S: f64 = 0.11;
const DUCK_FLOOR: f32 = 0.55;

/// Volume scale `dt` seconds after the player's last shot.
fn gunshot_duck(dt: f64) -> f32 {
    if (0.0..DUCK_S).contains(&dt) { DUCK_FLOOR + (1.0 - DUCK_FLOOR) * (dt / DUCK_S) as f32 } else { 1.0 }
}

/// True on a rising edge of `IS_PED_SHOOTING`, or when it has stayed set past the debounce window.
fn shot_edge(shooting: bool, was: &mut bool, now: f64, ready_at: &mut f64) -> bool {
    let shot = shooting && (!*was || now >= *ready_at);
    if shot {
        *ready_at = now + PLAYER_DEBOUNCE_S;
    }
    *was = shooting;
    shot
}

/// Stops the boot from kicking visual casings.
fn release_foot() {
    ptfx_brass::set_player_feet(Foot::default(), Foot::default());
}

/// A boot's motion since the last tick. Inactive without both samples or across a teleport.
fn boot(prev: Option<[f32; 3]>, now: Option<[f32; 3]>, dt: f64) -> Foot {
    let (Some(prev), Some(pos)) = (prev, now) else { return Foot::default() };
    let (dx, dy) = (pos[0] - prev[0], pos[1] - prev[1]);
    let dist = dx.hypot(dy);
    let dt = dt as f32;
    if !(dt > 0.0 && dist <= 2.5) {
        return Foot::default();
    }
    let dir = if dist > 1e-4 { [dx / dist, dy / dist] } else { [0.0; 2] };
    Foot { pos, dir, speed: dist / dt, active: true }
}

/// Walking state for the scuff: advances by one tick and, on a footfall, returns
/// `(speed, unit move direction)`.
fn footfall(
    prev: Option<[f32; 3]>,
    pos: [f32; 3],
    dt: f64,
    now: f64,
    step_dist: &mut f32,
    ready_at: &mut f64,
) -> Option<(f32, [f32; 2])> {
    let prev = prev?;
    let (dx, dy) = (pos[0] - prev[0], pos[1] - prev[1]);
    let dist = dx.hypot(dy);
    // A teleport is not a step.
    if dist > 4.0 || (dt as f32) <= 0.0 {
        *step_dist = 0.0;
        return None;
    }
    let speed = dist / dt as f32;
    if speed.is_nan() || speed < 0.55 {
        return None;
    }
    *step_dist += dist;
    let stride = if speed > 4.2 { 0.75 } else { 0.55 };
    if *step_dist < stride || now < *ready_at {
        return None;
    }
    *step_dist = 0.0;
    *ready_at = now + 0.26;
    Some((speed, [dx / dist, dy / dist]))
}

/// Where a casing comes to rest: height, and the ground material unless it landed in water.
#[derive(Debug, PartialEq)]
enum Landing {
    Water(f32),
    Ground(f32, Option<u32>),
}

fn landing(hit: Option<(f32, u32)>, water: Option<f32>, from_z: f32, fallback_z: f32) -> Landing {
    match water {
        Some(w) if w <= from_z + 0.25 && hit.is_none_or(|(g, _)| w >= g - 0.05) => Landing::Water(w),
        _ => Landing::Ground(hit.map_or(fallback_z, |(z, _)| z), hit.map(|(_, m)| m)),
    }
}

/// Offset of casing `i` in a cylinder dump: 3-8 cm out, 60 degrees apart so no two coincide.
fn dump_offset(i: u8, rng: &mut brass::Rng) -> [f32; 2] {
    let angle = f32::from(i) * std::f32::consts::FRAC_PI_3;
    let radius = rng.range(0.03, 0.08);
    [angle.cos() * radius, angle.sin() * radius]
}

const BUILD_TIMESTAMP: u32 = 0x6af7_83d4;
const BUILD_IMAGE_SIZE: u32 = 0x0b06_d000;

/// The title build the hard-coded addresses were taken from.
pub(crate) fn supported_build(host: Host) -> bool {
    host.title_timestamp() == BUILD_TIMESTAMP && host.title_image_size() == BUILD_IMAGE_SIZE
}

/// Set by the "Clear casings" button, consumed by the script tick.
static CLEAR_REQUESTED: AtomicBool = AtomicBool::new(false);

struct Npc {
    ped: Entity,
    weapon: u32,
    ready_at: f64,
}

/// Consecutive prop spawn failures; pauses spawning instead of disabling it.
#[derive(Default)]
struct PropRetry {
    failures: u32,
    resume_at: f64,
}

impl PropRetry {
    fn ready(&self, now: f64) -> bool {
        now >= self.resume_at
    }

    fn succeeded(&mut self) {
        self.failures = 0;
    }

    /// True when this failure starts a pause.
    fn failed(&mut self, now: f64) -> bool {
        self.failures += 1;
        let pause = self.failures >= PROP_MAX_FAILURES;
        if pause {
            self.failures = 0;
            self.resume_at = now + PROP_PAUSE_S;
        }
        pause
    }
}

/// Throttles model streaming requests and gives up after `MODEL_ATTEMPTS`.
#[derive(Default)]
struct ModelRetry {
    attempts: u8,
    next_at: f64,
}

impl ModelRetry {
    fn ready(&self, now: f64) -> bool {
        self.attempts < MODEL_ATTEMPTS && now >= self.next_at
    }

    fn record(&mut self, now: f64, loaded: bool) {
        if loaded {
            *self = Self::default();
        } else {
            self.attempts += 1;
            self.next_at = now + MODEL_RETRY_S;
        }
    }
}

#[derive(Default)]
struct Runtime {
    bank: Option<Bank>,
    ptfx_detour: Option<u64>,
    pool: CasingPool,
    materials: materials::Materials,
    cylinders: Cylinders,
    clock: f64,
    reloading: bool,
    player_ready_at: f64,
    player_shooting: bool,
    /// Scratch for the audible bounces of one tick.
    heard: Vec<(Bounce, f32)>,
    /// Scratch for the NPC scan.
    nearby_buf: Vec<Entity>,
    last_player_shot_s: Option<f64>,
    models: Vec<u64>,
    model: Option<u64>,
    logged_model: Option<u64>,
    model_retry: ModelRetry,
    prop_retry: PropRetry,
    npcs: Vec<Npc>,
    next_scan: f64,
    /// Player position last tick while on foot.
    prev_player_pos: Option<[f32; 3]>,
    /// Foot bone positions last tick.
    prev_l_foot: Option<[f32; 3]>,
    prev_r_foot: Option<[f32; 3]>,
    step_dist: f32,
    scuff_ready_at: f64,
    /// Scratch for the casings a boot struck since the last tick.
    kicks: Vec<KickEvent>,
}

impl Runtime {
    fn reset_steps(&mut self) {
        (self.prev_player_pos, self.step_dist, self.scuff_ready_at) = (None, 0.0, 0.0);
        (self.prev_l_foot, self.prev_r_foot) = (None, None);
        release_foot();
        self.kicks.clear();
        ptfx_brass::clear_kicks();
    }
}

struct PersistentBrass {
    host: Host,
    ids: OnceLock<(Ids, ConfigId)>,
    runtime: Mutex<Runtime>,
}

unsafe extern "C" fn clear_pressed(_user: usize, _id: ConfigId) {
    CLEAR_REQUESTED.store(true, Relaxed);
}

/// `casing_models.txt`: one 64-bit hex model hash (`0x...`) per line; other lines are ignored.
/// Names are not accepted: the 64-bit model name hash is unknown.
fn parse_models(text: &str) -> Vec<u64> {
    text.lines()
        .filter_map(|l| u64::from_str_radix(l.trim().strip_prefix("0x")?, 16).ok())
        .take(16)
        .collect()
}

/// Ground-plane unit `forward` and `right` of an entity heading.
fn heading_axes(heading_rad: f32) -> ([f32; 2], [f32; 2]) {
    let (sin, cos) = heading_rad.sin_cos();
    ([-sin, cos], [cos, sin])
}

impl PersistentBrass {
    /// Tracks one spent casing from `ped`, with a prop if a model is streamed in.
    /// `jitter` moves the port horizontally; `at` is when the shot (or dump) happens. Pumps and
    /// bolts release the casing a little later.
    /// `player_pos` is `Some` for the player's casings and saves querying it again.
    #[allow(clippy::too_many_arguments)]
    fn eject(
        &self,
        rt: &mut Runtime,
        ped: Entity,
        class: WeaponClass,
        weapon_hash: u32,
        player_pos: Option<[f32; 3]>,
        jitter: [f32; 2],
        at: f64,
    ) {
        let game = Game(self.host);
        let player = player_pos.is_some();
        let Some(base) = player_pos.or_else(|| game.coords(ped)) else { return };
        let (forward, right) = heading_axes(game.heading_rad(ped));
        let port = player
            .then(|| game.weapon_entity(ped))
            .flatten()
            .and_then(|w| game.bone(w, c"gun_vfx_eject").or_else(|| game.bone(w, c"gun_gripr")))
            .unwrap_or([
                base[0] + forward[0] * 0.35 + right[0] * 0.15,
                base[1] + forward[1] * 0.35 + right[1] * 0.15,
                base[2] + 0.35,
            ]);
        let port = [port[0] + jitter[0], port[1] + jitter[1], port[2]];
        // Revolvers only drop brass when the cylinder is dumped.
        let dumped = !brass::ejects_per_shot(class);
        // Dumped brass falls from the hand; the rest is thrown clear of the port.
        let (side, back) = if dumped {
            (rt.pool.rng.range(0.0, 0.16), rt.pool.rng.range(-0.08, 0.08))
        } else {
            (rt.pool.rng.range(0.5, 1.1), rt.pool.rng.range(-0.3, 0.2))
        };
        let land_xy = [
            port[0] + right[0] * side + forward[0] * back,
            port[1] + right[1] * side + forward[1] * back,
        ];
        // Inside a vehicle there is no ground to probe and no room for a prop.
        let cabin = game.in_vehicle(ped);
        // The player's cabin clinks are stored relative to them, so they travel with the car.
        let follow_player = player && cabin;
        let mut tone = materials::MaterialTone::Standard;
        let (land, drop, surface) = if follow_player {
            let dz = rt.pool.rng.range(0.35, 0.65);
            ([base[0] + right[0] * side, base[1] + right[1] * side, port[2] - dz], dz, brass::SurfaceType::Cabin)
        } else if cabin {
            let dz = rt.pool.rng.range(0.35, 0.65);
            let x = base[0] + right[0] * rt.pool.rng.range(-0.15, 0.25);
            let y = base[1] + right[1] * rt.pool.rng.range(-0.15, 0.25);
            ([x, y, port[2] - dz], dz, brass::SurfaceType::Cabin)
        } else {
            let from = [land_xy[0], land_xy[1], port[2]];
            // Past a ledge or railing the landing point may miss; probe under the shooter instead.
            let hit = game
                .ground(from, PROBE_DEPTH_M, ped)
                .or_else(|| game.ground([base[0], base[1], port[2]], PROBE_DEPTH_M, ped));
            // The probe passes through water, so ask for the surface separately.
            let (height, surface) = match landing(hit, game.water_height(from), from[2], base[2] - 1.0) {
                Landing::Water(z) => (z, brass::SurfaceType::Water),
                Landing::Ground(z, material) => {
                    let (surface, ground_tone) = rt.materials.resolve(self.host, material, from);
                    tone = ground_tone;
                    (z, surface)
                }
            };
            ([land_xy[0], land_xy[1], height + 0.02], port[2] - height, surface)
        };

        let mut prop = None;
        if let Some(model) = rt.model.filter(|_| !cabin && rt.prop_retry.ready(at)) {
            prop = game.create_object(model, port);
            match prop {
                Some(e) => {
                    rt.prop_retry.succeeded();
                    game.no_collision(e, ped);
                    let up = rt.pool.rng.range(0.4, 0.9);
                    game.launch(e, [right[0] * side * 0.02, right[1] * side * 0.02, up * 0.02], right);
                }
                None => {
                    // Stream the model in again before the next attempt.
                    rt.model = None;
                    if rt.prop_retry.failed(at) {
                        self.host.log(LogLevel::Warn, "casing prop spawns failing; audio-only casings for 5 s");
                    }
                }
            }
        }
        let launch = at + if dumped { 0.0 } else { weapons::action_delay_s(weapon_hash) };
        let kind = CasingKind::of(class);
        let max = SETTINGS.max_casings.get() as usize;
        for old in rt.pool.push(Casing { pos: land, born: launch, prop, kind, surface }, max) {
            game.delete(old);
        }
        if SETTINGS.surface_clinks.get() {
            let eject = [land[0] - port[0], land[1] - port[1]];
            let fall = Fall {
                height: drop,
                // Cabin bounces stay tight inside the car.
                dumped: dumped || cabin,
                dir: brass::tumble_dir(eject, &mut rt.pool.rng),
            };
            let sound = if follow_player { [land[0] - base[0], land[1] - base[1], land[2] - base[2]] } else { land };
            rt.pool.schedule(launch, sound, kind, surface, tone, fall, follow_player);
        }
    }

    /// The "Clear casings" button: also flushes settled visual brass at any slowed rate.
    fn clear(&self, rt: &mut Runtime) {
        self.drop_tracked(rt);
        ptfx_brass::clear_settled();
    }

    /// Runs every tick while disabled, so it must not open the particle flush window.
    fn drop_tracked(&self, rt: &mut Runtime) {
        let game = Game(self.host);
        for prop in rt.pool.clear() {
            game.delete(prop);
        }
        rt.cylinders.clear();
        ptfx_brass::forget_settled();
        rt.reset_steps();
    }

    /// Kicks settled brass when the player, on foot, steps through it. With the particle hook the
    /// sound follows the casings that visibly moved; without it, footfalls near tracked brass.
    fn scuff(&self, rt: &mut Runtime, ped: Entity, pos: [f32; 3], dt: f64) {
        let game = Game(self.host);
        let visual = rt.ptfx_detour.is_some();
        // Drained every tick so that no kick is heard late.
        ptfx_brass::take_kick_events(&mut rt.kicks);
        // Old particle piles outlive the pool's entries.
        let nothing = if visual { !ptfx_brass::has_settled() } else { rt.pool.is_empty() };
        if !SETTINGS.walk_scuff.get() || nothing || game.in_vehicle(ped) {
            rt.reset_steps();
            return;
        }
        let prev = rt.prev_player_pos.replace(pos);
        // The visual casings can be kicked whether or not there is anything to hear.
        let l_pos = game.ped_bone_coords(ped, SKEL_L_FOOT);
        let r_pos = game.ped_bone_coords(ped, SKEL_R_FOOT);
        let left = boot(std::mem::replace(&mut rt.prev_l_foot, l_pos), l_pos, dt);
        let right = boot(std::mem::replace(&mut rt.prev_r_foot, r_pos), r_pos, dt);
        ptfx_brass::set_player_feet(left, right);
        if !SETTINGS.surface_clinks.get() {
            (rt.step_dist, rt.scuff_ready_at) = (0.0, 0.0);
            return;
        }
        if visual {
            if let Some(&kick) = rt.kicks.first()
                && rt.clock >= rt.scuff_ready_at
            {
                let (kind, surface) = rt
                    .pool
                    .nearest(kick.pos)
                    .unwrap_or((CasingKind::SmallBrass, brass::SurfaceType::Concrete));
                let dir = prev.map_or([0.0; 2], |prev| {
                    let (dx, dy) = (pos[0] - prev[0], pos[1] - prev[1]);
                    let len = dx.hypot(dy);
                    if len > 1e-4 { [dx / len, dy / len] } else { [0.0; 2] }
                });
                rt.pool.schedule_scuff(rt.clock, kick.pos, kind, surface, rt.kicks.len(), kick.speed, dir);
                rt.scuff_ready_at = rt.clock + 0.16;
            }
            return;
        }
        let step = footfall(prev, pos, dt, rt.clock, &mut rt.step_dist, &mut rt.scuff_ready_at);
        if let Some((speed, dir)) = step
            && let Some((kind, surface, at, density)) = rt.pool.underfoot(pos, dir, rt.clock)
        {
            rt.pool.schedule_scuff(rt.clock, at, kind, surface, density, speed, dir);
        }
    }

    fn track_npcs(&self, rt: &mut Runtime, player: Entity, at: [f32; 3]) {
        let game = Game(self.host);
        if rt.clock >= rt.next_scan {
            rt.next_scan = rt.clock + NPC_SCAN_S;
            let radius = SETTINGS.npc_radius_m.get();
            let old = std::mem::take(&mut rt.npcs);
            game.nearby_peds(player, &mut rt.nearby_buf);
            rt.npcs = rt
                .nearby_buf
                .iter()
                .copied()
                .filter(|&p| {
                    game.coords(p).is_some_and(|c| (0..3).map(|i| (c[i] - at[i]).powi(2)).sum::<f32>() <= radius * radius)
                })
                .map(|ped| Npc {
                    ped,
                    weapon: game.weapon_hash(ped),
                    ready_at: old.iter().find(|n| n.ped == ped).map_or(0.0, |n| n.ready_at),
                })
                .filter(|n| classify(n.weapon).is_some_and(brass::ejects_per_shot))
                .collect();
        }
        for i in 0..rt.npcs.len() {
            let (ped, weapon, ready_at) = (rt.npcs[i].ped, rt.npcs[i].weapon, rt.npcs[i].ready_at);
            // The cache is up to `NPC_SCAN_S` old; the ped may have despawned.
            if rt.clock >= ready_at && game.exists(ped) && game.shooting(ped) {
                rt.npcs[i].ready_at = rt.clock + NPC_COOLDOWN_S;
                if let Some(class) = classify(weapon) {
                    self.eject(rt, ped, class, weapon, None, [0.0; 2], rt.clock);
                }
            }
        }
    }
}

impl NativeMod for PersistentBrass {
    fn init(host: Host) -> Result<Self, String> {
        Ok(Self { host, ids: OnceLock::new(), runtime: Mutex::default() })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        let ids = Ids::register(host);
        let clear = host
            .config()
            .register_button("clear_casings", "Clear casings", "Clear settled visual brass and pending clinks", clear_pressed, 0)
            .unwrap_or(0);
        self.ids.set((ids, clear)).map_err(|_| "settings registered twice".to_owned())?;

        let mut rt = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        let bank = Bank::load_with_fallback(host.data_dir(), host.mod_dir());
        for name in &bank.rejected {
            host.log(LogLevel::Warn, &format!("{name}: unusable WAV, skipped"));
        }
        host.log(LogLevel::Info, &bank.summary());
        rt.bank = Some(bank);
        rt.ptfx_detour = ptfx_brass::install(host);
        let path = std::path::Path::new(host.data_dir()).join("casing_models.txt");
        rt.models = std::fs::read_to_string(path).map(|t| parse_models(&t)).unwrap_or_default();
        Ok(())
    }

    fn tick(&self, _frame: u32, dt: f64, player_ready: bool) {
        let Some((ids, _)) = self.ids.get() else { return };
        ids.sync(self.host);
        ptfx_brass::sync(self.host);
        let mut guard = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        let rt = &mut *guard;
        let game = Game(self.host);

        let player = (player_ready && SETTINGS.enabled.get()).then(|| game.player_ped()).flatten();
        let Some(ped) = player else {
            // Unconditional: bounces can be pending with no casings left.
            if !SETTINGS.enabled.get() || !SETTINGS.persistent_brass.get() {
                self.drop_tracked(rt);
            }
            // Queued clinks must not fire after a cutscene, load or teleport.
            if !player_ready {
                rt.pool.clear_bounces();
            }
            rt.reset_steps();
            (rt.reloading, rt.player_ready_at, rt.player_shooting) = (false, 0.0, false);
            rt.npcs.clear();
            return;
        };
        if rt.player_ready_at == 0.0 {
            game.report_missing();
            rt.player_ready_at = rt.clock.max(f64::MIN_POSITIVE);
        }
        if game.paused() {
            release_foot();
            return;
        }
        if CLEAR_REQUESTED.swap(false, Relaxed) {
            self.clear(rt);
        }
        let step_dt = if dt.is_finite() { dt.clamp(0.0, 0.25) } else { 0.0 };
        rt.clock += step_dt;
        rt.materials.load(self.host, rt.clock);

        let weapon = game.weapon_hash(ped);
        let class = classify(weapon);
        // Only the revolver dump cares about reloads.
        let reloading = class == Some(WeaponClass::Revolver) && game.reloading(ped);
        let at = game.coords(ped);
        if class.is_none() {
            rt.player_shooting = false;
        }

        if SETTINGS.persistent_brass.get() {
            if rt.model.is_none() && rt.prop_retry.ready(rt.clock) && rt.model_retry.ready(rt.clock) {
                // With nothing to stream, report the visual mode now instead of after every retry.
                if rt.models.is_empty() {
                    rt.model_retry.attempts = MODEL_ATTEMPTS - 1;
                }
                rt.model = rt.models.iter().copied().find(|&m| game.request_model(m));
                rt.model_retry.record(rt.clock, rt.model.is_some());
                if let Some(model) = rt.model {
                    // A failed spawn streams the model again; log each model once.
                    if rt.logged_model.replace(model) != Some(model) {
                        self.host.log(LogLevel::Info, &format!("props: loaded casing model {model:#018x}"));
                    }
                } else if rt.model_retry.attempts == MODEL_ATTEMPTS {
                    // `ready` is false from here on, so this logs once.
                    let (level, message) = if rt.ptfx_detour.is_some() {
                        (LogLevel::Info, "visuals: engine-native PTFX casing lifetime extension active")
                    } else {
                        (
                            LogLevel::Warn,
                            "props: no valid 64-bit title casing model loaded; running audio-only until a 64-bit hash is set in data_dir/casing_models.txt",
                        )
                    };
                    self.host.log(level, message);
                }
            }
            if let Some(class) = class {
                let shooting = game.shooting(ped);
                if shot_edge(shooting, &mut rt.player_shooting, rt.clock, &mut rt.player_ready_at) {
                    rt.last_player_shot_s = Some(rt.clock);
                    if brass::ejects_per_shot(class) {
                        self.eject(rt, ped, class, weapon, at, [0.0; 2], rt.clock);
                    } else {
                        rt.cylinders.fired(weapon, 1);
                    }
                }
                if class == WeaponClass::Revolver
                    && reloading
                    && !rt.reloading
                    && SETTINGS.revolver_dump_on_reload.get()
                {
                    for i in 0..rt.cylinders.dump(weapon) {
                        // Stagger the cylinder's clinks.
                        let due = rt.clock + f64::from(i) * 0.045;
                        let jitter = dump_offset(i, &mut rt.pool.rng);
                        self.eject(rt, ped, class, weapon, at, jitter, due);
                    }
                }
            }
        }
        rt.reloading = reloading;

        let Some(at) = at else {
            release_foot();
            return;
        };
        if !SETTINGS.persistent_brass.get() {
            self.drop_tracked(rt);
            return;
        }
        if SETTINGS.include_npcs.get() {
            self.track_npcs(rt, ped, at);
        }
        let lifetime = f64::from(SETTINGS.casing_lifetime_sec.get());
        for old in rt.pool.prune(rt.clock, lifetime, at, SETTINGS.max_casings.get() as usize) {
            game.delete(old);
        }
        // Before the idle check: a scuff is what wakes an idle pool.
        self.scuff(rt, ped, at, step_dt);
        if rt.pool.is_idle() {
            return;
        }
        let mut listener = at;
        if let Some((cam, yaw)) = game.camera() {
            self.host.audio().spatial_set_listener(cam[0], cam[1], cam[2], yaw);
            listener = cam;
        }
        let duck = rt.last_player_shot_s.map_or(1.0, |t| gunshot_duck(rt.clock - t));
        rt.pool.take_audible(rt.clock, listener, at, &mut rt.heard);
        for (bounce, density) in rt.heard.drain(..) {
            if SETTINGS.surface_clinks.get()
                && let Some(bank) = &rt.bank
            {
                let volume = (SETTINGS.clink_volume.get() * bounce.gain * density * duck).clamp(0.0, 1.0);
                let slot = (bounce.kind, bounce.surface);
                let pitch = bounce.base_pitch * rt.pool.rng.range(0.985, 1.015);
                let variant = Some(bounce.variant_seed);
                bank.clink(self.host, slot, variant, pitch, bounce.pos, volume, &mut rt.pool.rng);
            }
        }
    }

    fn shutdown(&self) {
        let mut rt = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        ptfx_brass::restore_all(self.host);
        if let Some(handle) = rt.ptfx_detour.take() {
            ptfx_brass::remove(self.host, handle);
        }
        // Props can only be deleted on the script thread; otherwise the title reclaims them.
        self.clear(&mut rt);
    }
}

declare_mod!(PersistentBrass);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heading_axes_take_radians() {
        use std::f32::consts::{FRAC_PI_2, PI};
        for (heading, forward, right) in [
            (0.0, [0.0, 1.0], [1.0, 0.0]),
            (FRAC_PI_2, [-1.0, 0.0], [0.0, 1.0]),
            (PI, [0.0, -1.0], [-1.0, 0.0]),
        ] {
            let got = heading_axes(heading);
            for k in 0..2 {
                assert!((got.0[k] - forward[k]).abs() < 1e-6, "forward at {heading}: {got:?}");
                assert!((got.1[k] - right[k]).abs() < 1e-6, "right at {heading}: {got:?}");
            }
        }
    }

    #[test]
    fn ducks_under_the_gunshot() {
        assert_eq!(gunshot_duck(0.0), 0.55);
        assert!((gunshot_duck(0.055) - 0.775).abs() < 1e-6);
        assert_eq!((gunshot_duck(0.11), gunshot_duck(-0.01), gunshot_duck(5.0)), (1.0, 1.0, 1.0));
    }

    #[test]
    fn player_shots_fire_on_a_rising_edge_or_after_25_ms_held() {
        let (mut was, mut ready_at) = (false, 0.0);
        let mut step = |shooting, now| shot_edge(shooting, &mut was, now, &mut ready_at);
        assert!(step(true, 1.000), "rising edge");
        assert!(!step(true, 1.010), "consecutive frame inside the debounce");
        assert!(!step(true, 1.024), "consecutive frame inside the debounce");
        assert!(step(true, 1.030), "held past the debounce");
        assert!(!step(true, 1.040), "the held shot restarts the debounce");
        assert!(step(true, 1.100), "slow frame");
        assert!(!step(false, 1.200), "not shooting");
        assert!(step(true, 1.210));
        assert!(!step(false, 1.215));
        assert!(step(true, 1.220), "a rising edge ignores the debounce");
        assert!(!step(false, 1.230));
        // 1200 RPM, one shot per 50 ms, is tracked in full.
        let shots = (0..40).filter(|i| step(i % 2 == 0, 2.0 + f64::from(*i) * 0.025)).count();
        assert_eq!(shots, 20);
    }

    #[test]
    fn footfalls_follow_stride_cooldown_and_teleports() {
        let (mut dist, mut ready_at) = (0.0, 0.0);
        let mut step = |from: f32, to: f32, now| {
            footfall(Some([from, 0.0, 0.0]), [to, 0.0, 0.0], 0.1, now, &mut dist, &mut ready_at)
        };
        assert_eq!(step(0.0, 0.05, 1.0), None, "too slow"); // 0.5 m/s
        assert_eq!(step(0.0, 0.3, 1.0), None);
        let (speed, dir) = step(0.3, 0.6, 1.1).expect("a stride");
        assert!((speed - 3.0).abs() < 1e-4 && dir == [1.0, 0.0]);
        assert_eq!(step(0.0, 0.3, 1.15), None);
        assert_eq!(step(0.0, 0.3, 1.2), None, "cooling down");
        assert!(step(0.0, 0.3, 1.5).is_some());
        // A running stride is longer.
        assert_eq!(step(0.0, 0.7, 2.0), None);
        assert!(step(0.0, 0.7, 2.1).is_some());
        // Slow tactical walking: 0.6 m/s reaches a stride after ten ticks.
        let fired = (0..10).filter(|&i| step(0.0, 0.06, 3.0 + f64::from(i) * 0.1).is_some()).count();
        assert_eq!(fired, 1);
        assert_eq!(step(0.0, 0.3, 5.0), None);
        assert_eq!(step(0.0, 10.0, 2.1), None, "teleport");
        assert_eq!(dist, 0.0);
    }

    #[test]
    fn prop_spawns_pause_then_retry() {
        let mut r = PropRetry::default();
        assert!(!r.failed(1.0) && !r.failed(1.0));
        r.succeeded();
        assert!(!r.failed(1.0) && !r.failed(1.0) && r.ready(1.0));
        assert!(r.failed(1.0));
        assert!(!r.ready(5.9));
        assert!(r.ready(6.0));
        assert!(!r.failed(6.0));
    }

    #[test]
    fn water_wins_only_at_or_above_the_ground() {
        let ground = Some((1.0, 7));
        assert_eq!(landing(ground, Some(1.5), 2.0, 0.0), Landing::Water(1.5));
        assert_eq!(landing(None, Some(-3.0), 2.0, 0.0), Landing::Water(-3.0));
        assert_eq!(landing(ground, Some(0.5), 2.0, 0.0), Landing::Ground(1.0, Some(7)));
        assert_eq!(landing(ground, Some(2.5), 2.0, 0.0), Landing::Ground(1.0, Some(7)));
        assert_eq!(landing(None, None, 2.0, 0.0), Landing::Ground(0.0, None));
    }

    #[test]
    fn model_requests_are_throttled_and_capped() {
        let mut r = ModelRetry::default();
        for i in 0..5 {
            let now = f64::from(i) * 2.0;
            assert!(r.ready(now));
            r.record(now, false);
            assert!(!r.ready(now + 1.9));
        }
        assert!(!r.ready(1000.0));
    }

    #[test]
    fn parses_model_overrides() {
        let text = "# c\n 0x0123456789ABCDEF \n\nw_am_case\n0xZZ\n0x10000000000000000\n";
        assert_eq!(parse_models(text), vec![0x0123_4567_89AB_CDEF]);
    }
}
