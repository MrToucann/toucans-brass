//! Engine-native shell-casing persistence with mod-owned ground physics for settled casings.
//! No asset is modified.
//!
//! A casing runs untouched vanilla physics until `SETTLE_RATIO`. From there its `m_invLife` is
//! shrunk, and once it is at rest it moves into a table: every update pins its position, zero
//! velocity and rotation. A boot kicks the table entry, which this module integrates itself, since
//! the title's collision and gravity curves have faded out by that age.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use pengvin_mod::detours::{DetourDesc, HOOK_OK};
use pengvin_mod::hooks::Memory;
use pengvin_mod::{Host, LogLevel};

use crate::config::SETTINGS;
use crate::supported_build;

/// `ptxEmitterInst::UpdatePoints`.
const UPDATE_RVA: usize = 0x04F3_D510;
const UPDATE_BYTES: [u8; 16] =
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78];

/// Double-buffer index of the particle point lists.
const BUF_INDEX_RVA: usize = 0x06DC_C3A4;
/// `ptxPointItem` pool bases, one per buffer, at `+8 + 8 * index`.
const POOLS_RVA: usize = 0x06DC_C388;

/// `ptfxAttach::Attach`.
const ATTACH_RVA: usize = 0x04E9_0590;
const ATTACH_BYTES: [u8; 10] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x50];
/// `ptfxAttach::GetAttachEntity`. The bytes end in a `call rel32`, on an instruction boundary.
const GET_ATTACH_ENTITY_RVA: usize = 0x0523_0430;
const GET_ATTACH_ENTITY_BYTES: [u8; 12] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0xE8, 0xE4, 0x7F, 0xC6, 0xFF];
/// Life ratio past which a casing has certainly left the gun.
const DEPARTED_RATIO: f32 = 0.25;

const EMITTER_RULE: usize = 0x88;
const EMITTER_LIST: usize = 0x390;
const RULE_NAME: usize = 0x20;
const POINT_STRIDE: usize = 0xB0;
const POINT_LIFE_RATIO: usize = 0x1C;
const POINT_INV_LIFE: usize = 0x98;
/// `m_prevPos.xyz` and `m_currPos.xyz`, world coordinates.
const POINT_PREV_POS: usize = 0x00;
const POINT_POS: usize = 0x10;
const POINT_PREV_Z: usize = POINT_PREV_POS + 8;
const POINT_CURR_Z: usize = POINT_POS + 8;
/// `m_currVel`, a `half4`: unit direction and speed.
const POINT_VEL: usize = 0x50;
/// `m_currRot`, a `half4`.
const POINT_ROT: usize = 0x60;
const MAX_POINTS: i32 = 256;
/// Fastest speed, m/s, and largest height change per update, m, of a casing at rest.
const REST_SPEED: f32 = 0.15;
const REST_DZ_M: f32 = 0.002;

/// Life ratio past which a casing has landed and settled.
const SETTLE_RATIO: f32 = 0.80;
/// Points this close to death are left to fade out.
const DYING_RATIO: f32 = 0.99;
/// `m_invLife` of a flushed casing: the last 0.2 of its life takes 0.1 s, or 0.5 s in slow motion.
const FLUSH_INV_LIFE: f32 = 2.0;
/// How long after a clear shell emitters keep flushing.
const FLUSH_WINDOW_MS: u64 = 2000;
/// Vanilla seconds spent reaching `SETTLE_RATIO`.
const VANILLA_SETTLE_S: f32 = 3.4;

/// Slots of the settled table (a power of two) and how many are probed per key.
const TABLE_LEN: usize = 512;
const PROBES: usize = 8;
/// A point this far from its table entry is another particle in a reused index.
const SAME_CASING_M: f32 = 0.5;

/// Settled points older than this ratio are not kicked.
const KICK_RATIO_END: f32 = 0.96;
/// Slowest boot that kicks, m/s.
const KICK_MIN_SPEED: f32 = 0.45;
/// Boot-sole hit volume around the foot bone.
const BOOT_REACH_M: f32 = 0.17;
const BOOT_REACH_Z_M: f32 = 0.22;
/// Largest random turn of a kicked casing, radians (28 degrees).
const KICK_JITTER_RAD: f32 = 0.49;
const KICK_COOLDOWN_S: f32 = 0.35;
const MAX_KICK_EVENTS: usize = 8;

const GRAVITY: f32 = 9.81;
/// Horizontal drag while off the ground, 1/s; keeps a sprint kick under half a metre.
const AIR_DRAG: f32 = 6.0;
/// Horizontal drag while sliding, 1/s.
const GROUND_DRAG: f32 = 14.0;
/// Slowest impact that bounces, on top of the speed one step of gravity adds.
const BOUNCE_MIN_SPEED: f32 = 0.18;
const BOUNCE_RESTITUTION: f32 = 0.28;
const BOUNCE_FRICTION: f32 = 0.68;

/// Sweep period, and how long an entry may go without an update before it is dropped.
const SWEEP_MS: u64 = 1500;

const EMITTER_PREFIX: &str = "weap_eject_";
const MAX_NAME: usize = 64;
const MAX_LOGGED: usize = 64;

static HOST: OnceLock<Host> = OnceLock::new();
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Address of `ptfxAttach::Attach`; `0` while unverified.
static ATTACH_FN: AtomicUsize = AtomicUsize::new(0);
/// Address of `ptfxAttach::GetAttachEntity`; `0` while unverified.
static GET_ATTACH_FN: AtomicUsize = AtomicUsize::new(0);
/// Set once the first detach has been logged.
static DETACH_LOGGED: AtomicBool = AtomicBool::new(false);
static STOPPED: AtomicBool = AtomicBool::new(false);
static LOGS: Mutex<Logs> = Mutex::new(Logs { queue: Vec::new(), seen: Vec::new() });
/// Set while `Logs::queue` holds lines.
static HAS_LOGS: AtomicBool = AtomicBool::new(false);
static CACHES: Caches = Caches::new();
/// Locked only for shell emitters and to drain kicks.
static STATE: Mutex<State> = Mutex::new(State::new());
/// Mirrors of `State`, for lock-free checks.
static HAS_SETTLED: AtomicBool = AtomicBool::new(false);
static HAS_KICKS: AtomicBool = AtomicBool::new(false);
/// `now_ms` of the last stale-entry sweep.
static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);

/// `now_ms` until which a clear flushes settled casings.
static FLUSH_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

/// Monotonic milliseconds since the first call.
fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// One boot: foot bone position, unit horizontal move direction and horizontal speed.
#[derive(Clone, Copy, Default)]
pub struct Foot {
    pub pos: [f32; 3],
    pub dir: [f32; 2],
    pub speed: f32,
    pub active: bool,
}

/// One `Foot` as `f32` bits, written by the script thread and read by the detour.
struct FootSlot {
    values: [AtomicU32; 6],
    active: AtomicBool,
}

impl FootSlot {
    const fn new() -> Self {
        Self { values: [const { AtomicU32::new(0) }; 6], active: AtomicBool::new(false) }
    }

    fn store(&self, foot: Foot) {
        let values = [foot.pos[0], foot.pos[1], foot.pos[2], foot.dir[0], foot.dir[1], foot.speed];
        for (slot, value) in self.values.iter().zip(values) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        self.active.store(foot.active, Ordering::Release);
    }

    fn load(&self) -> Foot {
        let active = self.active.load(Ordering::Acquire);
        let [x, y, z, dx, dy, speed] =
            std::array::from_fn(|i| f32::from_bits(self.values[i].load(Ordering::Relaxed)));
        Foot { pos: [x, y, z], dir: [dx, dy], speed, active }
    }
}

/// Left and right.
static FEET: [FootSlot; 2] = [FootSlot::new(), FootSlot::new()];

pub fn set_player_feet(left: Foot, right: Foot) {
    FEET[0].store(left);
    FEET[1].store(right);
}

fn player_feet() -> [Foot; 2] {
    [FEET[0].load(), FEET[1].load()]
}

/// Nearest IEEE-754 half, ties to even; out of range clamps to the largest finite value, NaN is zero.
fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        return 0;
    }
    let bits = v.clamp(-65504.0, 65504.0).to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 112;
    let mant = bits & 0x7F_FFFF;
    // Too small even for a subnormal half.
    if exp < -10 {
        return sign;
    }
    let (value, shift, head) = if exp <= 0 {
        (mant | 0x80_0000, (14 - exp) as u32, 0)
    } else {
        (mant, 13, (exp as u32) << 10)
    };
    let kept = head | (value >> shift);
    let (rest, half) = (value & ((1 << shift) - 1), 1 << (shift - 1));
    let up = rest > half || (rest == half && kept & 1 == 1);
    sign | (kept + u32::from(up)) as u16
}

/// The value of an IEEE-754 half.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from(bits >> 10) & 0x1F;
    let mant = u32::from(bits & 0x3FF);
    let magnitude = match exp {
        // Zero and subnormals: `mant` units of 2^-24.
        0 => (mant as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        0x1F => 0x7F80_0000 | (mant << 13),
        _ => ((exp + 112) << 23) | (mant << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// `half4` to its `xyz` and raw `w`.
fn unpack_rot(packed: u64) -> ([f32; 3], u16) {
    (std::array::from_fn(|i| f16_to_f32((packed >> (16 * i)) as u16)), (packed >> 48) as u16)
}

fn pack_rot(rot: [f32; 3], w: u16) -> u64 {
    let [x, y, z] = rot.map(|v| u64::from(f32_to_f16(v)));
    x | y << 16 | z << 32 | u64::from(w) << 48
}

/// A casing at rest or kicked, identified by emitter and point index: the pools are
/// double-buffered, so a point's address alternates.
#[derive(Clone, Copy)]
struct SettledShell {
    emitter: usize,
    idx: u16,
    pos: [f32; 3],
    floor_z: f32,
    vel: [f32; 3],
    rot: [f32; 3],
    rot_w: u16,
    spin: [f32; 3],
    moving: bool,
    cooldown: f32,
    /// `State::tick` of the last update that found the point.
    seen: u64,
    /// `now_ms` of that update.
    seen_ms: u64,
}

/// A boot struck a casing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KickEvent {
    pub pos: [f32; 3],
    /// Boot speed, m/s.
    pub speed: f32,
}

/// Uniform values from a seed (splitmix64).
struct Hash(u64);

impl Hash {
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut h = self.0;
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        lo + (hi - lo) * (f32::from(h as u16) / f32::from(u16::MAX))
    }

    /// A magnitude in `lo..hi` with a random sign.
    fn signed(&mut self, lo: f32, hi: f32) -> f32 {
        let magnitude = self.range(lo, hi);
        if self.range(-1.0, 1.0) < 0.0 { -magnitude } else { magnitude }
    }
}

impl SettledShell {
    /// Launches the casing if this boot strikes it.
    fn kick(&mut self, foot: Foot) -> bool {
        let (ox, oy) = (self.pos[0] - foot.pos[0], self.pos[1] - foot.pos[1]);
        let out = ox.hypot(oy);
        let height = (self.pos[2] - foot.pos[2]).abs();
        // Comparisons are false for NaN.
        if !(foot.active && foot.speed >= KICK_MIN_SPEED && out <= BOOT_REACH_M && height <= BOOT_REACH_Z_M) {
            return false;
        }
        // Off the edge of the sole casings scatter sideways; ahead of it they skitter forward.
        let [ox, oy] = if out > 1e-4 { [ox / out, oy / out] } else { foot.dir };
        let (x, y) = (0.55 * ox + 0.45 * foot.dir[0], 0.55 * oy + 0.45 * foot.dir[1]);
        let len = x.hypot(y);
        // Radial and travel cancel right behind the heel.
        let [x, y] = if len > 1e-4 { [x / len, y / len] } else { [ox, oy] };

        let [px, py] = [self.pos[0], self.pos[1]].map(|v| u64::from(v.to_bits()));
        let mut hash = Hash(self.emitter as u64 ^ u64::from(self.idx) << 48 ^ px ^ py << 32);
        let (sin, cos) = hash.range(-KICK_JITTER_RAD, KICK_JITTER_RAD).sin_cos();
        let (x, y) = (x * cos - y * sin, x * sin + y * cos);

        // 0 is a slow walk, 1 a sprint.
        let frac = ((foot.speed - 0.5) / 5.0).clamp(0.0, 1.0);
        let h_speed = (1.05 + 1.85 * frac) * hash.range(0.65, 1.25);
        let v_hop = (0.15 + 0.75 * frac) * hash.range(0.4, 1.15);
        self.vel = [x * h_speed, y * h_speed, v_hop];
        self.spin = [hash.signed(4.0, 9.0), hash.signed(4.0, 9.0), hash.signed(6.0, 12.0)];
        self.moving = true;
        self.cooldown = KICK_COOLDOWN_S;
        true
    }

    /// One step of gravity, floor bounce, drag and tumble.
    fn integrate(&mut self, step: f32) {
        self.vel[2] -= GRAVITY * step;
        for k in 0..3 {
            self.pos[k] += self.vel[k] * step;
        }
        if self.pos[2] <= self.floor_z {
            self.pos[2] = self.floor_z;
            // Without the gravity term a resting casing re-bounces forever below ~54 fps.
            if self.vel[2] < -(BOUNCE_MIN_SPEED + GRAVITY * step) {
                self.vel[2] = -self.vel[2] * BOUNCE_RESTITUTION;
                self.vel[0] *= BOUNCE_FRICTION;
                self.vel[1] *= BOUNCE_FRICTION;
            } else {
                self.vel[2] = 0.0;
                let damp = (-GROUND_DRAG * step).exp();
                self.vel[0] *= damp;
                self.vel[1] *= damp;
            }
        } else {
            let damp = (-AIR_DRAG * step).exp();
            self.vel[0] *= damp;
            self.vel[1] *= damp;
        }
        let h_speed = self.vel[0].hypot(self.vel[1]);
        for k in 0..3 {
            self.rot[k] += self.spin[k] * h_speed * step;
        }
        if self.pos[2] <= self.floor_z + 0.002 && self.vel[2].abs() < 0.05 && h_speed < 0.04 {
            self.pos[2] = self.floor_z;
            self.vel = [0.0; 3];
            self.moving = false;
        }
    }
}

/// Settled casings in a linear-probed table, and the kicks not yet heard.
struct State {
    table: [Option<SettledShell>; TABLE_LEN],
    count: usize,
    kicks: [KickEvent; MAX_KICK_EVENTS],
    kick_count: usize,
    /// Counts shell emitter updates.
    tick: u64,
}

impl State {
    const fn new() -> Self {
        Self {
            table: [None; TABLE_LEN],
            count: 0,
            kicks: [KickEvent { pos: [0.0; 3], speed: 0.0 }; MAX_KICK_EVENTS],
            kick_count: 0,
            tick: 0,
        }
    }

    fn probe(emitter: usize, idx: u16) -> impl Iterator<Item = usize> {
        let home = ((emitter >> 4).wrapping_mul(0x9E37_79B1)).wrapping_add(usize::from(idx));
        (0..PROBES).map(move |i| home.wrapping_add(i) & (TABLE_LEN - 1))
    }

    fn find(&self, emitter: usize, idx: u16) -> Option<usize> {
        Self::probe(emitter, idx)
            .find(|&s| self.table[s].is_some_and(|c| c.emitter == emitter && c.idx == idx))
    }

    /// Stores a new entry. With no free probe it replaces the one unseen for longest, as emitters
    /// die and lists shrink without their entries being visited again.
    fn insert(&mut self, shell: SettledShell) {
        let slot = Self::probe(shell.emitter, shell.idx)
            .min_by_key(|&s| self.table[s].map_or(0, |c| c.seen));
        if let Some(slot) = slot {
            self.count += usize::from(self.table[slot].is_none());
            self.table[slot] = Some(shell);
        }
    }

    fn remove(&mut self, slot: usize) {
        if self.table[slot].take().is_some() {
            self.count -= 1;
        }
    }

    /// Drops every entry of an emitter.
    fn evict_emitter(&mut self, emitter: usize) {
        for slot in 0..TABLE_LEN {
            if self.table[slot].is_some_and(|c| c.emitter == emitter) {
                self.remove(slot);
            }
        }
    }

    /// Drops entries not updated for `SWEEP_MS`: their emitters died or expired.
    fn remove_stale(&mut self, now_ms: u64) {
        for slot in 0..TABLE_LEN {
            if self.table[slot].is_some_and(|c| now_ms.saturating_sub(c.seen_ms) > SWEEP_MS) {
                self.remove(slot);
            }
        }
    }

    /// Drops the event when the queue is full.
    fn push_kick(&mut self, event: KickEvent) {
        if let Some(slot) = self.kicks.get_mut(self.kick_count) {
            *slot = event;
            self.kick_count += 1;
        }
    }

    fn drain_kicks(&mut self, out: &mut Vec<KickEvent>) {
        out.extend_from_slice(&self.kicks[..self.kick_count]);
        self.kick_count = 0;
    }

    fn clear(&mut self) {
        self.table = [None; TABLE_LEN];
        (self.count, self.kick_count) = (0, 0);
    }
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn publish(state: &State) {
    HAS_SETTLED.store(state.count > 0, Ordering::Release);
    HAS_KICKS.store(state.kick_count > 0, Ordering::Release);
}

/// Whether any casing is in the settled table.
pub fn has_settled() -> bool {
    HAS_SETTLED.load(Ordering::Acquire)
}

/// Replaces `out` with the kicks since the last call. Lock-free when there are none.
pub fn take_kick_events(out: &mut Vec<KickEvent>) {
    out.clear();
    if !HAS_KICKS.load(Ordering::Acquire) {
        return;
    }
    let mut state = state();
    state.drain_kicks(out);
    publish(&state);
}

/// Drops unheard kicks. Lock-free when there are none.
pub fn clear_kicks() {
    if !HAS_KICKS.load(Ordering::Acquire) {
        return;
    }
    let mut state = state();
    state.kick_count = 0;
    publish(&state);
}

/// Forgets all settled casings and kicks, and has shell emitters fade their settled particles.
pub fn clear_settled() {
    // Unconditional: slowed casings that are still moving are not in the table.
    FLUSH_UNTIL_MS.store(now_ms().saturating_add(FLUSH_WINDOW_MS), Ordering::Release);
    forget_settled();
}

/// Drops settled casings and kicks without opening the flush window. Lock-free when there are none.
pub fn forget_settled() {
    if HAS_SETTLED.load(Ordering::Acquire) || HAS_KICKS.load(Ordering::Acquire) {
        reset_state();
    }
}

/// Once per `SWEEP_MS`, drops stale entries. Lock-free on all other calls.
fn sweep(now_ms: u64) {
    if !HAS_SETTLED.load(Ordering::Relaxed)
        || now_ms.saturating_sub(LAST_SWEEP_MS.load(Ordering::Relaxed)) < SWEEP_MS
    {
        return;
    }
    LAST_SWEEP_MS.store(now_ms, Ordering::Relaxed);
    let mut state = state();
    state.remove_stale(now_ms);
    publish(&state);
}

/// Direct-mapped, lock-free caches of emitter rule addresses. `0` is empty.
struct Caches {
    neg: [AtomicUsize; 128],
    pos: [AtomicUsize; 64],
}

impl Caches {
    const fn new() -> Self {
        Self { neg: [const { AtomicUsize::new(0) }; 128], pos: [const { AtomicUsize::new(0) }; 64] }
    }

    /// The slot `rule` maps to; `cache.len()` is a power of two.
    fn slot(cache: &[AtomicUsize], rule: usize) -> &AtomicUsize {
        &cache[((rule >> 4) ^ (rule >> 12)) & (cache.len() - 1)]
    }

    fn clear(&self) {
        self.neg.iter().chain(&self.pos).for_each(|slot| slot.store(0, Ordering::Relaxed));
    }
}

struct Logs {
    queue: Vec<String>,
    /// Emitter names already announced.
    seen: Vec<String>,
}

fn logs() -> MutexGuard<'static, Logs> {
    LOGS.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn is_shell_emitter_name(name: &str) -> bool {
    let has = |words: &[&str]| {
        words.iter().any(|w| name.as_bytes().windows(w.len()).any(|x| x.eq_ignore_ascii_case(w.as_bytes())))
    };
    name.get(..EMITTER_PREFIX.len()).is_some_and(|p| p.eq_ignore_ascii_case(EMITTER_PREFIX))
        && has(&["shell", "casing", "hull", "brass", "cartridge"])
        && !has(&["smoke", "spark", "flash", "flare", "gas", "muzzle", "muz", "heat", "mist", "steam", "dust"])
}

/// The `m_invLife` that makes the settled stretch last the rest of `lifetime_sec`.
fn compute_target_inv_life(lifetime_sec: f32) -> f32 {
    let target_s = lifetime_sec.clamp(10.0, 600.0);
    (1.0 - SETTLE_RATIO) / (target_s - VANILLA_SETTLE_S).max(1.0)
}

/// Fault-guarded title memory; both calls return `false` instead of faulting.
trait TitleMemory {
    fn read(&self, addr: usize, out: &mut [u8]) -> bool;
    fn write(&self, addr: usize, data: &[u8]) -> bool;
}

impl TitleMemory for Memory {
    fn read(&self, addr: usize, out: &mut [u8]) -> bool {
        Memory::read(self, addr, out)
    }

    fn write(&self, addr: usize, data: &[u8]) -> bool {
        // SAFETY: only `Mem::set` calls this, on a field of a shell emitter's point or effect.
        unsafe { Memory::write(self, addr, data) }
    }
}

/// Plain numbers, valid for any bit pattern.
trait Plain: Copy + Default {}
impl Plain for i32 {}
impl Plain for f32 {}
impl Plain for u64 {}
impl Plain for usize {}
impl Plain for [f32; 3] {}

struct Mem<M: TitleMemory>(M);

/// A name read into the stack.
struct NameBuf {
    buf: [u8; MAX_NAME],
    len: usize,
}

impl NameBuf {
    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

/// State to hold a point at through one update.
struct Pin {
    item: usize,
    pos: [f32; 3],
    rot: u64,
}

/// What one update applies to an emitter's points.
struct Pass {
    target: f32,
    /// Address of the emitter instance.
    emitter: usize,
    feet: [Foot; 2],
    /// Physics step, seconds.
    step: f32,
    now_ms: u64,
}

fn physics_step(dt: f32) -> f32 {
    if dt.is_finite() { dt.clamp(0.001, 0.05) } else { 1.0 / 60.0 }
}

impl<M: TitleMemory> Mem<M> {
    fn get<T: Plain>(&self, addr: usize) -> Option<T> {
        if addr == 0 || addr.checked_add(size_of::<T>()).is_none() {
            return None;
        }
        let mut value = T::default();
        // SAFETY: `value` is a `Plain` local, viewed as its own bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut value).cast::<u8>(), size_of::<T>()) };
        self.0.read(addr, bytes).then_some(value)
    }

    /// The non-null pointer stored at `base + off`.
    fn ptr(&self, base: usize, off: usize) -> Option<usize> {
        self.get::<usize>(base.checked_add(off)?).filter(|&p| p != 0)
    }

    /// A printable ASCII string whose NUL lies within `MAX_NAME` bytes, fetched in one read.
    fn name(&self, addr: usize) -> Option<NameBuf> {
        if addr == 0 || addr.checked_add(MAX_NAME).is_none() {
            return None;
        }
        let mut buf = [0u8; MAX_NAME];
        let mut read_len = MAX_NAME;
        if !self.0.read(addr, &mut buf) {
            // A short name can end just before an unmapped page.
            let to_page_end = 0x1000 - (addr & 0xFFF);
            if to_page_end >= MAX_NAME || !self.0.read(addr, &mut buf[..to_page_end]) {
                return None;
            }
            read_len = to_page_end;
        }
        let len = buf[..read_len].iter().position(|&b| b == 0)?;
        buf[..len].iter().all(|b| (0x20..=0x7E).contains(b)).then_some(NameBuf { buf, len })
    }

    fn set<T: Plain>(&self, addr: usize, value: T) -> bool {
        // SAFETY: `value` is a `Plain` local, viewed as its own bytes.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) };
        self.0.write(addr, bytes)
    }

    /// The first item and item count of an emitter's live point list.
    fn points(&self, title_base: usize, emitter_inst: usize) -> Option<(usize, usize)> {
        let idx = self.get::<i32>(title_base.checked_add(BUF_INDEX_RVA)?)?;
        let idx = usize::try_from(idx).ok().filter(|&i| i <= 1)?;
        let pool = self.ptr(title_base, POOLS_RVA + 8 + 8 * idx)?;
        let list = emitter_inst.checked_add(EMITTER_LIST + 4 * idx)?;
        let field = |off: usize| self.get::<i32>(list.checked_add(off)?);
        let count = field(8)?.checked_add(field(16)?).filter(|c| (0..=MAX_POINTS).contains(c))?;
        // An empty list is reported so its entries can be evicted; its `start` means nothing.
        if count == 0 {
            return Some((pool, 0));
        }
        let start = usize::try_from(field(0)?).ok()?;
        let items = pool.checked_add(start.checked_mul(POINT_STRIDE)?)?;
        Some((items, usize::try_from(count).ok()?))
    }

    /// Whether the point is neither moving nor changing height. Unreadable or NaN is not.
    fn at_rest(&self, item: usize) -> bool {
        let z = |off: usize| self.get::<f32>(item + off);
        let (Some(prev_z), Some(curr_z), Some(vel)) =
            (z(POINT_PREV_Z), z(POINT_CURR_Z), self.get::<u64>(item + POINT_VEL))
        else {
            return false;
        };
        let speed = f16_to_f32((vel >> 48) as u16).abs();
        speed <= REST_SPEED && (curr_z - prev_z).abs() <= REST_DZ_M
    }

    /// Writes only what differs from the pinned state.
    fn pin(&self, pin: &Pin) {
        for off in [POINT_PREV_POS, POINT_POS] {
            if self.get::<[f32; 3]>(pin.item + off) != Some(pin.pos) {
                self.set(pin.item + off, pin.pos);
            }
        }
        for (off, value) in [(POINT_VEL, 0u64), (POINT_ROT, pin.rot)] {
            if self.get::<u64>(pin.item + off) != Some(value) {
                self.set(pin.item + off, value);
            }
        }
    }

    /// Slows every old point of the list, and advances and pins those in the settled table.
    /// Airborne and dying points are untouched and lose any entry their index had.
    /// Returns whether any point's casing has left the gun.
    fn update_points(&self, items: usize, count: usize, pass: &Pass, state: &mut State, pins: &mut Vec<Pin>) -> bool {
        let mut departed = false;
        state.tick += 1;
        if count == 0 {
            state.evict_emitter(pass.emitter);
        }
        for i in 0..count {
            let Some(item) = i.checked_mul(POINT_STRIDE).and_then(|off| items.checked_add(off)) else {
                return departed;
            };
            let Ok(idx) = u16::try_from(i) else { return departed };
            let field = |off: usize| item.checked_add(off).and_then(|a| self.get::<f32>(a));
            let (Some(ratio), Some(inv_life)) = (field(POINT_LIFE_RATIO), field(POINT_INV_LIFE)) else {
                continue;
            };
            // False for NaN.
            departed |= ratio >= DEPARTED_RATIO;
            let mut slot = state.find(pass.emitter, idx);
            // False for NaN.
            if !(SETTLE_RATIO..DYING_RATIO).contains(&ratio) {
                if let Some(slot) = slot {
                    state.remove(slot);
                }
                continue;
            }
            if inv_life.is_finite() && (inv_life - pass.target).abs() > pass.target * 0.05 {
                self.set(item + POINT_INV_LIFE, pass.target);
            }
            let Some(pos) = self.get::<[f32; 3]>(item + POINT_POS) else { continue };
            if let Some(at) = slot
                && let Some(shell) = state.table[at]
                && (0..3).any(|k| (pos[k] - shell.pos[k]).abs() > SAME_CASING_M)
            {
                state.remove(at);
                slot = None;
            }
            let Some(slot) = slot else {
                if pos.iter().all(|v| v.is_finite())
                    && self.at_rest(item)
                    && let Some(packed) = self.get::<u64>(item + POINT_ROT)
                {
                    let (rot, rot_w) = unpack_rot(packed);
                    state.insert(SettledShell {
                        emitter: pass.emitter,
                        idx,
                        pos,
                        floor_z: pos[2],
                        vel: [0.0; 3],
                        rot,
                        rot_w,
                        spin: [0.0; 3],
                        moving: false,
                        cooldown: 0.0,
                        seen: state.tick,
                        seen_ms: pass.now_ms,
                    });
                    let pin = Pin { item, pos, rot: pack_rot(rot, rot_w) };
                    self.pin(&pin);
                    pins.push(pin);
                }
                continue;
            };
            let Some(mut shell) = state.table[slot] else { continue };
            (shell.seen, shell.seen_ms) = (state.tick, pass.now_ms);
            shell.cooldown = (shell.cooldown - pass.step).max(0.0);
            if !shell.moving
                && shell.cooldown <= 0.0
                && ratio < KICK_RATIO_END
                && let Some(foot) = pass.feet.iter().copied().find(|&foot| shell.kick(foot))
            {
                state.push_kick(KickEvent { pos: shell.pos, speed: foot.speed });
            }
            if shell.moving {
                shell.integrate(pass.step);
            }
            state.table[slot] = Some(shell);
            let pin = Pin { item, pos: shell.pos, rot: pack_rot(shell.rot, shell.rot_w) };
            self.pin(&pin);
            pins.push(pin);
        }
        departed
    }

    /// Drops the emitter's entries and lets its settled points expire. Unless `explicit_clear`,
    /// only points this mod slowed are touched, so vanilla-rate casings stay vanilla.
    fn flush_points(&self, items: usize, count: usize, emitter: usize, explicit_clear: bool, state: &mut State) {
        // The fastest rate `update_points` writes, with its tolerance.
        let slowed_max = compute_target_inv_life(10.0) * 1.05;
        state.evict_emitter(emitter);
        for i in 0..count {
            let Some(item) = i.checked_mul(POINT_STRIDE).and_then(|off| items.checked_add(off)) else { return };
            let field = |off: usize| item.checked_add(off).and_then(|a| self.get::<f32>(a));
            let (Some(ratio), Some(inv_life)) = (field(POINT_LIFE_RATIO), field(POINT_INV_LIFE)) else {
                continue;
            };
            // False for NaN. Up to 1.0: a slowed casing past `DYING_RATIO` would still linger.
            if (SETTLE_RATIO..1.0).contains(&ratio)
                && inv_life.is_finite()
                && inv_life < FLUSH_INV_LIFE * 0.95
                && (explicit_clear || inv_life <= slowed_max)
            {
                self.set(item + POINT_INV_LIFE, FLUSH_INV_LIFE);
            }
        }
    }

    /// One update of a shell emitter's points, under the current settings.
    /// Returns whether a casing has left the gun; never while flushing.
    fn apply(&self, items: usize, count: usize, emitter: usize, dt: f32, state: &mut State, pins: &mut Vec<Pin>) -> bool {
        let enabled = SETTINGS.enabled.get() && SETTINGS.persistent_brass.get();
        let explicit_clear = now_ms() < FLUSH_UNTIL_MS.load(Ordering::Acquire);
        if explicit_clear || !enabled {
            self.flush_points(items, count, emitter, explicit_clear, state);
            return false;
        }
        let target = compute_target_inv_life(SETTINGS.casing_lifetime_sec.get());
        let pass = Pass { target, emitter, feet: player_feet(), step: physics_step(dt), now_ms: now_ms() };
        self.update_points(items, count, &pass, state, pins)
    }

    /// Pins again whatever the update changed.
    fn repin(&self, pins: &[Pin]) {
        for pin in pins {
            // The update may have reused the slot for a point that is still in the air.
            let settled = self
                .get::<f32>(pin.item + POINT_LIFE_RATIO)
                .is_some_and(|r| (SETTLE_RATIO..DYING_RATIO).contains(&r));
            if settled {
                self.pin(pin);
            }
        }
    }
}

/// Whether `rule` is a shell emitter rule. `found` gets the name the first time it is read.
fn is_shell_rule(caches: &Caches, mem: &Mem<impl TitleMemory>, rule: usize, found: impl FnOnce(&str)) -> bool {
    let neg = Caches::slot(&caches.neg, rule);
    if neg.load(Ordering::Relaxed) == rule {
        return false;
    }
    let pos = Caches::slot(&caches.pos, rule);
    if pos.load(Ordering::Relaxed) == rule {
        return true;
    }
    // An unreadable name is not cached, so it is tried again.
    let Some(name) = mem.ptr(rule, RULE_NAME).and_then(|p| mem.name(p)) else { return false };
    if !is_shell_emitter_name(name.as_str()) {
        neg.store(rule, Ordering::Relaxed);
        return false;
    }
    pos.store(rule, Ordering::Relaxed);
    found(name.as_str());
    true
}

fn announce(name: &str) {
    let mut logs = logs();
    if logs.seen.len() >= MAX_LOGGED || logs.seen.iter().any(|n| n == name) {
        return;
    }
    let lifetime = SETTINGS.casing_lifetime_sec.get();
    logs.seen.push(name.to_owned());
    logs.queue.push(format!(
        "ptfx_brass: tracking \"{name}\" (2-stage physics-preserving persistence -> {lifetime:.0}s)"
    ));
    HAS_LOGS.store(true, Ordering::Release);
}

/// Does not allocate unless a settled casing is pinned. Returns whether a casing has left the gun.
fn on_update(emitter_inst: usize, dt: f32, pins: &mut Vec<Pin>) -> bool {
    // Disabled settings do not return here: settled casings still have to be flushed.
    if STOPPED.load(Ordering::Relaxed) {
        return false;
    }
    let Some(host) = HOST.get() else { return false };
    let mem = Mem(host.memory());
    let Some(rule) = mem.ptr(emitter_inst, EMITTER_RULE) else { return false };
    if !is_shell_rule(&CACHES, &mem, rule, announce) {
        return false;
    }
    if let Some((items, count)) = mem.points(host.title_base(), emitter_inst) {
        let mut state = state();
        let departed = mem.apply(items, count, emitter_inst, dt, &mut state, pins);
        publish(&state);
        return departed;
    }
    false
}

fn after_update(pins: &[Pin], effect_inst: *mut u8, departed: bool) {
    let Some(host) = HOST.get() else { return };
    let mem = Mem(host.memory());
    mem.repin(pins);
    if departed {
        detach_if_ready(effect_inst);
    }
}

/// Calls `detach` if the effect still has an attach entity. Returns whether it did.
fn detach_if_attached(entity: impl FnOnce() -> *const u8, detach: impl FnOnce()) -> bool {
    let attached = !entity().is_null();
    if attached {
        detach();
    }
    attached
}

/// Detaches an effect that still follows the weapon once its casing is out, so destroying the
/// weapon entity does not kill it. Call only outside the original update.
fn detach_if_ready(effect_inst: *mut u8) {
    let attach = ATTACH_FN.load(Ordering::Acquire);
    let get_attach = GET_ATTACH_FN.load(Ordering::Acquire);
    if attach == 0 || get_attach == 0 || effect_inst.is_null() {
        return;
    }
    // SAFETY: `install` verified the prologue of the function at this address.
    let attach: Attach = unsafe { std::mem::transmute(attach) };
    // SAFETY: as above.
    let get_attach: GetAttachEntity = unsafe { std::mem::transmute(get_attach) };
    let detached = detach_if_attached(
        // SAFETY: `effect_inst` is the live effect of this update.
        || unsafe { get_attach(effect_inst) },
        // SAFETY: as above; a null entity detaches it.
        || unsafe { attach(effect_inst, std::ptr::null(), -1, 0, 0) },
    );
    if detached && !DETACH_LOGGED.swap(true, Ordering::Relaxed) {
        // Queued: this is not the script thread.
        logs().queue.push("ptfx_brass: detached shell effect from weapon entity".to_owned());
        HAS_LOGS.store(true, Ordering::Release);
    }
}

type UpdatePoints = unsafe extern "win64" fn(*mut u8, *mut u8, *mut u8, f32) -> u64;
/// `(effect_inst, entity, bone_idx, attach_mode, flag)`.
type Attach = unsafe extern "win64" fn(*mut u8, *const u8, i32, i32, u8);
/// `effect_inst` to its attached `fwEntity`, or null.
type GetAttachEntity = unsafe extern "win64" fn(*mut u8) -> *const u8;

// Returns `u64` only to pass the original's RAX through untouched.
unsafe extern "win64" fn update_detour(emitter_inst: *mut u8, effect_inst: *mut u8, arg3: *mut u8, dt: f32) -> u64 {
    let original = ORIGINAL.load(Ordering::Acquire);
    if original == 0 {
        return 0;
    }
    // Slow first so this update already ages the points at the new rate. Never unwind into the title.
    let mut pins = Vec::new();
    let departed =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_update(emitter_inst as usize, dt, &mut pins)))
            .unwrap_or(false);
    // SAFETY: the host stored the trampoline for this target before enabling the detour.
    let original: UpdatePoints = unsafe { std::mem::transmute(original) };
    let result = unsafe { original(emitter_inst, effect_inst, arg3, dt) };
    // Detaching waits until here so `Attach` never runs while the update is mid-frame.
    if departed || !pins.is_empty() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| after_update(&pins, effect_inst, departed)));
    }
    result
}

/// Sweeps stale entries and logs queued lines. Script thread only.
pub fn sync(host: Host) {
    if HAS_SETTLED.load(Ordering::Relaxed) {
        sweep(now_ms());
    }
    if !HAS_LOGS.load(Ordering::Acquire) {
        return;
    }
    let lines = {
        let mut logs = logs();
        HAS_LOGS.store(false, Ordering::Release);
        std::mem::take(&mut logs.queue)
    };
    for line in lines {
        host.log(LogLevel::Info, &line);
    }
}

/// Stops further slowing. Nothing to restore: only live particles were written.
pub fn restore_all(_host: Host) {
    STOPPED.store(true, Ordering::Relaxed);
    ATTACH_FN.store(0, Ordering::Release);
    GET_ATTACH_FN.store(0, Ordering::Release);
    DETACH_LOGGED.store(false, Ordering::Relaxed);
    set_player_feet(Foot::default(), Foot::default());
    reset_state();
    FLUSH_UNTIL_MS.store(0, Ordering::Release);
    CACHES.clear();
}

fn reset_state() {
    let mut state = state();
    state.clear();
    publish(&state);
}

/// Returns the detour handle.
pub fn install(host: Host) -> Option<u64> {
    let _ = HOST.set(host);
    {
        let mut logs = logs();
        logs.queue.clear();
        logs.seen.clear();
        HAS_LOGS.store(false, Ordering::Release);
    }
    CACHES.clear();
    reset_state();
    FLUSH_UNTIL_MS.store(0, Ordering::Release);
    STOPPED.store(false, Ordering::Relaxed);
    ATTACH_FN.store(0, Ordering::Release);
    GET_ATTACH_FN.store(0, Ordering::Release);
    DETACH_LOGGED.store(false, Ordering::Relaxed);
    let target = host.title_base() + UPDATE_RVA;
    if !supported_build(host) || !host.memory().is_readable(target, UPDATE_BYTES.len()) {
        host.log(LogLevel::Warn, "ptfx_brass: unsupported title build, not hooked");
        return None;
    }
    let attach = host.title_base() + ATTACH_RVA;
    let get_attach = host.title_base() + GET_ATTACH_ENTITY_RVA;
    let mut probe = [0u8; ATTACH_BYTES.len()];
    let mut get_probe = [0u8; GET_ATTACH_ENTITY_BYTES.len()];
    if host.memory().read(attach, &mut probe)
        && probe == ATTACH_BYTES
        && host.memory().read(get_attach, &mut get_probe)
        && get_probe == GET_ATTACH_ENTITY_BYTES
    {
        ATTACH_FN.store(attach, Ordering::Release);
        GET_ATTACH_FN.store(get_attach, Ordering::Release);
    } else {
        host.log(LogLevel::Warn, "ptfx_brass: ptfxAttach mismatch, casings stay attached to weapons");
    }
    let desc = DetourDesc {
        size: DetourDesc::SIZE_V1_6,
        flags: 0,
        target,
        expected: UPDATE_BYTES.as_ptr(),
        expected_len: UPDATE_BYTES.len(),
        detour: update_detour as *const () as usize,
        out_original: ORIGINAL.as_ptr(),
    };
    let api = &host.raw().detours;
    let mut handle = 0;
    // SAFETY: the host verifies `expected`; the detour matches the Win64 target; `ORIGINAL` is static.
    let code = unsafe { (api.install)(api.ctx, &raw const desc, &raw mut handle) };
    if code != HOOK_OK {
        host.log(LogLevel::Warn, &format!("ptfx_brass: detour refused (code {code})"));
        return None;
    }
    host.log(LogLevel::Info, "ptfx_brass: hooked ptxEmitterInst::UpdatePoints (+0x04F3D510)");
    Some(handle)
}

pub fn remove(host: Host, handle: u64) {
    let api = &host.raw().detours;
    // SAFETY: `handle` came from `install`.
    unsafe { (api.remove)(api.ctx, handle) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Zeroed, 16-byte aligned stand-in for a title struct. Leaked so pointers stay valid.
    #[repr(C, align(16))]
    struct Block([u8; 0x300]);

    fn block() -> usize {
        Box::leak(Box::new(Block([0; 0x300]))).0.as_mut_ptr() as usize
    }

    fn put<T>(addr: usize, value: T) {
        // SAFETY: tests only write inside their own blocks.
        unsafe { std::ptr::write_unaligned(addr as *mut T, value) };
    }

    /// Reads and writes the test blocks directly; counts both.
    #[derive(Default)]
    struct Fake {
        writes: std::cell::Cell<usize>,
        reads: std::cell::Cell<usize>,
        /// Reads past this address fail; `0` is no limit.
        end: usize,
    }

    impl TitleMemory for Fake {
        fn read(&self, addr: usize, out: &mut [u8]) -> bool {
            self.reads.set(self.reads.get() + 1);
            if self.end != 0 && addr + out.len() > self.end {
                return false;
            }
            // SAFETY: tests only build pointers into their own blocks.
            unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
            true
        }

        fn write(&self, addr: usize, data: &[u8]) -> bool {
            self.writes.set(self.writes.get() + 1);
            // SAFETY: as above.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) };
            true
        }
    }

    fn mem() -> Mem<Fake> {
        Mem(Fake::default())
    }

    fn cstr(text: &str) -> usize {
        let at = block();
        for (i, b) in text.bytes().enumerate() {
            put(at + i, b);
        }
        at
    }

    fn rule_named(name: &str) -> usize {
        let rule = block();
        put(rule + RULE_NAME, cstr(name));
        rule
    }

    #[test]
    fn names_are_one_read_and_stop_at_the_page_end() {
        let (m, at) = (mem(), cstr("abc"));
        assert_eq!((m.name(at).unwrap().as_str(), m.0.reads.get()), ("abc", 1));
        assert!(m.name(cstr("a\nb")).is_none());
        assert!(m.name(cstr(&"x".repeat(MAX_NAME))).is_none());

        #[repr(C, align(4096))]
        struct Page([u8; 4096]);
        let base = Box::leak(Box::new(Page([0; 4096]))).0.as_mut_ptr() as usize;
        let tail = base + 4096 - 4;
        put(tail, *b"end\0");
        let guarded = Mem(Fake { end: base + 4096, ..Fake::default() });
        assert_eq!(guarded.name(tail).unwrap().as_str(), "end");
        put(tail, *b"full");
        assert!(guarded.name(tail).is_none());
    }

    #[test]
    fn matches_shell_names_only() {
        for name in [
            "weap_eject_pistol_9_shell",
            "WEAP_EJECT_rifle_556_SHELL",
            "weap_eject_shotgun_12g_hull",
            "weap_eject_pistol_9_brass",
            "weap_eject_rifle_casing",
            "weap_eject_rifle_cartridge",
        ] {
            assert!(is_shell_emitter_name(name), "{name}");
        }
        for name in [
            "weap_eject_pistol_smoke",
            "weap_eject_shell_smoke",
            "weap_eject_shell_sparks",
            "weap_eject_shell_muz",
            "weap_eject_rifle_gas",
            "weap_eject_pistol_9",
            "amb_beach_shell",
            "x_shell",
            "weap",
            "",
        ] {
            assert!(!is_shell_emitter_name(name), "{name}");
        }
    }

    #[test]
    fn target_inv_life_covers_the_rest_of_the_lifetime() {
        assert!((compute_target_inv_life(180.0) - 0.20 / 176.6).abs() < 1e-7);
        assert!((compute_target_inv_life(180.0) - 0.00113).abs() < 1e-5);
        assert!((compute_target_inv_life(10.0) - 0.20 / 6.6).abs() < 1e-6);
        assert_eq!(compute_target_inv_life(1.0), compute_target_inv_life(10.0));
        assert_eq!(compute_target_inv_life(9999.0), compute_target_inv_life(600.0));
    }

    /// Globals, emitter and pool; returns the fake title base, the emitter and the first item.
    fn point_list(buf: usize, start: usize, counts: [i32; 2]) -> (usize, usize, usize) {
        let (globals, emitter) = (block(), Box::leak(Box::new([0u64; 128])).as_mut_ptr() as usize);
        let pool = Box::leak(vec![0u64; 16 * POINT_STRIDE / 8].into_boxed_slice()).as_mut_ptr() as usize;
        let base = globals - POOLS_RVA;
        put(base + BUF_INDEX_RVA, buf as i32);
        put(base + POOLS_RVA + 8 + 8 * buf, pool);
        let list = emitter + EMITTER_LIST + 4 * buf;
        put(list, start as i32);
        put(list + 8, counts[0]);
        put(list + 16, counts[1]);
        (base, emitter, pool + start * POINT_STRIDE)
    }

    const DT: f32 = 1.0 / 60.0;
    const FLOOR: f32 = 5.0;
    const POS: [f32; 3] = [10.1, 20.05, FLOOR];
    /// Three half angles and a `w` of 1.
    const ROT: u64 = 0x3C00_3800_4000_3C00;
    const NO_FEET: [Foot; 2] = [Foot { pos: [0.0; 3], dir: [0.0; 2], speed: 0.0, active: false }; 2];

    /// A moving left boot at ankle height over the floor; the right one is away.
    fn left_boot(speed: f32) -> [Foot; 2] {
        [Foot { pos: [10.0, 20.0, 5.1], dir: [1.0, 0.0], speed, active: true }, Foot::default()]
    }

    fn resting(item: usize, ratio: f32, pos: [f32; 3], rot: u64) {
        put(item + POINT_LIFE_RATIO, ratio);
        put(item + POINT_INV_LIFE, 0.001f32);
        put(item + POINT_PREV_POS, pos);
        put(item + POINT_POS, pos);
        put(item + POINT_VEL, 0u64);
        put(item + POINT_ROT, rot);
    }

    fn update(m: &Mem<Fake>, state: &mut State, items: usize, count: usize, feet: [Foot; 2], step: f32) -> Vec<Pin> {
        let mut pins = Vec::new();
        m.update_points(items, count, &Pass { target: 0.001, emitter: 0x1000, feet, step, now_ms: 0 }, state, &mut pins);
        pins
    }

    fn shell(state: &State, idx: u16) -> SettledShell {
        state.table[state.find(0x1000, idx).expect("tracked")].unwrap()
    }

    /// One casing that has come to rest in the table.
    fn settled() -> (Mem<Fake>, Box<State>, usize) {
        let (_, _, item) = point_list(0, 0, [1, 0]);
        let (m, mut state) = (mem(), Box::new(State::new()));
        resting(item, 0.85, POS, ROT);
        update(&m, &mut state, item, 1, NO_FEET, DT);
        assert_eq!(state.count, 1);
        (m, state, item)
    }

    #[test]
    fn only_settled_points_are_slowed() {
        let target = compute_target_inv_life(180.0);
        // (life ratio, inv life, expected inv life)
        let cases = [
            (0.0, 0.235, 0.235),
            (0.799, 0.235, 0.235),
            (0.80, 0.235, target),
            (0.985, 0.235, target),
            (0.85, target * 1.04, target * 1.04),
            (0.99, 0.235, 0.235),
            (f32::NAN, 0.235, 0.235),
            (0.8, f32::INFINITY, f32::INFINITY),
        ];
        for buf in [0, 1] {
            let (base, emitter, items) = point_list(buf, 2, [5, 3]);
            for (i, &(ratio, inv, _)) in cases.iter().enumerate() {
                let item = items + i * POINT_STRIDE;
                put(item + POINT_LIFE_RATIO, ratio);
                put(item + POINT_INV_LIFE, inv);
                put(item + POINT_VEL, 0x3C00u64 << 48);
            }
            let m = mem();
            assert_eq!(m.points(base, emitter), Some((items, cases.len())));
            let mut pins = Vec::new();
            let pass = Pass { target, emitter, feet: NO_FEET, step: DT, now_ms: 0 };
            m.update_points(items, cases.len(), &pass, &mut State::new(), &mut pins);
            for (i, &(ratio, _, expected)) in cases.iter().enumerate() {
                let got = m.get::<f32>(items + i * POINT_STRIDE + POINT_INV_LIFE);
                assert_eq!(got, Some(expected), "point {i} at {ratio}");
            }
            assert_eq!((m.0.writes.get(), pins.len()), (2, 0), "moving points are only slowed");
        }
    }

    #[test]
    fn a_falling_casing_is_not_tracked_or_kicked() {
        // (speed, previous z): fast, falling slowly, rising slowly, unreadable height.
        for (speed, prev_z) in [(1.2f32, FLOOR), (0.02, 5.03), (0.02, 4.97), (0.02, f32::NAN)] {
            let (_, _, item) = point_list(0, 0, [1, 0]);
            resting(item, 0.85, POS, ROT);
            put(item + POINT_PREV_Z, prev_z);
            put(item + POINT_VEL, u64::from(f32_to_f16(speed)) << 48 | 0x3C00);
            let (m, mut state) = (mem(), State::new());
            let pins = update(&m, &mut state, item, 1, left_boot(3.0), DT);
            assert_eq!((state.count, pins.len(), m.0.writes.get()), (0, 0, 0), "{speed} {prev_z}");
        }
    }

    #[test]
    fn a_kicked_casing_never_floats_and_stops_dead() {
        // (boot speed, travel range, frame time)
        for (speed, travel, dt) in [
            (1.5f32, 0.06..0.25, DT),
            (6.0, 0.15..0.55, DT),
            (1.5, 0.04..0.30, 1.0 / 30.0),
            (6.0, 0.15..0.60, 1.0 / 30.0),
        ] {
            // Different emitters and indices hash differently.
            for seed in 0..500 {
                let mut c = SettledShell {
                    emitter: 0x1000 + seed * 0x390,
                    idx: (seed % 7) as u16,
                    pos: POS,
                    floor_z: FLOOR,
                    vel: [0.0; 3],
                    rot: [0.0; 3],
                    rot_w: 0,
                    spin: [0.0; 3],
                    moving: false,
                    cooldown: 0.0,
                    seen: 0,
                    seen_ms: 0,
                };
                assert!(c.kick(left_boot(speed)[0]));
                let (frames, mut top) = ((0.6 / dt).round() as usize, 0.0f32);
                for _ in 0..frames {
                    if c.moving {
                        c.integrate(dt);
                    }
                    assert!(c.pos[2] >= FLOOR);
                    top = top.max(c.pos[2] - FLOOR);
                }
                let gone = (c.pos[0] - POS[0]).hypot(c.pos[1] - POS[1]);
                assert!(top < 0.06, "hop {top} at {speed}");
                assert!(travel.contains(&gone), "travel {gone} at {speed}, dt {dt}");
                assert!(!c.moving, "still moving at {speed}, dt {dt}");
                assert_eq!((c.vel, c.pos[2]), ([0.0; 3], FLOOR));
            }
        }
    }

    #[test]
    fn a_kick_moves_the_particle_and_then_holds_it() {
        let (m, mut state, item) = settled();
        update(&m, &mut state, item, 1, left_boot(3.0), DT);
        assert!(shell(&state, 0).moving);
        for _ in 0..36 {
            update(&m, &mut state, item, 1, NO_FEET, DT);
        }
        let c = shell(&state, 0);
        assert!(!c.moving && c.pos[0] > POS[0]);
        let rot = pack_rot(c.rot, c.rot_w);
        assert_ne!(rot, ROT, "it tumbled");
        for _ in 0..30 {
            update(&m, &mut state, item, 1, NO_FEET, DT);
            assert_eq!(m.get::<u64>(item + POINT_ROT), Some(rot));
            assert_eq!(m.get::<[f32; 3]>(item + POINT_POS), Some(c.pos));
            assert_eq!(m.get::<[f32; 3]>(item + POINT_PREV_POS), Some(c.pos));
        }
    }

    #[test]
    fn a_resting_casing_never_spins_or_drifts() {
        let (m, mut state, item) = settled();
        for _ in 0..10 {
            // The title turns and moves it between updates, and again inside the update.
            put(item + POINT_ROT, 99u64);
            put(item + POINT_VEL, 7u64);
            put(item + POINT_POS, [POS[0], POS[1], FLOOR + 0.1]);
            let pins = update(&m, &mut state, item, 1, NO_FEET, DT);
            for _ in 0..2 {
                assert_eq!(m.get::<u64>(item + POINT_ROT), Some(ROT));
                assert_eq!(m.get::<u64>(item + POINT_VEL), Some(0));
                assert_eq!(m.get::<[f32; 3]>(item + POINT_POS), Some(POS));
                put(item + POINT_ROT, 98u64);
                m.repin(&pins);
            }
        }
    }

    #[test]
    fn a_reused_index_is_evicted_and_left_alone() {
        for ratio in [0.10f32, 0.995] {
            let (m, mut state, item) = settled();
            let pins = update(&m, &mut state, item, 1, NO_FEET, DT);
            resting(item, ratio, [10.2, 20.0, 6.0], 42);
            let writes = m.0.writes.get();
            m.repin(&pins);
            update(&m, &mut state, item, 1, left_boot(3.0), DT);
            assert_eq!((state.count, state.kick_count, m.0.writes.get()), (0, 0, writes), "{ratio}");
        }
        // A settled-age particle far away is not dragged to the old entry.
        let (m, mut state, item) = settled();
        resting(item, 0.85, [30.0, 20.0, FLOOR], 42);
        update(&m, &mut state, item, 1, NO_FEET, DT);
        assert_eq!(shell(&state, 0).pos, [30.0, 20.0, FLOOR]);
        assert_eq!((state.count, m.get::<u64>(item + POINT_ROT)), (1, Some(42)));
    }

    /// Held by every test that touches `STATE` or its mirrors.
    static GLOBALS: Mutex<()> = Mutex::new(());

    fn globals() -> MutexGuard<'static, ()> {
        GLOBALS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Puts one settled casing, last seen at `seen_ms`, and one kick into the global state.
    fn seed_globals(seen_ms: u64) {
        let (_, local, _) = settled();
        let mut state = super::state();
        state.clear();
        state.insert(SettledShell { seen_ms, ..shell(&local, 0) });
        state.push_kick(KickEvent { pos: POS, speed: 1.0 });
        publish(&state);
    }

    /// Restores the default settings and ends any flush, also when the test panics.
    struct Defaults;

    impl Drop for Defaults {
        fn drop(&mut self) {
            SETTINGS.enabled.set(true);
            SETTINGS.persistent_brass.set(true);
            SETTINGS.casing_lifetime_sec.set(180.0);
            FLUSH_UNTIL_MS.store(0, Ordering::Release);
        }
    }

    fn apply(m: &Mem<Fake>, state: &mut State, item: usize) -> (bool, usize) {
        let mut pins = Vec::new();
        let departed = m.apply(item, 1, 0x1000, DT, state, &mut pins);
        (departed, pins.len())
    }

    fn inv_life(m: &Mem<Fake>, item: usize) -> f32 {
        m.get::<f32>(item + POINT_INV_LIFE).unwrap()
    }

    /// One casing settled and slowed to the default lifetime.
    fn slowed() -> (Mem<Fake>, Box<State>, usize) {
        let (_, _, item) = point_list(0, 0, [1, 0]);
        let (m, mut state) = (mem(), Box::new(State::new()));
        resting(item, 0.85, POS, ROT);
        put(item + POINT_INV_LIFE, 0.235f32);
        apply(&m, &mut state, item);
        assert_eq!((state.count, inv_life(&m, item)), (1, compute_target_inv_life(180.0)));
        (m, state, item)
    }

    #[test]
    fn clear_flushes_settled_visual_brass() {
        let (_globals, _defaults) = (globals(), Defaults);
        drop(Defaults);
        let (m, mut state, item) = slowed();
        clear_settled();
        assert_eq!(apply(&m, &mut state, item), (false, 0));
        assert_eq!((state.count, inv_life(&m, item)), (0, FLUSH_INV_LIFE));
    }

    #[test]
    fn disabling_flushes_settled_visual_brass() {
        let (_globals, _defaults) = (globals(), Defaults);
        for flag in [&SETTINGS.enabled, &SETTINGS.persistent_brass] {
            drop(Defaults);
            let (m, mut state, item) = slowed();
            flag.set(false);
            assert_eq!(apply(&m, &mut state, item), (false, 0));
            assert_eq!((state.count, inv_life(&m, item)), (0, FLUSH_INV_LIFE));
        }
    }

    #[test]
    fn a_slowed_straggler_past_the_dying_ratio_is_flushed() {
        let (_globals, _defaults) = (globals(), Defaults);
        drop(Defaults);
        let (m, mut state, item) = slowed();
        put(item + POINT_LIFE_RATIO, 0.995f32);
        clear_settled();
        apply(&m, &mut state, item);
        assert_eq!(inv_life(&m, item), 2.0);
    }

    #[test]
    fn passive_disable_leaves_vanilla_rate_casings_alone() {
        let (_globals, _defaults) = (globals(), Defaults);
        drop(Defaults);
        SETTINGS.persistent_brass.set(false);
        forget_settled();
        for (ratio, inv, expected) in
            [(0.85, 0.235f32, 0.235), (0.995, 0.235, 0.235), (0.85, 0.001, FLUSH_INV_LIFE), (0.995, 0.001, FLUSH_INV_LIFE)]
        {
            let (_, _, item) = point_list(0, 0, [1, 0]);
            let (m, mut state) = (mem(), State::new());
            resting(item, ratio, POS, ROT);
            put(item + POINT_INV_LIFE, inv);
            assert_eq!(apply(&m, &mut state, item), (false, 0));
            assert_eq!(inv_life(&m, item), expected, "{ratio} {inv}");
        }
    }

    #[test]
    fn lowering_lifetime_speeds_up_settled_brass() {
        let (_globals, _defaults) = (globals(), Defaults);
        drop(Defaults);
        let (m, mut state, item) = slowed();
        SETTINGS.casing_lifetime_sec.set(10.0);
        apply(&m, &mut state, item);
        assert_eq!((state.count, inv_life(&m, item)), (1, compute_target_inv_life(10.0)));
    }

    #[test]
    fn a_sweep_drops_stale_entries_and_clears_has_settled() {
        let _globals = globals();
        LAST_SWEEP_MS.store(0, Ordering::Relaxed);
        seed_globals(10_000);
        sweep(11_500);
        assert!(has_settled(), "exactly the limit is not stale");
        sweep(12_000);
        assert!(has_settled(), "swept too recently");
        sweep(13_000);
        assert!(!has_settled());
        assert_eq!(super::state().count, 0);
        clear_kicks();
    }

    #[test]
    fn clearing_kicks_keeps_casings_and_clearing_settled_drops_both() {
        let _globals = globals();
        seed_globals(0);
        clear_kicks();
        assert!(has_settled() && !HAS_KICKS.load(Ordering::Acquire));
        let left = {
            let state = super::state();
            (state.count, state.kick_count)
        };
        assert_eq!(left, (1, 0));
        seed_globals(0);
        clear_settled();
        assert!(!has_settled() && !HAS_KICKS.load(Ordering::Acquire));
        let left = {
            let state = super::state();
            (state.count, state.kick_count)
        };
        assert_eq!(left, (0, 0));
    }

    #[test]
    fn an_empty_list_evicts_only_its_emitter() {
        let (m, mut state, item) = settled();
        let other = SettledShell { emitter: 0x2000, ..shell(&state, 0) };
        state.insert(other);
        update(&m, &mut state, item, 0, NO_FEET, DT);
        assert!(state.find(0x1000, 0).is_none() && state.find(0x2000, 0).is_some());
        assert_eq!(state.count, 1);
    }

    #[test]
    fn a_kick_emits_one_event_at_the_casing() {
        let _globals = globals();
        let (m, mut state, item) = settled();
        for feet in [left_boot(0.1), NO_FEET] {
            update(&m, &mut state, item, 1, feet, DT);
        }
        assert_eq!(state.kick_count, 0, "a planted boot kicks nothing");
        let [left, right] = left_boot(3.0);
        update(&m, &mut state, item, 1, [right, left], DT);
        update(&m, &mut state, item, 1, [right, left], DT);
        publish(&state);
        assert!(state.kick_count == 1 && has_settled(), "moving casings are not kicked again");
        // Through the public drain.
        state.drain_kicks(&mut Vec::new());
        let event = KickEvent { pos: POS, speed: 3.0 };
        super::state().push_kick(event);
        publish(&super::state());
        let mut out = vec![KickEvent { pos: [0.0; 3], speed: 0.0 }];
        take_kick_events(&mut out);
        assert_eq!(out, [event]);
        take_kick_events(&mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn a_kick_reports_where_the_casing_lay() {
        let (m, mut state, item) = settled();
        update(&m, &mut state, item, 1, left_boot(3.0), DT);
        let mut out = Vec::new();
        state.drain_kicks(&mut out);
        assert_eq!(out, [KickEvent { pos: POS, speed: 3.0 }]);
    }

    #[test]
    fn a_full_table_replaces_the_stalest_entry_and_kicks_are_capped() {
        let (_, mut state, _) = settled();
        let base = shell(&state, 0);
        for i in 1..=2000usize {
            state.insert(SettledShell { emitter: i << 4, seen: i as u64 + 1, ..base });
            assert!(state.find(i << 4, 0).is_some());
        }
        assert_eq!(state.count, state.table.iter().flatten().count());
        (0..20).for_each(|_| state.push_kick(KickEvent { pos: POS, speed: 1.0 }));
        assert_eq!(state.kick_count, MAX_KICK_EVENTS);
    }

    #[test]
    fn detaches_only_an_attached_effect_whose_casing_left_the_gun() {
        let weapon = 0u8;
        let (attached, detached) = (&raw const weapon, std::ptr::null::<u8>());
        // (life ratio, attach entity, detaches)
        for (ratio, entity, expected) in [
            (0.25, attached, true),
            (0.90, attached, true),
            (0.249, attached, false),
            (f32::NAN, attached, false),
            (0.50, detached, false),
        ] {
            let (_, _, item) = point_list(0, 0, [1, 0]);
            resting(item, ratio, POS, ROT);
            let pass = Pass { target: 0.001, emitter: 0x1000, feet: NO_FEET, step: DT, now_ms: 0 };
            let departed = mem().update_points(item, 1, &pass, &mut State::new(), &mut Vec::new());
            let mut calls = 0;
            let did = departed && detach_if_attached(|| entity, || calls += 1);
            assert_eq!((did, calls), (expected, usize::from(expected)), "{ratio} {entity:?}");
        }
    }

    #[test]
    fn rotations_round_trip() {
        let (rot, w) = unpack_rot(ROT);
        assert_eq!((rot, pack_rot(rot, w)), ([1.0, 2.0, 0.5], ROT));
    }

    #[test]
    fn converts_to_half_floats() {
        for (v, h) in [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-1.0, 0xBC00),
            (0.5, 0x3800),
            (2.0, 0x4000),
            (65504.0, 0x7BFF),
            (1e9, 0x7BFF),
            (f32::NEG_INFINITY, 0xFBFF),
            (f32::NAN, 0x0000),
            (2.0_f32.powi(-14), 0x0400),
            (2.0_f32.powi(-24), 0x0001),
            (2.0_f32.powi(-26), 0x0000),
            (1.0 + 3.0 * 2.0_f32.powi(-11), 0x3C02),
        ] {
            assert_eq!(f32_to_f16(v), h, "{v}");
        }
    }

    #[test]
    fn half_floats_round_trip() {
        for v in [0.0f32, -0.0, 0.5, 1.0, -1.0, 2.0, 65504.0, 2.0_f32.powi(-14), 2.0_f32.powi(-24)] {
            assert_eq!(f16_to_f32(f32_to_f16(v)).to_bits(), v.to_bits(), "{v}");
        }
        // 0.1 is not exact in a half.
        assert!((f16_to_f32(f32_to_f16(0.1)) - 0.1).abs() < 1e-4);
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0_f32.powi(-24));
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn implausible_point_lists_are_rejected() {
        for counts in [[256, 1], [-3, 1], [i32::MAX, 1]] {
            let (base, emitter, _) = point_list(0, 0, counts);
            assert_eq!(mem().points(base, emitter), None, "{counts:?}");
        }
        let (base, emitter, _) = point_list(0, 0, [0, 0]);
        put(emitter + EMITTER_LIST, -1i32);
        assert!(mem().points(base, emitter).is_some_and(|(_, count)| count == 0));
        let (base, emitter, _) = point_list(0, 0, [1, 0]);
        put(emitter + EMITTER_LIST, -1i32);
        assert_eq!(mem().points(base, emitter), None);
        put(emitter + EMITTER_LIST, 0i32);
        put(base + BUF_INDEX_RVA, 2i32);
        assert_eq!(mem().points(base, emitter), None);
        put(base + BUF_INDEX_RVA, 1i32);
        // Buffer 1 has no pool here.
        assert_eq!(mem().points(base, emitter), None);
    }

    #[test]
    fn shell_and_other_rules_are_read_once() {
        let (caches, m) = (Caches::new(), mem());
        let (shell, smoke) = (rule_named("weap_eject_x_shell"), rule_named("weap_eject_x_smoke"));
        let mut names = Vec::new();
        assert!(is_shell_rule(&caches, &m, shell, |n| names.push(n.to_owned())));
        assert!(!is_shell_rule(&caches, &m, smoke, |_| panic!("smoke reported")));
        assert_eq!(names, ["weap_eject_x_shell"]);
        let reads = m.0.reads.get();
        assert!(is_shell_rule(&caches, &m, shell, |_| panic!("reported twice")));
        assert!(!is_shell_rule(&caches, &m, smoke, |_| panic!("smoke reported")));
        assert_eq!(m.0.reads.get(), reads);
        caches.clear();
        assert!(is_shell_rule(&caches, &m, shell, |_| {}));
        assert!(m.0.reads.get() > reads);
    }
}
