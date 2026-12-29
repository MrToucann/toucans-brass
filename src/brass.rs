//! Casing bookkeeping: FIFO/lifetime/distance ring, ballistic clink schedule, revolver chambers.
//! Pure logic; the runtime performs the native calls.

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

use crate::audio::CasingKind;
use crate::materials::MaterialTone;
use crate::natives::Entity;
use crate::weapons::WeaponClass;

pub const PRUNE_M: f32 = 60.0;
const CHAMBERS: u8 = 6;
const MAX_BOUNCES: usize = 256;

pub struct Casing {
    pub pos: [f32; 3],
    /// When it leaves the gun; may be slightly in the future for manual actions.
    pub born: f64,
    pub prop: Option<Entity>,
    pub kind: CasingKind,
    pub surface: SurfaceType,
}

/// Casings younger than this are still in the air or bouncing.
const SCUFF_SETTLED_S: f64 = 0.6;
const SCUFF_REACH_M: f32 = 1.05;
const SCUFF_REACH_Z_M: f32 = 1.4;
const PILE_SETTLED_S: f64 = 0.45;
const PILE_REACH_M: f32 = 0.30;
const PILE_REACH_Z_M: f32 = 0.35;

fn horizontal_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

pub struct Bounce {
    pub due: f64,
    pub pos: [f32; 3],
    pub kind: CasingKind,
    pub surface: SurfaceType,
    pub gain: f32,
    /// Selects this casing's WAV (taken modulo the clip count); the bank steps past a repeat.
    pub variant_seed: usize,
    /// Playback pitch of this bounce before the runtime's tiny variation.
    pub base_pitch: f32,
    /// `pos` is an offset from the player, resolved when the bounce is played.
    pub follow_player: bool,
}

/// How one casing leaves the gun.
#[derive(Clone, Copy)]
pub struct Fall {
    /// Ejection port height above the ground, metres.
    pub height: f32,
    /// Dropped from the hand (revolver dump) rather than thrown upwards.
    pub dumped: bool,
    /// Unit direction the casing tumbles along the floor.
    pub dir: [f32; 2],
}

const GRAVITY: f32 = 9.81;
/// Impact speed of a casing dropped from a standing shooter, m/s.
const REFERENCE_IMPACT: f32 = 5.3;

/// `(seconds to the ground, impact speed)` for an upward speed `vz0` from `height` metres.
pub fn flight(vz0: f32, height: f32) -> (f32, f32) {
    let dz = if height.is_finite() { height.clamp(0.05, 12.0) } else { 1.0 };
    let v = (vz0 * vz0 + 2.0 * GRAVITY * dz).sqrt();
    ((vz0 + v) / GRAVITY, v)
}

/// Unit vector along the ejection, turned by up to 20 degrees either way.
pub fn tumble_dir(eject: [f32; 2], rng: &mut Rng) -> [f32; 2] {
    let (sin, cos) = rng.range(-20.0, 20.0).to_radians().sin_cos();
    let len = eject[0].hypot(eject[1]);
    let [x, y] = if len > 1e-4 { [eject[0] / len, eject[1] / len] } else { [1.0, 0.0] };
    [x * cos - y * sin, x * sin + y * cos]
}

struct Shape {
    bounces: (u32, u32),
    damp: f32,
    gap: f32,
    shrink: f32,
    jitter: (f32, f32),
    settle: bool,
}

fn shape(kind: CasingKind, surface: SurfaceType) -> Shape {
    use CasingKind::{LargeBrass as L, ShotgunHull as H, SmallBrass as P};
    use SurfaceType as S;
    let of = |lo, hi, damp, gap, shrink, jlo, jhi, settle| Shape {
        bounces: (lo, hi),
        damp,
        gap,
        shrink,
        jitter: (jlo, jhi),
        settle,
    };
    match (kind, surface) {
        (P, S::Metal) => of(3, 4, 0.58, 0.135, 0.68, 0.90, 1.10, true),
        (P, S::Concrete) => of(3, 4, 0.52, 0.125, 0.65, 0.90, 1.10, true),
        (P, S::Wood) => of(2, 3, 0.42, 0.105, 0.62, 0.88, 1.12, false),
        (P, S::DirtGravel) => of(1, 2, 0.40, 0.085, 0.70, 0.65, 1.35, false),
        (L, S::Metal) => of(3, 4, 0.60, 0.155, 0.70, 0.90, 1.10, true),
        (L, S::Concrete) => of(3, 4, 0.55, 0.145, 0.67, 0.90, 1.10, true),
        (L, S::Wood) => of(2, 3, 0.45, 0.120, 0.64, 0.88, 1.12, false),
        (L, S::DirtGravel) => of(1, 2, 0.42, 0.095, 0.72, 0.65, 1.35, false),
        (H, S::Metal) => of(2, 3, 0.46, 0.160, 0.66, 0.75, 1.30, false),
        (H, S::Concrete) => of(2, 3, 0.42, 0.150, 0.64, 0.75, 1.30, false),
        (H, S::Wood) => of(2, 2, 0.38, 0.130, 0.62, 0.75, 1.30, false),
        (H, S::DirtGravel) | (_, S::Soft | S::Water) => of(1, 1, 1.0, 0.0, 1.0, 1.0, 1.0, false),
        (P, S::Cabin) => of(1, 2, 0.42, 0.095, 0.65, 0.85, 1.15, false),
        (L, S::Cabin) => of(1, 2, 0.45, 0.110, 0.65, 0.85, 1.15, false),
        (H, S::Cabin) => of(1, 2, 0.36, 0.120, 0.62, 0.80, 1.25, false),
    }
}

fn surface_gain(surface: SurfaceType) -> f32 {
    use SurfaceType as S;
    match surface {
        S::Metal => 1.00,
        S::Concrete => 0.85,
        S::Cabin => 0.62,
        S::Wood => 0.58,
        S::Water => 0.42,
        S::DirtGravel => 0.36,
        S::Soft => 0.11,
    }
}

fn caliber_gain(kind: CasingKind) -> f32 {
    match kind {
        CasingKind::SmallBrass => 0.90,
        CasingKind::LargeBrass => 1.08,
        CasingKind::ShotgunHull => 0.82,
    }
}

const DENSITY_WINDOW_S: f64 = 0.15;
const BURST_WINDOW_S: f64 = 0.045;
const BURST_CAP: usize = 3;

/// Keeps rapid fire from piling clinks up.
#[derive(Default)]
pub struct ClinkLimiter(VecDeque<f64>);

impl ClinkLimiter {
    /// The volume scale for a clink at `now`, or `None` to drop it.
    pub fn admit(&mut self, now: f64) -> Option<f32> {
        while self.0.front().is_some_and(|&t| now - t >= DENSITY_WINDOW_S) {
            self.0.pop_front();
        }
        if self.0.iter().filter(|&&t| now - t < BURST_WINDOW_S).count() >= BURST_CAP {
            return None;
        }
        let scale = 1.0 / (1.0 + 0.22 * self.0.len() as f32).sqrt();
        self.0.push_back(now);
        Some(scale)
    }
}

pub struct Rng(u32);

impl Default for Rng {
    fn default() -> Self {
        Self(0x2545_F491)
    }
}

impl Rng {
    pub fn seeded(seed: u32) -> Self {
        let mut rng = Self(seed.max(1));
        for _ in 0..8 {
            rng.range(0.0, 1.0);
        }
        rng
    }

    pub fn unit(&mut self) -> f32 {
        self.range(0.0, 1.0)
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        lo + (hi - lo) * (self.0 as f32 / u32::MAX as f32)
    }
}

pub fn joaat(name: &str) -> u32 {
    let mut h = name.bytes().fold(0u32, |h, b| {
        let h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        let h = h.wrapping_add(h << 10);
        h ^ (h >> 6)
    });
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SurfaceType {
    Concrete,
    Metal,
    Wood,
    DirtGravel,
    Soft,
    Water,
    /// Inside a vehicle; chosen by the runtime, never by a ground material.
    Cabin,
}

impl SurfaceType {
    pub const ALL: [Self; 7] =
        [Self::Concrete, Self::Metal, Self::Wood, Self::DirtGravel, Self::Soft, Self::Water, Self::Cabin];

    /// Name used in custom WAV file names.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Concrete => "concrete",
            Self::Metal => "metal",
            Self::Wood => "wood",
            Self::DirtGravel => "dirt",
            Self::Soft => "soft",
            Self::Water => "water",
            Self::Cabin => "cabin",
        }
    }
}

const SUFFIXES: [&str; 6] = ["_small", "_deep", "_solid", "_hollow", "_wet", "_dry"];

const MATERIALS: [(SurfaceType, &str); 6] = [
    (
        SurfaceType::Concrete,
        "concrete concrete_pothole concrete_dusty asphalt tarmac tarmac_painted tarmac_pothole \
         rumble_strip pavement paving_slab breeze_block brick brick_pavement stone cobblestone tile \
         roof_tile ceramic marble granite rock rock_mossy sandstone sandstone_brittle plaster \
         plaster_brittle slate curb kerb sidewalk",
    ),
    (
        SurfaceType::Metal,
        "metal metal_solid metal_solid_medium metal_solid_large metal_hollow metal_hollow_medium \
         metal_hollow_large metal_grille metal_chainlink metal_chainlink_large metal_duct \
         metal_corrugated metal_corrugated_iron metal_railing metal_garage_door metal_manhole \
         car_metal car_glass car_glass_weak car_glass_medium car_glass_strong car_glass_opaque \
         aluminium grating fence_metal sheet_metal manhole",
    ),
    (
        SurfaceType::Wood,
        "wood wood_solid wood_solid_medium wood_solid_large wood_solid_polished wood_hollow \
         wood_hollow_medium wood_hollow_large wood_planks wood_chips woodchips wood_chipboard \
         wood_floor_dusty wood_old_creaky wood_high_density wood_lattice plywood deck dock_wood \
         timber bark tree_bark",
    ),
    (
        SurfaceType::DirtGravel,
        "dirt dirt_track gravel gravel_small gravel_large gravel_deep gravel_train_track pebbles \
         soil clay clay_hard rubble dry_earth mud_hard mud_pothole",
    ),
    (
        SurfaceType::Soft,
        "grass grass_short grass_long bushes twigs sand sand_dry sand_wet sand_loose sand_compact \
         sand_track sand_underwater sand_dry_deep sand_wet_deep mud mud_soft mud_deep mud_underwater \
         clay_soft carpet carpet_solid carpet_solid_dusty carpet_floorboard cloth snow snow_loose \
         snow_compact snow_deep leaves hay foliage marsh marsh_deep foam rubber",
    ),
    (SurfaceType::Water, "water puddle shallow_water swamp_water"),
];

/// Ground material hash to surface; unknown materials count as hard concrete.
pub fn surface_of(material: u32) -> SurfaceType {
    static TABLE: OnceLock<HashMap<u32, SurfaceType>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let names = || MATERIALS.iter().flat_map(|&(s, list)| list.split_whitespace().map(move |n| (s, n)));
        // Listed names win over derived size/wetness variants.
        let mut table: HashMap<u32, SurfaceType> = names().map(|(s, n)| (joaat(n), s)).collect();
        for (surface, name) in names() {
            for suffix in SUFFIXES {
                table.entry(joaat(&format!("{name}{suffix}"))).or_insert(surface);
            }
        }
        table
    });
    table.get(&material).copied().unwrap_or(SurfaceType::Concrete)
}

#[derive(Default)]
pub struct CasingPool {
    casings: VecDeque<Casing>,
    bounces: Vec<Bounce>,
    limiter: ClinkLimiter,
    /// Due bounces with their perceived gain; kept to reuse the allocation.
    scratch: Vec<(f32, Bounce)>,
    pub rng: Rng,
}

impl CasingPool {
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.casings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.casings.is_empty()
    }

    pub fn is_idle(&self) -> bool {
        self.bounces.is_empty()
    }

    /// Adds a casing; returns props evicted to stay within `max`.
    pub fn push(&mut self, casing: Casing, max: usize) -> Vec<Entity> {
        self.casings.push_back(casing);
        let excess = self.casings.len().saturating_sub(max);
        self.casings.drain(..excess).filter_map(|c| c.prop).collect()
    }

    /// Drops expired or far casings and returns their props.
    pub fn prune(&mut self, now: f64, lifetime: f64, player: [f32; 3], max: usize) -> Vec<Entity> {
        let mut gone = Vec::new();
        self.casings.retain(|c| {
            let far: f32 = (0..3).map(|i| (c.pos[i] - player[i]).powi(2)).sum();
            let keep = now - c.born < lifetime && far <= PRUNE_M * PRUNE_M;
            if !keep {
                gone.extend(c.prop);
            }
            keep
        });
        let excess = self.casings.len().saturating_sub(max);
        gone.extend(self.casings.drain(..excess).filter_map(|c| c.prop));
        gone
    }

    /// Drops queued clinks; the casings stay.
    pub fn clear_bounces(&mut self) {
        self.bounces.clear();
    }

    pub fn clear(&mut self) -> Vec<Entity> {
        self.clear_bounces();
        self.casings.drain(..).filter_map(|c| c.prop).collect()
    }

    /// Settled casings on a walkable surface under `ped_pos`: kicks the nearest one along
    /// `move_dir` and returns it (at its new position) with the number found.
    pub fn underfoot(
        &mut self,
        ped_pos: [f32; 3],
        move_dir: [f32; 2],
        now: f64,
    ) -> Option<(CasingKind, SurfaceType, [f32; 3], usize)> {
        use SurfaceType as S;
        let mut count = 0;
        let mut nearest: Option<(f32, &mut Casing)> = None;
        for c in &mut self.casings {
            let dist = horizontal_sq(c.pos, ped_pos);
            if now - c.born >= SCUFF_SETTLED_S
                && matches!(c.surface, S::Concrete | S::Metal | S::Wood | S::DirtGravel)
                && dist <= SCUFF_REACH_M * SCUFF_REACH_M
                && (c.pos[2] - ped_pos[2]).abs() <= SCUFF_REACH_Z_M
            {
                count += 1;
                if nearest.as_ref().is_none_or(|(best, _)| dist < *best) {
                    nearest = Some((dist, c));
                }
            }
        }
        let (_, c) = nearest?;
        let kick = self.rng.range(0.15, 0.32);
        c.pos[0] += move_dir[0] * kick;
        c.pos[1] += move_dir[1] * kick;
        Some((c.kind, c.surface, c.pos, count))
    }

    /// Kind and surface of the tracked casing closest to `pos`, within `SCUFF_REACH_M`.
    pub fn nearest(&self, pos: [f32; 3]) -> Option<(CasingKind, SurfaceType)> {
        self.casings
            .iter()
            .map(|c| (horizontal_sq(c.pos, pos), c))
            .filter(|(d, c)| *d <= SCUFF_REACH_M * SCUFF_REACH_M && (c.pos[2] - pos[2]).abs() <= SCUFF_REACH_Z_M)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, c)| (c.kind, c.surface))
    }

    /// Queues the sound of brass kicked by a boot: a cluster crunch, a rolling skitter or a light
    /// toe-brush. A lone casing is sometimes missed.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_scuff(
        &mut self,
        now: f64,
        pos: [f32; 3],
        kind: CasingKind,
        surface: SurfaceType,
        density: usize,
        speed: f32,
        move_dir: [f32; 2],
    ) {
        let crowd = 0.16 + 0.04 * (density.min(5) as f32 - 1.0);
        let gain = (crowd * (speed / 2.8).clamp(0.70, 1.30) * surface_gain(surface)).clamp(0.09, 0.34);
        if density == 1 && self.rng.unit() < 0.28 {
            return;
        }
        let variant_seed = self.rng.range(0.0, 65_536.0) as usize;
        let tap = Bounce { due: now, pos, kind, surface, gain, variant_seed, base_pitch: 1.0, follow_player: false };
        let along = |shift: f32| [pos[0] + move_dir[0] * shift, pos[1] + move_dir[1] * shift, pos[2]];
        let after = |delay: f32| now + f64::from(delay);
        if density >= 2 && self.rng.unit() < 0.45 {
            // Cluster crunch: brass on brass, then brass on the floor.
            let base_pitch = self.rng.range(1.08, 1.18);
            self.queue(Bounce { surface: SurfaceType::Metal, base_pitch, ..tap });
            let due = after(self.rng.range(0.018, 0.042));
            let pos = along(self.rng.range(0.08, 0.16));
            let base_pitch = self.rng.range(1.02, 1.14);
            self.queue(Bounce { due, pos, gain: 0.75 * gain, base_pitch, ..tap });
        } else if speed > 1.8 && surface != SurfaceType::DirtGravel && self.rng.unit() < 0.50 {
            // Rolling skitter.
            let pitch = self.rng.range(1.04, 1.12);
            let second = self.rng.range(0.035, 0.055);
            let third = self.rng.range(0.075, 0.115);
            let mut shift = 0.0;
            for (i, (delay, level)) in [(0.0, 0.90), (second, 0.50), (third, 0.24)].into_iter().enumerate() {
                let base_pitch = pitch * (1.0 + 0.03 * i as f32);
                self.queue(Bounce { due: after(delay), pos: along(shift), gain: level * gain, base_pitch, ..tap });
                shift += self.rng.range(0.07, 0.12);
            }
        } else {
            // Light toe-brush.
            let base_pitch = self.rng.range(1.02, 1.14);
            self.queue(Bounce { gain: 0.80 * gain, base_pitch, ..tap });
            if speed > 2.6 {
                let due = after(self.rng.range(0.075, 0.115));
                let pos = along(self.rng.range(0.10, 0.20));
                self.queue(Bounce { due, pos, gain: 0.40 * gain, base_pitch, ..tap });
            }
        }
    }

    /// Settled casings on a hard floor right where a new one is about to land.
    pub fn nearby_pile(&self, land: [f32; 3], now: f64) -> usize {
        use SurfaceType as S;
        self.casings
            .iter()
            .filter(|c| {
                now - c.born >= PILE_SETTLED_S
                    && matches!(c.surface, S::Concrete | S::Metal | S::Wood)
                    && horizontal_sq(c.pos, land) <= PILE_REACH_M * PILE_REACH_M
                    && (c.pos[2] - land[2]).abs() <= PILE_REACH_Z_M
            })
            .count()
    }

    /// Bounce train for one casing: ballistic flight, then caliber and surface shaped bounces
    /// that drift along `fall.dir`.
    /// With `follow_player`, `pos` is an offset from the player rather than a world position.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule(
        &mut self,
        now: f64,
        pos: [f32; 3],
        kind: CasingKind,
        surface: SurfaceType,
        tone: MaterialTone,
        fall: Fall,
        follow_player: bool,
    ) {
        let vz0 = match kind {
            _ if fall.dumped => 0.0,
            CasingKind::SmallBrass => self.rng.range(0.85, 1.35),
            CasingKind::LargeBrass => self.rng.range(1.05, 1.60),
            CasingKind::ShotgunHull => self.rng.range(0.75, 1.25),
        };
        let (t_fall, impact) = flight(vz0, fall.height);
        let shape = shape(kind, surface);
        let (lo, hi) = shape.bounces;
        let count = lo + (self.rng.range(0.0, (hi - lo + 1) as f32) as u32).min(hi - lo);
        let variant_seed = self.rng.range(0.0, 65_536.0) as usize;
        let (pitch_mul, gain_mul, damp_mul) = tone.modifiers();
        let base_pitch = self.rng.range(0.94, 1.06) * pitch_mul;
        let damp = (shape.damp * damp_mul).min(0.78);
        let first = gain_mul
            * surface_gain(surface)
            * caliber_gain(kind)
            * (impact / REFERENCE_IMPACT).sqrt().clamp(0.75, 1.25);
        // Landing on settled brass: the first hit rings off the pile, the rest hit the floor.
        let mut on_pile = false;
        if !follow_player && matches!(surface, SurfaceType::Concrete | SurfaceType::Metal | SurfaceType::Wood) {
            let pile = self.nearby_pile(pos, now);
            if pile >= 1 {
                let chance = (0.35 + 0.22 * (pile.min(4) as f32 - 1.0)).min(0.95);
                on_pile = self.rng.range(0.0, 1.0) < chance;
            }
        }
        let (mut due, mut gain, mut gap, mut pos) = (now + f64::from(t_fall), first, shape.gap, pos);
        let settle = u32::from(shape.settle);
        for i in 0..count + settle {
            let level = if i == count { 0.08 * first } else { gain };
            // The rim rings slightly brighter as the energy drops.
            let pitch = base_pitch * (1.0 + 0.025 * i as f32);
            let mut bounce =
                Bounce { due, pos, kind, surface, gain: level, variant_seed, base_pitch: pitch, follow_player };
            if i == 0 && on_pile {
                bounce.surface = SurfaceType::Metal;
                bounce.base_pitch = base_pitch * self.rng.range(1.08, 1.15);
                bounce.gain *= 0.92;
            }
            self.queue(bounce);
            // The settle tick follows the last bounce closely.
            due += f64::from(if i + 1 == count { 0.045 } else { gap * self.rng.range(shape.jitter.0, shape.jitter.1) });
            // Brass dropped from the hand stays near the feet.
            let drift = if fall.dumped { 0.2 } else { 1.0 };
            let step = drift * self.rng.range(0.14, 0.28) * 0.65_f32.powi(i as i32);
            pos[0] += fall.dir[0] * step;
            pos[1] += fall.dir[1] * step;
            gain *= damp;
            gap *= shape.shrink;
        }
    }

    fn take_due(&mut self, now: f64) -> impl Iterator<Item = Bounce> {
        // Most frames have nothing due, so do not start an extraction for them.
        let end = if self.bounces.iter().any(|b| b.due <= now) { self.bounces.len() } else { 0 };
        self.bounces.extract_if(..end, move |b| b.due <= now)
    }

    /// Queues a bounce; when full it replaces the weakest one, if that one is weaker.
    fn queue(&mut self, bounce: Bounce) {
        if self.bounces.len() < MAX_BOUNCES {
            self.bounces.push(bounce);
        } else if let Some(weakest) = self.bounces.iter_mut().min_by(|a, b| a.gain.total_cmp(&b.gain))
            && bounce.gain > weakest.gain
        {
            *weakest = bounce;
        }
    }

    /// Fills `out` with the due bounces that survive the density limit, loudest at `listener`
    /// first, each with its volume scale. Returned positions are all in world space.
    pub fn take_audible(&mut self, now: f64, listener: [f32; 3], player_pos: [f32; 3], out: &mut Vec<(Bounce, f32)>) {
        out.clear();
        let mut due = std::mem::take(&mut self.scratch);
        due.extend(self.take_due(now).map(|mut b| {
            if b.follow_player {
                b.pos = std::array::from_fn(|i| player_pos[i] + b.pos[i]);
                b.follow_player = false;
            }
            let dist = (0..3).map(|i| (b.pos[i] - listener[i]).powi(2)).sum::<f32>().sqrt();
            (b.gain * spatial_atten(dist, 2.0, 15.0), b)
        }));
        // Unstable: a stable sort allocates for long slices.
        due.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        out.extend(due.drain(..).filter_map(|(_, b)| self.limiter.admit(now).map(|scale| (b, scale))));
        self.scratch = due;
    }
}

/// PengVIn's quadratic distance rolloff: full up to `reference`, silent from `max`.
pub fn spatial_atten(dist: f32, reference: f32, max: f32) -> f32 {
    if dist <= reference {
        1.0
    } else if dist >= max {
        0.0
    } else {
        (1.0 - (dist - reference) / (max - reference)).powi(2)
    }
}

/// Spent chambers per revolver.
#[derive(Default)]
pub struct Cylinders(Vec<(u32, u8)>);

impl Cylinders {
    pub fn fired(&mut self, weapon: u32, shots: u8) {
        match self.0.iter_mut().find(|(w, _)| *w == weapon) {
            Some((_, spent)) => *spent = spent.saturating_add(shots).min(CHAMBERS),
            None => self.0.push((weapon, shots.min(CHAMBERS))),
        }
    }

    /// Empties the cylinder, returning how many casings fall out.
    pub fn dump(&mut self, weapon: u32) -> u8 {
        self.0.iter_mut().find(|(w, _)| *w == weapon).map_or(0, |(_, s)| std::mem::take(s))
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

pub fn ejects_per_shot(class: WeaponClass) -> bool {
    class != WeaponClass::Revolver
}

#[cfg(test)]
mod tests {
    use super::*;

    fn casing(id: u64, born: f64) -> Casing {
        let (kind, surface) = (CasingKind::SmallBrass, SurfaceType::Concrete);
        Casing { pos: [0.0; 3], born, prop: Some([id, 0]), kind, surface }
    }

    fn lying(p: &mut CasingPool, pos: [f32; 3], born: f64, surface: SurfaceType) {
        p.push(Casing { pos, born, prop: None, kind: CasingKind::LargeBrass, surface }, 1000);
    }

    #[test]
    fn underfoot_wants_settled_brass_on_a_walkable_floor() {
        use SurfaceType as S;
        let mut p = CasingPool::default();
        let ped = [0.0, 0.0, 1.0];
        lying(&mut p, [0.1, 0.0, 0.0], 9.5, S::Concrete); // still in the air
        for surface in [S::Soft, S::Water, S::Cabin] {
            lying(&mut p, [0.1, 0.0, 0.0], 0.0, surface);
        }
        lying(&mut p, [1.06, 0.0, 0.0], 0.0, S::Concrete); // out of reach
        lying(&mut p, [0.0, 0.0, -0.5], 0.0, S::Concrete); // a floor below
        assert_eq!(p.underfoot(ped, [0.0, 1.0], 10.0), None);

        lying(&mut p, [1.04, 0.0, 0.0], 0.0, S::Wood);
        lying(&mut p, [0.2, 0.0, 0.0], 0.0, S::Metal);
        let (kind, surface, pos, count) = p.underfoot(ped, [0.0, 1.0], 10.0).unwrap();
        assert_eq!((kind, surface, count), (CasingKind::LargeBrass, S::Metal, 2));
        assert!(pos[0] == 0.2 && (0.15..=0.32).contains(&pos[1]) && pos[2] == 0.0, "{pos:?}");
        assert_eq!(p.casings.back().unwrap().pos, pos, "the nudge is remembered");
    }

    #[test]
    fn scuffs_are_quiet_and_vary_between_four_modes() {
        use SurfaceType as S;
        let mut p = CasingPool::default();
        let mut scuff = |density, speed, surface| {
            p.bounces.clear();
            p.schedule_scuff(5.0, [0.0; 3], CasingKind::SmallBrass, surface, density, speed, [1.0, 0.0]);
            std::mem::take(&mut p.bounces)
        };
        let base = |density: usize, speed: f32, surface| {
            let crowd = 0.16 + 0.04 * (density.min(5) as f32 - 1.0);
            (crowd * (speed / 2.8).clamp(0.70, 1.30) * surface_gain(surface)).clamp(0.09, 0.34)
        };
        assert_eq!((base(1, 0.55, S::DirtGravel), base(5, 9.0, S::Metal)), (0.09, 0.34));
        // Indexed by mode: missed, crunch, skitter, brush.
        let mut seen = |density, speed, surface| {
            let mut counts = [0usize; 4];
            let g = base(density, speed, surface);
            for _ in 0..400 {
                let all = scuff(density, speed, surface);
                assert!(all.iter().all(|b| !b.follow_player && b.gain <= 0.34 && b.kind == CasingKind::SmallBrass));
                let Some(first) = all.first() else {
                    counts[0] += 1;
                    continue;
                };
                assert_eq!(first.due, 5.0);
                let level = |i: usize, k: f32| assert!((all[i].gain - k * g).abs() < 1e-6, "{i} {k}");
                if (first.gain - g).abs() < 1e-6 {
                    counts[1] += 1;
                    assert_eq!((all.len(), first.surface, all[1].surface), (2, S::Metal, surface));
                    assert!((1.08..=1.18).contains(&first.base_pitch));
                    assert!((0.0179..=0.0421).contains(&(all[1].due - 5.0)));
                    assert!((0.08..=0.16).contains(&all[1].pos[0]));
                    level(1, 0.75);
                } else if (first.gain - 0.90 * g).abs() < 1e-6 {
                    counts[2] += 1;
                    assert_eq!(all.len(), 3);
                    level(1, 0.50);
                    level(2, 0.24);
                    assert!((0.0349..=0.0551).contains(&(all[1].due - 5.0)));
                    assert!((0.0749..=0.1151).contains(&(all[2].due - 5.0)));
                    assert!((1.04..=1.12).contains(&first.base_pitch));
                    assert!(all[1].base_pitch > first.base_pitch && all[2].base_pitch > all[1].base_pitch);
                    assert!(all[1].pos[0] > 0.0 && all[2].pos[0] > all[1].pos[0]);
                } else {
                    counts[3] += 1;
                    level(0, 0.80);
                    assert!((1.02..=1.14).contains(&first.base_pitch));
                    assert_eq!(all.len(), if speed > 2.6 { 2 } else { 1 });
                    if speed > 2.6 {
                        level(1, 0.40);
                        assert!((0.0749..=0.1151).contains(&(all[1].due - 5.0)));
                    }
                }
            }
            counts
        };
        let [missed, crunch, skitter, brush] = seen(1, 3.0, S::Concrete);
        assert!((70..160).contains(&missed) && crunch == 0 && skitter > 0 && brush > 0, "{missed} {skitter} {brush}");
        let [missed, crunch, skitter, brush] = seen(3, 2.2, S::Metal);
        assert!(missed == 0 && crunch > 0 && skitter > 0 && brush > 0, "{crunch} {skitter} {brush}");
        assert_eq!(seen(3, 1.5, S::Wood)[2], 0, "too slow to skitter");
        assert_eq!(seen(3, 4.0, S::DirtGravel)[2], 0, "no skitter in gravel");
    }

    #[test]
    fn tones_shift_pitch_gain_and_decay() {
        use MaterialTone as T;
        let train = |tone| {
            let mut p = CasingPool::default();
            p.schedule(0.0, [0.0; 3], CasingKind::LargeBrass, SurfaceType::Metal, tone, STANDING, false);
            p.take_due(30.0).collect::<Vec<Bounce>>()
        };
        let plain = train(T::Standard);
        for tone in [T::SheetMetal, T::HardGlaze, T::CoarseAsphalt, T::HollowWood] {
            let (pitch, gain, damp) = tone.modifiers();
            let all = train(tone);
            assert_eq!(all.len(), plain.len());
            assert!((all[0].base_pitch / plain[0].base_pitch - pitch).abs() < 1e-5, "{tone:?}");
            assert!((all[0].gain / plain[0].gain - gain).abs() < 1e-5, "{tone:?}");
            assert!((all[1].gain / all[0].gain - (0.60 * damp).min(0.78)).abs() < 1e-5, "{tone:?}");
        }
    }

    #[test]
    fn brass_landing_on_a_pile_rings_once_as_metal() {
        use SurfaceType as S;
        let mut p = CasingPool::default();
        lying(&mut p, [0.0; 3], 9.8, S::Concrete); // not settled yet
        lying(&mut p, [0.31, 0.0, 0.0], 0.0, S::Concrete);
        lying(&mut p, [0.0, 0.0, 0.4], 0.0, S::Concrete);
        lying(&mut p, [0.0; 3], 0.0, S::DirtGravel);
        assert_eq!(p.nearby_pile([0.0; 3], 10.0), 0);
        for _ in 0..4 {
            lying(&mut p, [0.1, 0.0, 0.0], 0.0, S::Concrete);
        }
        assert_eq!(p.nearby_pile([0.0; 3], 10.0), 4);

        let mut hits = 0;
        for _ in 0..200 {
            p.schedule(10.0, [0.0; 3], CasingKind::SmallBrass, S::Concrete, PLAIN, STANDING, false);
            let all: Vec<Bounce> = p.take_due(40.0).collect();
            let base = all[1].base_pitch / 1.025;
            assert!(all[1..].iter().all(|b| b.surface == S::Concrete));
            if all[0].surface == S::Metal {
                hits += 1;
                let raise = all[0].base_pitch / base;
                assert!((1.079..=1.151).contains(&raise), "{raise}");
            } else {
                assert!((all[0].base_pitch - base).abs() < 1e-5);
            }
        }
        assert!((170..200).contains(&hits), "{hits}"); // chance caps at 95 %

        // Cabin-style following brass and soft floors never ring off a pile.
        for (surface, follow) in [(S::Concrete, true), (S::DirtGravel, false)] {
            for _ in 0..50 {
                p.schedule(10.0, [0.0; 3], CasingKind::SmallBrass, surface, PLAIN, STANDING, follow);
                assert!(p.take_due(40.0).all(|b| b.surface == surface));
            }
        }
    }

    #[test]
    fn fifo_eviction_and_clear() {
        let mut p = CasingPool::default();
        assert!(p.push(casing(1, 0.0), 2).is_empty());
        assert!(p.push(casing(2, 0.0), 2).is_empty());
        assert_eq!(p.push(casing(3, 0.0), 2), vec![[1, 0]]);
        assert_eq!(p.clear(), vec![[2, 0], [3, 0]]);
        assert_eq!(p.len(), 0);
    }

    #[test]
    fn prunes_by_age_distance_and_cap() {
        let mut p = CasingPool::default();
        p.push(casing(1, 0.0), 10);
        p.push(casing(2, 50.0), 10);
        assert_eq!(p.prune(10.0, 100.0, [0.0; 3], 10), Vec::<Entity>::new());
        assert_eq!(p.prune(100.0, 100.0, [0.0; 3], 10), vec![[1, 0]]);
        assert_eq!(p.prune(101.0, 100.0, [61.0, 0.0, 0.0], 10), vec![[2, 0]]);
        p.push(casing(3, 101.0), 10);
        assert_eq!(p.prune(101.0, 100.0, [0.0; 3], 0), vec![[3, 0]]);
    }

    const PLAIN: MaterialTone = MaterialTone::Standard;
    const STANDING: Fall =Fall { height: 1.4, dumped: false, dir: [1.0, 0.0] };

    fn train(p: &mut CasingPool, kind: CasingKind, surface: SurfaceType, fall: Fall) -> Vec<Bounce> {
        p.schedule(0.0, [0.0; 3], kind, surface, PLAIN, fall, false);
        p.take_due(30.0).collect()
    }

    #[test]
    fn cabin_bounces_are_short_and_damped() {
        use CasingKind::{LargeBrass, ShotgunHull, SmallBrass};
        for (kind, damp, gap) in [(SmallBrass, 0.42, 0.095), (LargeBrass, 0.45, 0.110), (ShotgunHull, 0.36, 0.120)] {
            let s = shape(kind, SurfaceType::Cabin);
            assert_eq!((s.bounces, s.damp, s.gap, s.settle), ((1, 2), damp, gap, false));
        }
        assert_eq!((surface_gain(SurfaceType::Cabin), SurfaceType::Cabin.slug()), (0.62, "cabin"));
    }

    #[test]
    fn bounce_counts_and_timing_per_surface() {
        use CasingKind::{LargeBrass, ShotgunHull, SmallBrass};
        use SurfaceType as S;
        let mut p = CasingPool::default();
        for kind in CasingKind::ALL {
            for surface in S::ALL {
                let shape = shape(kind, surface);
                let settle = u32::from(shape.settle);
                for _ in 0..50 {
                    let all = train(&mut p, kind, surface, STANDING);
                    let n = all.len() as u32;
                    assert!((shape.bounces.0 + settle..=shape.bounces.1 + settle).contains(&n), "{kind:?} {surface:?}");
                    for pair in all.windows(2) {
                        assert!(pair[1].due > pair[0].due && pair[1].gain < pair[0].gain);
                    }
                    assert!(all.iter().all(|b| b.surface == surface && b.kind == kind));
                    if shape.settle {
                        let [.., last, tick] = &all[..] else { panic!("short train") };
                        assert!((tick.due - last.due - 0.045).abs() < 1e-6);
                        assert!((tick.gain - 0.08 * all[0].gain).abs() < 1e-6);
                    }
                }
            }
        }
        assert!(p.is_idle());
        let mut mean = |kind| (0..200).map(|_| train(&mut p, kind, S::Concrete, STANDING).len()).sum::<usize>();
        assert!(mean(ShotgunHull) < mean(SmallBrass));
        let mut gain = |kind| train(&mut p, kind, S::Concrete, Fall { dumped: true, ..STANDING })[0].gain;
        assert!(gain(LargeBrass) > gain(SmallBrass) && gain(SmallBrass) > gain(ShotgunHull));
    }

    #[test]
    fn flight_time_follows_drop_height() {
        let times = [0.3, 0.85, 1.4, 5.0].map(|h| flight(1.1, h).0);
        assert!(times.windows(2).all(|w| w[0] < w[1]), "{times:?}");
        assert!((0.60..0.70).contains(&times[2]) && (1.05..1.20).contains(&times[3]), "{times:?}");
        let mut p = CasingPool::default();
        let dumped = Fall { height: 1.0, dumped: true, ..STANDING };
        let all = train(&mut p, CasingKind::SmallBrass, SurfaceType::Concrete, dumped);
        assert!((all[0].due - f64::from((2.0f32 / 9.81).sqrt())).abs() < 1e-6, "{}", all[0].due);
        // Higher drops land harder, within the clamp.
        let mut gain = |height| train(&mut p, CasingKind::SmallBrass, SurfaceType::Metal, Fall { height, ..dumped })[0].gain;
        assert!(gain(0.3) < gain(1.4) && gain(1.4) < gain(5.0));
        assert!((gain(12.0) - 0.9 * 1.25).abs() < 1e-6);
    }

    #[test]
    fn a_train_drifts_outward_with_one_voice() {
        let mut p = CasingPool::default();
        let dir = tumble_dir([3.0, 4.0], &mut p.rng);
        assert!((dir[0].hypot(dir[1]) - 1.0).abs() < 1e-5 && dir[0] * 0.6 + dir[1] * 0.8 > 0.93);
        let all = train(&mut p, CasingKind::SmallBrass, SurfaceType::Metal, Fall { dir, ..STANDING });
        assert_eq!(all[0].pos, [0.0; 3]);
        let along: Vec<f32> = all.iter().map(|b| b.pos[0] * dir[0] + b.pos[1] * dir[1]).collect();
        assert!(along.windows(2).all(|w| w[1] > w[0]) && along.last() < Some(&0.8), "{along:?}");
        assert!(all.iter().all(|b| b.variant_seed == all[0].variant_seed));
        for (i, b) in all.iter().enumerate() {
            assert!((b.base_pitch - all[0].base_pitch * (1.0 + 0.025 * i as f32)).abs() < 1e-6);
        }
        assert!((0.94..=1.06).contains(&all[0].base_pitch));
    }

    #[test]
    fn limiter_caps_bursts_and_keeps_the_loudest() {
        let mut p = CasingPool::default();
        for _ in 0..4 {
            p.schedule(0.0, [0.0; 3], CasingKind::SmallBrass, SurfaceType::Metal, PLAIN, STANDING, false);
        }
        let mut gains: Vec<f32> = p.bounces.iter().map(|b| b.gain).collect();
        gains.sort_by(|a, b| b.total_cmp(a));
        let mut heard = Vec::new();
        p.take_audible(30.0, [0.0; 3], [0.0; 3], &mut heard);
        assert_eq!(heard.iter().map(|(b, _)| b.gain).collect::<Vec<_>>(), gains[..3]);
        assert!(heard[0].1 == 1.0 && heard[1].1 < 1.0 && heard[2].1 < heard[1].1);

        let mut l = ClinkLimiter::default();
        assert!((0..3).all(|_| l.admit(1.0).is_some()));
        assert_eq!(l.admit(1.044), None);
        assert!(l.admit(1.046).is_some_and(|s| s < 0.8));
        assert_eq!(l.admit(2.0), Some(1.0));
    }

    fn bounce(gain: f32, x: f32) -> Bounce {
        let (kind, surface) = (CasingKind::SmallBrass, SurfaceType::Metal);
        let pos = [x, 0.0, 0.0];
        Bounce { due: 0.0, pos, kind, surface, gain, variant_seed: 0, base_pitch: 1.0, follow_player: false }
    }

    #[test]
    fn following_bounces_resolve_at_the_current_player_position() {
        let mut p = CasingPool::default();
        p.queue(Bounce { follow_player: true, ..bounce(1.0, 0.5) });
        p.queue(bounce(0.5, 3.0));
        let car = [100.0, 200.0, 10.0];
        let mut heard = Vec::new();
        p.take_audible(1.0, car, car, &mut heard);
        assert_eq!(heard.iter().map(|(b, _)| b.pos).collect::<Vec<_>>(), [[100.5, 200.0, 10.0], [3.0, 0.0, 0.0]]);
        assert!(heard.iter().all(|(b, _)| !b.follow_player));
    }

    #[test]
    fn a_full_queue_evicts_the_weakest() {
        let mut p = CasingPool::default();
        for i in 0..MAX_BOUNCES {
            p.queue(bounce(if i == 7 { 0.1 } else { 0.5 }, 0.0));
        }
        p.queue(bounce(0.1, 1.0));
        assert!(p.bounces.iter().all(|b| b.pos[0] == 0.0), "an equal gain does not replace");
        p.queue(bounce(0.9, 1.0));
        assert_eq!((p.bounces.len(), p.bounces[7].gain), (MAX_BOUNCES, 0.9));
    }

    #[test]
    fn near_casings_beat_louder_far_ones() {
        let mut p = CasingPool::default();
        for _ in 0..3 {
            p.queue(bounce(1.0, 14.0));
        }
        p.queue(bounce(0.2, 0.0));
        let mut heard = Vec::new();
        p.take_audible(1.0, [0.0; 3], [0.0; 3], &mut heard);
        assert_eq!((heard.len(), heard[0].0.gain), (3, 0.2));
        assert_eq!([2.0, 8.5, 15.0].map(|d| spatial_atten(d, 2.0, 15.0)), [1.0, 0.25, 0.0]);
    }

    #[test]
    fn dumped_brass_drifts_a_fifth_as_far() {
        let drift = |dumped| {
            let mut p = CasingPool::default();
            let all = train(&mut p, CasingKind::SmallBrass, SurfaceType::Metal, Fall { dumped, ..STANDING });
            all[1].pos[0]
        };
        // The thrown casing draws one extra value, so compare against the step ranges.
        assert!((0.028..=0.056).contains(&drift(true)), "{}", drift(true));
        assert!((0.14..=0.28).contains(&drift(false)), "{}", drift(false));
    }

    #[test]
    fn revolver_dumps_spent_chambers_once() {
        let mut c = Cylinders::default();
        c.fired(7, 4);
        c.fired(7, 4);
        c.fired(9, 1);
        assert_eq!(c.dump(7), 6);
        assert_eq!(c.dump(7), 0);
        assert_eq!(c.dump(9), 1);
        assert!(!ejects_per_shot(WeaponClass::Revolver));
    }

    #[test]
    fn hashes_names() {
        assert_eq!(joaat("w_am_case"), 0xAC87_0FF0);
    }

    #[test]
    fn classifies_all_surfaces() {
        use SurfaceType as S;
        let cases: [(S, &[&str]); 6] = [
            (S::Concrete, &["concrete", "tarmac", "brick", "Marble", "sidewalk", "rock_small", "unheard_of"]),
            (S::Metal, &["metal_solid_small", "metal_hollow_large", "car_metal", "car_glass", "manhole"]),
            (S::Wood, &["wood_solid", "wood_hollow_small", "wood_planks", "wood_chips", "bark", "plywood_wet"]),
            (S::DirtGravel, &["dirt_track", "gravel_small", "gravel_deep", "soil", "mud_hard", "clay_dry"]),
            (S::Soft, &["grass_long", "sand_wet", "mud_deep", "carpet_solid", "snow_loose", "rubber_hollow"]),
            (S::Water, &["water", "puddle", "shallow_water", "swamp_water", "water_deep"]),
        ];
        for (surface, names) in cases {
            for name in names {
                assert_eq!(surface_of(joaat(name)), surface, "{name}");
            }
        }
        assert_eq!(surface_of(0), S::Concrete);
    }
}
