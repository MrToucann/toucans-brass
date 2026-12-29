//! The title's live `g_materialMgr` table (Build 1.0.2.1), with the static name list as fallback.

use std::collections::HashMap;

use pengvin_mod::{Host, LogLevel};

use crate::brass::{SurfaceType, joaat, surface_of};
use crate::supported_build;

const MATERIAL_MGR_RVA: usize = 0x0A9B_33C0;
const MAX_MATERIALS: u32 = 4096;
const MAX_NAME: usize = 64;
const RETRY_S: f64 = 2.0;
const MAX_HITS_LOGGED: usize = 20;
const MAX_MISSES_LOGGED: u8 = 5;

/// First match wins; a name matching nothing is concrete.
const RULES: [(SurfaceType, &[&str]); 5] = [
    (SurfaceType::Water, &["water", "puddle", "swamp", "ocean", "river", "pool", "submerged"]),
    (
        SurfaceType::Soft,
        &[
            "grass", "sand", "mud", "carpet", "cloth", "snow", "leaf", "leaves", "foliage", "hay", "moss",
            "rubber", "cushion", "mattress", "foam", "bush", "hedge", "turf", "fabric", "upholstery",
            "leather", "flesh", "marsh",
        ],
    ),
    (
        SurfaceType::DirtGravel,
        &[
            "dirt", "gravel", "pebble", "soil", "clay", "rubble", "earth", "mulch", "ash", "dust", "scree",
            "shingle", "cobble_dirt",
        ],
    ),
    (
        SurfaceType::Wood,
        &[
            "wood", "plank", "timber", "plywood", "bark", "lumber", "deck", "dock", "parquet", "cork",
            "bamboo", "cardboard", "paper", "wicker", "thatch",
        ],
    ),
    (
        SurfaceType::Metal,
        &[
            "metal", "iron", "steel", "alum", "grate", "grating", "grille", "chainlink", "corrugated",
            "duct", "tin", "copper", "brass", "chrome", "wire", "car_", "vehicle", "chassis", "hood",
            "roof_metal", "manhole", "rail", "pipe_metal", "girder", "sheet",
        ],
    ),
];

/// Words that contain a keyword by accident ("sandstone" is stone, "dusty" is a modifier).
const NOISE: [&str; 4] = ["sandstone", "dusty", "coating", "washed"];

pub fn classify(name: &str) -> SurfaceType {
    let mut name = name.to_ascii_lowercase();
    for noise in NOISE {
        name = name.replace(noise, " ");
    }
    RULES
        .iter()
        .find(|(_, keys)| keys.iter().any(|k| name.contains(k)))
        .map_or(SurfaceType::Concrete, |&(surface, _)| surface)
}

/// Acoustic flavour of a sub-material within its surface class.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MaterialTone {
    #[default]
    Standard,
    SheetMetal,
    HardGlaze,
    CoarseAsphalt,
    HollowWood,
}

impl MaterialTone {
    /// `(pitch_mul, gain_mul, damp_mul)`.
    pub fn modifiers(self) -> (f32, f32, f32) {
        match self {
            Self::Standard => (1.00, 1.00, 1.00),
            Self::SheetMetal => (0.91, 1.08, 1.08),
            Self::HardGlaze => (1.12, 1.06, 1.05),
            Self::CoarseAsphalt => (0.95, 0.92, 0.92),
            Self::HollowWood => (0.93, 0.90, 0.90),
        }
    }
}

/// First match wins.
const TONES: [(MaterialTone, &[&str]); 4] = [
    (
        MaterialTone::SheetMetal,
        &["veh_body_metal", "car_metal", "corrugated", "metal_thin", "metal_hollow", "sheet_metal"],
    ),
    (MaterialTone::HardGlaze, &["tile", "ceramic", "glass", "marble", "porcelain", "linoleum", "granite"]),
    (MaterialTone::CoarseAsphalt, &["tarmac", "asphalt", "bitumen", "cobble"]),
    (MaterialTone::HollowWood, &["wood_hollow", "cardboard", "plywood", "wicker", "crate"]),
];

/// Surface and tone of a material name. Water and soft ground have no tone.
pub fn profile(name: &str) -> (SurfaceType, MaterialTone) {
    let surface = classify(name);
    if matches!(surface, SurfaceType::Water | SurfaceType::Soft) {
        return (surface, MaterialTone::Standard);
    }
    let name = name.to_ascii_lowercase();
    let tone = TONES.iter().find(|(_, keys)| keys.iter().any(|k| name.contains(k)));
    (surface, tone.map_or(MaterialTone::Standard, |&(tone, _)| tone))
}

type Table = HashMap<u32, (String, SurfaceType, MaterialTone)>;

/// The NUL-terminated name at `at`, unquoted. `None` if unterminated within `MAX_NAME` or not ASCII.
fn read_name(at: usize, read: &impl Fn(usize, &mut [u8]) -> bool) -> Option<String> {
    let mut block = [0u8; MAX_NAME];
    let mut read_len = MAX_NAME;
    if !read(at, &mut block) {
        // A short name can end just before an unmapped page.
        let to_page_end = 0x1000 - (at & 0xFFF);
        if to_page_end >= MAX_NAME || !read(at, &mut block[..to_page_end]) {
            return None;
        }
        read_len = to_page_end;
    }
    // A partial read leaves zeros behind, so a name must end inside the bytes actually read.
    let len = block[..read_len].iter().position(|&b| b == 0)?;
    let name = &block[..len];
    if !name.iter().all(|&b| b.is_ascii_graphic() || b == b' ') {
        return None;
    }
    let name = std::str::from_utf8(name).ok()?.trim_matches('"');
    (!name.is_empty()).then(|| name.to_owned())
}

/// Walks the manager at the pointer stored at `global`. `read` fails on unreadable memory.
fn parse(global: usize, read: impl Fn(usize, &mut [u8]) -> bool) -> Option<Table> {
    let bytes4 = |at: usize| {
        let mut b = [0u8; 4];
        read(at, &mut b).then(|| u32::from_le_bytes(b))
    };
    let pointer = |at: usize| {
        let mut b = [0u8; 8];
        read(at, &mut b).then(|| u64::from_le_bytes(b) as usize).filter(|&p| p != 0)
    };
    let mgr = pointer(global)?;
    let count = bytes4(mgr.checked_add(0x18)?)?;
    let stride = bytes4(mgr.checked_add(0x1C)?)?;
    if !(1..=MAX_MATERIALS).contains(&count) || !(0x20..=0x400).contains(&stride) {
        return None;
    }
    let table = pointer(mgr.checked_add(0x20)?)?;
    let entries: Table = (0..count as usize)
        .filter_map(|i| {
            let at = pointer(table.checked_add(i * stride as usize + 0x18)?)?;
            let name = read_name(at, &read)?;
            let (surface, tone) = profile(&name);
            Some((joaat(&name), (name, surface, tone)))
        })
        .collect();
    (!entries.is_empty()).then_some(entries)
}

#[derive(Default)]
pub struct Materials {
    loaded: bool,
    next_try: f64,
    warned: bool,
    live: Option<Table>,
    seen: Vec<u32>,
    misses: u8,
}

impl Materials {
    /// Reads the live table until it succeeds once, retrying while the title has not filled it.
    pub fn load(&mut self, host: Host, now: f64) {
        if self.loaded || now < self.next_try {
            return;
        }
        self.next_try = now + RETRY_S;
        let supported = supported_build(host);
        if supported {
            let memory = host.memory();
            self.live = parse(host.title_base() + MATERIAL_MGR_RVA, |at, out| {
                memory.is_readable(at, out.len()) && memory.read(at, out)
            });
        }
        // `parse` never returns an empty table. An unsupported build will not change.
        self.loaded = self.live.is_some() || !supported;
        let Some(live) = &self.live else {
            if !std::mem::replace(&mut self.warned, true) {
                host.log(LogLevel::Warn, "materials: live table unavailable, using the built-in name list");
            }
            return;
        };
        let n = |s: SurfaceType| live.values().filter(|(_, v, _)| *v == s).count();
        use SurfaceType as S;
        host.log(
            LogLevel::Info,
            &format!(
                "materials: indexed {} GTA VI materials (concrete={}, metal={}, wood={}, dirt={}, soft={}, water={})",
                live.len(),
                n(S::Concrete),
                n(S::Metal),
                n(S::Wood),
                n(S::DirtGravel),
                n(S::Soft),
                n(S::Water),
            ),
        );
    }

    fn lookup(&self, material: u32) -> (Option<&str>, SurfaceType, MaterialTone) {
        match self.live.as_ref().and_then(|t| t.get(&material)) {
            Some((name, surface, tone)) => (Some(name), *surface, *tone),
            None => (None, surface_of(material), MaterialTone::Standard),
        }
    }

    /// Surface for a ground raycast result (`None` = miss), logging the first few for verification.
    pub fn resolve(&mut self, host: Host, material: Option<u32>, at: [f32; 3]) -> (SurfaceType, MaterialTone) {
        let Some(material) = material else {
            if self.misses < MAX_MISSES_LOGGED {
                self.misses += 1;
                host.log(LogLevel::Info, &format!("materials: ground raycast missed below {at:?}"));
            }
            return (SurfaceType::Concrete, MaterialTone::Standard);
        };
        let fresh = self.seen.len() < MAX_HITS_LOGGED && !self.seen.contains(&material);
        if fresh {
            self.seen.push(material);
        }
        let (name, surface, tone) = self.lookup(material);
        if fresh {
            let name = name.unwrap_or("?");
            let slug = surface.slug();
            host.log(LogLevel::Info, &format!("materials: hit {material:#010x} {name} -> {slug} ({tone:?})"));
        }
        (surface, tone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_by_substring() {
        use SurfaceType as S;
        let cases: [(S, &[&str]); 6] = [
            (S::Concrete, &["CONCRETE_PAVEMENT", "concrete_dusty", "SANDSTONE_BRITTLE", "TARMAC", "glass", "DEFAULT"]),
            (S::Metal, &["CAR_METAL", "METAL_CHAINLINK_LARGE", "car_glass_weak", "ALUMINIUM", "MANHOLE"]),
            (S::Wood, &["WOOD_PLANKS", "wood_floor_dusty", "DOCK_WOOD", "TREE_BARK", "cardboard_sheet"]),
            (S::DirtGravel, &["GRAVEL_SMALL", "DIRT_TRACK", "dry_earth", "clay_hard", "cobble_dirt"]),
            (S::Soft, &["MAT_GRASS_SHORT", "SAND_LOOSE", "mud_deep", "carpet_solid_dusty", "SNOW", "rubber"]),
            (S::Water, &["PUDDLE", "shallow_water", "Swamp_Water", "OCEAN", "submerged_rock"]),
        ];
        for (surface, names) in cases {
            for name in names {
                assert_eq!(classify(name), surface, "{name}");
            }
        }
    }

    #[test]
    fn profiles_sub_material_tones() {
        use MaterialTone as T;
        use SurfaceType as S;
        for (name, surface, tone) in [
            ("veh_body_metal", S::Metal, T::SheetMetal),
            ("int_linoleum", S::Concrete, T::HardGlaze),
            ("road_tarmac_old", S::Concrete, T::CoarseAsphalt),
            ("WOOD_HOLLOW_GENERIC", S::Wood, T::HollowWood),
            ("concrete", S::Concrete, T::Standard),
            ("metal_solid", S::Metal, T::Standard),
            ("pool_tile", S::Water, T::Standard),
            ("textile_fabric", S::Soft, T::Standard),
        ] {
            assert_eq!(profile(name), (surface, tone), "{name}");
        }
        assert_eq!(Materials::default().lookup(joaat("ceramic")).2, T::Standard, "the fallback has no tone");
    }

    /// Flat fake memory: manager at 0x100, two 0x20-byte entries at 0x200.
    fn image(count: u32) -> Vec<u8> {
        let mut m = vec![0u8; 0x400];
        let mut put = |at: usize, bytes: &[u8]| m[at..at + bytes.len()].copy_from_slice(bytes);
        put(0x8, &0x100u64.to_le_bytes());
        put(0x118, &count.to_le_bytes());
        put(0x11C, &0x20u32.to_le_bytes());
        put(0x120, &0x200u64.to_le_bytes());
        put(0x218, &0x300u64.to_le_bytes());
        put(0x238, &0x340u64.to_le_bytes());
        put(0x300, b"WOOD_PLANKS\0");
        put(0x340, b"CAR_METAL\0");
        m
    }

    fn parse_image(m: &[u8]) -> Option<Table> {
        parse(0x8, |at, out| m.get(at..at + out.len()).map(|s| out.copy_from_slice(s)).is_some())
    }

    #[test]
    fn walks_the_table() {
        let t = parse_image(&image(2)).expect("table");
        assert_eq!(t.len(), 2);
        assert_eq!(t[&joaat("wood_planks")].1, SurfaceType::Wood);
        assert_eq!(t[&joaat("car_metal")], ("CAR_METAL".to_owned(), SurfaceType::Metal, MaterialTone::SheetMetal));
        assert!(parse_image(&image(0)).is_none());
        assert!(parse_image(&image(5000)).is_none());
        assert!(parse_image(&[0u8; 0x400]).is_none());
    }

    #[test]
    fn rejects_a_name_cut_off_by_a_page_end() {
        // Only reads ending at or before 0x1000 succeed.
        let read_page = |bytes: &'static [u8]| {
            move |at: usize, out: &mut [u8]| {
                let ok = at + out.len() <= 0x1000;
                if ok {
                    out.copy_from_slice(&bytes[..out.len()]);
                }
                ok
            }
        };
        assert_eq!(read_name(0xFF8, &read_page(b"ABCDEFGH")), None);
        assert_eq!(read_name(0xFF8, &read_page(b"ABC\0EFGH")), Some("ABC".to_owned()));
    }

    #[test]
    fn strips_quotes_and_requires_nul() {
        let mut m = image(2);
        m[0x300..0x30D].copy_from_slice(b"\"WOOD_PLANKS\"");
        m[0x340..0x380].fill(b'A');
        let t = parse_image(&m).expect("table");
        assert_eq!(t.len(), 1, "the unterminated name is dropped");
        assert_eq!(t[&joaat("wood_planks")].0, "WOOD_PLANKS");
    }
}
