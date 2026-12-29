//! Build 1.0.2.1 native wrappers. Entity handles are two cells; vectors are two cells
//! (`x | y << 32`, `z`). Every call is made from the script tick.

use pengvin_mod::{Host, LogLevel};

pub type Entity = [u64; 2];

macro_rules! natives {
    ($($name:ident = $hash:literal;)*) => {
        $(const $name: u64 = $hash;)*
        const ALL: &[(&str, u64)] = &[$((stringify!($name), $name)),*];
    };
}

natives! {
    PLAYER_PED_ID = 0x6471_F11F_F69D_8A77;
    GET_PAUSE_STATE_FLAGS = 0x720E_1FEE_B8C2_F549;
    GET_CURRENT_PED_WEAPON = 0x465F_E2AB_C578_1BB4;
    GET_CURRENT_PED_WEAPON_ENTITY_INDEX = 0x650F_4A03_C4C6_F56C;
    IS_PED_SHOOTING = 0x32F8_0E5E_CB9E_97D7;
    IS_PED_RELOADING = 0x739B_A6AE_DB4E_FF39;
    GET_PED_NEARBY_PEDS = 0x8173_B594_DC07_0A03;
    DOES_ENTITY_EXIST = 0xD1F0_E988_2BD4_2914;
    GET_ENTITY_COORDS = 0x6C66_0BB2_5792_A0F9;
    GET_ENTITY_HEADING = 0x91D0_AAF8_3DCF_226A;
    GET_ENTITY_BONE_INDEX_BY_NAME = 0x3893_EDB1_4535_7016;
    GET_WORLD_POSITION_OF_ENTITY_BONE = 0xCB97_E35A_7D30_5AF1;
    APPLY_FORCE_TO_ENTITY = 0xCCC0_F63B_0EA1_70A2;
    DELETE_ENTITY = 0x42E6_5B68_B32C_7387;
    CREATE_OBJECT_NO_OFFSET = 0xB5D9_3148_0F97_5EE7;
    ACTIVATE_PHYSICS = 0x0F1D_F8CF_8EFC_EE52;
    REQUEST_MODEL = 0x9DB9_03CF_05D7_01C5;
    HAS_MODEL_LOADED = 0x622A_2E49_ED7C_4747;
    GET_FINAL_RENDERED_CAM_COORD = 0x13D4_BE90_ACAD_1FDA;
    GET_FINAL_RENDERED_CAM_ROT = 0x7A22_D935_9FD9_7A42;
    START_SYNC_LOS_PROBE = 0x5CE1_AA79_C886_F927;
    GET_SHAPE_TEST_RESULT_MATERIAL = 0xCB8B_C037_6085_ADD5;
    GET_WATER_HEIGHT = 0xD77E_C096_0357_4DC0;
    SET_ENTITY_AS_MISSION_ENTITY = 0xF7D1_A791_23E6_3D77;
    SET_ENTITY_NO_COLLISION_ENTITY = 0x7DDC_3C72_1FC8_40F9;
    IS_PED_IN_ANY_VEHICLE = 0xE2DA_35F4_6685_4298;
    GET_PED_BONE_COORDS = 0xBF17_94B1_E83F_8039;
}

/// Bone tags on this title are the joaat of the lowercase skeleton name.
pub const SKEL_L_FOOT: u32 = 0x3EC3_BB37;
pub const SKEL_R_FOOT: u32 = 0xAFCE_3373;

/// Item count of a nearby-peds array header: the `u32` at +16. Capacity and flags follow at +20.
fn peds_count(header: &[u8; 40]) -> usize {
    u32::from_le_bytes([header[16], header[17], header[18], header[19]]) as usize
}

/// The title writes results with aligned moves.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Cell([u64; 2]);

pub fn pack(v: [f32; 3]) -> [u64; 2] {
    [u64::from(v[0].to_bits()) | u64::from(v[1].to_bits()) << 32, u64::from(v[2].to_bits())]
}

pub fn unpack(r: [u64; 2]) -> Option<[f32; 3]> {
    let v = [f32::from_bits(r[0] as u32), f32::from_bits((r[0] >> 32) as u32), f32::from_bits(r[1] as u32)];
    (r != [0, 0] && v.iter().all(|c| c.is_finite())).then_some(v)
}

#[derive(Clone, Copy)]
pub struct Game(pub Host);

impl Game {
    pub fn report_missing(self) {
        let natives = self.0.natives();
        let missing: Vec<&str> = ALL.iter().filter(|(_, h)| !natives.exists(*h)).map(|(n, _)| *n).collect();
        if !missing.is_empty() {
            self.0.log(LogLevel::Warn, &format!("missing natives: {missing:?}"));
        }
    }

    fn call<const N: usize>(self, hash: u64, args: &[u64]) -> Option<[u64; N]> {
        let natives = self.0.natives();
        if !natives.on_script_thread() || !natives.exists(hash) {
            return None;
        }
        // SAFETY: on the script thread; arg cells match each handler.
        unsafe { natives.call::<N>(hash, args) }
    }

    fn truthy(self, hash: u64, args: &[u64]) -> bool {
        self.call::<1>(hash, args).is_some_and(|r| r[0] & 0xFF != 0)
    }

    fn vector(self, hash: u64, args: &[u64]) -> Option<[f32; 3]> {
        self.call::<2>(hash, args).and_then(unpack)
    }

    pub fn player_ped(self) -> Option<Entity> {
        self.call::<2>(PLAYER_PED_ID, &[]).filter(|p| *p != [0, 0])
    }

    pub fn paused(self) -> bool {
        // A bit set, not a bool: any of the low 32 bits counts.
        self.call::<1>(GET_PAUSE_STATE_FLAGS, &[]).is_some_and(|r| r[0] as u32 != 0)
    }

    /// Water surface height at `at`, if there is water there.
    pub fn water_height(self, at: [f32; 3]) -> Option<f32> {
        let [xy, z] = pack(at);
        let mut height = Cell::default();
        let out = height.0.as_mut_ptr() as u64;
        if !self.truthy(GET_WATER_HEIGHT, &[xy, z, out]) {
            return None;
        }
        // SAFETY: our buffer, written by the native.
        let h = f32::from_bits((unsafe { std::ptr::read_volatile(&height.0) })[0] as u32);
        h.is_finite().then_some(h)
    }

    pub fn no_collision(self, a: Entity, b: Entity) {
        self.call::<1>(SET_ENTITY_NO_COLLISION_ENTITY, &[a[0], a[1], b[0], b[1], 0]);
    }

    pub fn weapon_hash(self, ped: Entity) -> u32 {
        let mut weapon = Cell::default();
        let out = weapon.0.as_mut_ptr() as u64;
        if !self.truthy(GET_CURRENT_PED_WEAPON, &[ped[0], ped[1], out, 0, 0]) {
            return 0;
        }
        // SAFETY: our buffer, written by the native.
        (unsafe { std::ptr::read_volatile(&weapon.0) })[0] as u32
    }

    pub fn weapon_entity(self, ped: Entity) -> Option<Entity> {
        self.call::<2>(GET_CURRENT_PED_WEAPON_ENTITY_INDEX, &[ped[0], ped[1], 0]).filter(|e| *e != [0, 0])
    }

    pub fn shooting(self, ped: Entity) -> bool {
        self.truthy(IS_PED_SHOOTING, &ped)
    }

    pub fn reloading(self, ped: Entity) -> bool {
        self.truthy(IS_PED_RELOADING, &ped)
    }

    pub fn in_vehicle(self, ped: Entity) -> bool {
        self.truthy(IS_PED_IN_ANY_VEHICLE, &[ped[0], ped[1], 0])
    }

    /// Fills `out` with up to 48 peds around `ped`.
    /// The result is a title array: count at +16, 16-byte items at +40.
    pub fn nearby_peds(self, ped: Entity, out_peds: &mut Vec<Entity>) {
        out_peds.clear();
        let mut result = Cell::default();
        let out = result.0.as_mut_ptr() as u64;
        if self.call::<1>(GET_PED_NEARBY_PEDS, &[ped[0], ped[1], out, u64::from(u32::MAX)]).is_none() {
            return;
        }
        // SAFETY: our buffer, written by the native.
        let array = unsafe { std::ptr::read_volatile(&result.0) }[0] as usize;
        let memory = self.0.memory();
        let mut header = [0u8; 40];
        if array == 0 || !memory.read(array, &mut header) {
            return;
        }
        let count = peds_count(&header);
        if !(1..=512).contains(&count) {
            return;
        }
        let mut data = [0u8; 16 * 48];
        let data = &mut data[..16 * count.min(48)];
        if !memory.read(array + 40, data) {
            return;
        }
        out_peds.extend(
            data.as_chunks::<16>()
                .0
                .iter()
                .map(|c| {
                    let v = u128::from_le_bytes(*c);
                    [v as u64, (v >> 64) as u64]
                })
                .filter(|e| *e != ped && *e != [0, 0] && self.exists(*e)),
        );
    }

    pub fn exists(self, e: Entity) -> bool {
        self.truthy(DOES_ENTITY_EXIST, &e)
    }

    pub fn coords(self, e: Entity) -> Option<[f32; 3]> {
        self.vector(GET_ENTITY_COORDS, &[e[0], e[1], 1])
    }

    /// World position of a skeleton bone of `ped`, with no offset.
    pub fn ped_bone_coords(self, ped: Entity, bone_hash: u32) -> Option<[f32; 3]> {
        self.vector(GET_PED_BONE_COORDS, &[ped[0], ped[1], u64::from(bone_hash), 0, 0])
    }

    pub fn heading_rad(self, e: Entity) -> f32 {
        let h = self.call::<1>(GET_ENTITY_HEADING, &e).map_or(0.0, |r| f32::from_bits(r[0] as u32));
        if h.is_finite() { h } else { 0.0 }
    }

    /// World position of a named bone, if the entity has it.
    pub fn bone(self, e: Entity, name: &std::ffi::CStr) -> Option<[f32; 3]> {
        let index = self.call::<1>(GET_ENTITY_BONE_INDEX_BY_NAME, &[e[0], e[1], name.as_ptr() as u64])?[0] as u32 as i32;
        if index < 0 {
            return None;
        }
        self.vector(GET_WORLD_POSITION_OF_ENTITY_BONE, &[e[0], e[1], index as u64])
    }

    pub fn camera(self) -> Option<([f32; 3], f32)> {
        let at = self.vector(GET_FINAL_RENDERED_CAM_COORD, &[])?;
        // Rotation is (pitch, roll, yaw) in radians.
        let yaw = self.vector(GET_FINAL_RENDERED_CAM_ROT, &[2]).map_or(0.0, |r| if r[2].is_finite() { r[2] } else { 0.0 });
        Some((at, yaw))
    }

    /// Ground below `from` within `depth` metres: hit height and material name hash.
    pub fn ground(self, from: [f32; 3], depth: f32, ignore: Entity) -> Option<(f32, u32)> {
        let [a, b] = pack(from);
        let [c, d] = pack([from[0], from[1], from[2] - depth]);
        // World, vehicles, objects and glass; options 7 ignores no-collision geometry.
        let args = [a, b, c, d, 1 | 2 | 16 | 64, ignore[0], ignore[1], 7];
        let ray = self.call::<1>(START_SYNC_LOS_PROBE, &args)?[0] & 0xFFFF_FFFF;
        if ray == 0 {
            return None;
        }
        let mut out = [Cell::default(); 5];
        let [hit, end, normal, material, entity] = out.each_mut().map(|c| c.0.as_mut_ptr() as u64);
        let status = self.call::<1>(GET_SHAPE_TEST_RESULT_MATERIAL, &[ray, hit, end, normal, material, entity])?;
        if status[0] as u32 != 2 {
            return None;
        }
        // SAFETY: our buffers, written by the native.
        let [hit, end, what] = [0, 1, 3].map(|i| unsafe { std::ptr::read_volatile(&out[i].0) });
        if hit[0] as u32 == 0 {
            return None;
        }
        Some((unpack(end)?[2], what[0] as u32))
    }

    /// Model hashes are 64-bit on this build.
    pub fn request_model(self, model: u64) -> bool {
        self.call::<1>(REQUEST_MODEL, &[model]);
        self.truthy(HAS_MODEL_LOADED, &[model])
    }

    /// Local, dynamic object. `None` unless the returned handle is a live entity.
    pub fn create_object(self, model: u64, at: [f32; 3]) -> Option<Entity> {
        let [xy, z] = pack(at);
        // Cells: model, position, network, script host, unused, dynamic, then zeroed extras.
        let args = [model, xy, z, 0, 0, 0, 1, 0, 0, 0, 0];
        let e = self.call::<2>(CREATE_OBJECT_NO_OFFSET, &args)?;
        (e != [0, 0] && self.exists(e)).then_some(e)
    }

    /// `right` is the shooter's horizontal right vector; the off-centre push spins the casing.
    pub fn launch(self, e: Entity, impulse: [f32; 3], right: [f32; 2]) {
        self.call::<1>(ACTIVATE_PHYSICS, &e);
        let [fxy, fz] = pack(impulse);
        let [oxy, oz] = pack([right[0] * 0.01, right[1] * 0.01, 0.0]);
        // Impulse (type 1), bone 0, world direction, keep up vector, world offset.
        self.call::<1>(APPLY_FORCE_TO_ENTITY, &[e[0], e[1], 1, fxy, fz, oxy, oz, 0, 0, 1, 0, 0, 1]);
    }

    /// The native takes a pointer to the handle.
    pub fn delete(self, e: Entity) {
        if !self.exists(e) {
            return;
        }
        // Deletion is only honoured for mission entities this script owns.
        self.call::<1>(SET_ENTITY_AS_MISSION_ENTITY, &[e[0], e[1], 1, 0]);
        let mut handle = Cell(e);
        self.call::<1>(DELETE_ENTITY, &[handle.0.as_mut_ptr() as u64]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peds_count_ignores_upper_half() {
        let mut header = [0u8; 40];
        header[16..20].copy_from_slice(&7u32.to_le_bytes());
        header[20..24].copy_from_slice(&0x0030_0001u32.to_le_bytes());
        assert_eq!(peds_count(&header), 7);
    }

    #[test]
    fn vectors_round_trip() {
        assert_eq!(unpack(pack([1.5, -2.0, 30.0])), Some([1.5, -2.0, 30.0]));
        assert_eq!(unpack([0, 0]), None);
    }
}
