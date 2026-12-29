//! Mod Settings registration and the thread-safe snapshot read by callbacks.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use pengvin_mod::Host;
use pengvin_mod::config::ConfigId;

pub struct Flag(AtomicBool);
impl Flag {
    const fn new(v: bool) -> Self {
        Self(AtomicBool::new(v))
    }
    pub fn get(&self) -> bool {
        self.0.load(Relaxed)
    }
    #[cfg(test)]
    pub fn set(&self, v: bool) {
        self.0.store(v, Relaxed);
    }
}

pub struct Number(AtomicU32);
impl Number {
    const fn new(v: f32) -> Self {
        Self(AtomicU32::new(v.to_bits()))
    }
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Relaxed))
    }
    #[cfg(test)]
    pub fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Relaxed);
    }
}

/// `clamp` passes NaN through, so anything non-finite falls back to the default.
fn sane(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { default }
}

macro_rules! settings {
    (bools { $($b:ident = $bd:expr, $bl:expr, $bh:expr;)* }
     floats { $($f:ident = $fd:expr, $lo:expr, $hi:expr, $fl:expr;)* }
     ints { $($i:ident = $id:expr, $ilo:expr, $ihi:expr, $step:expr, $il:expr;)* }) => {
        pub struct Settings {
            $(pub $b: Flag,)*
            $(pub $f: Number,)*
            $(pub $i: Number,)*
        }

        pub static SETTINGS: Settings = Settings {
            $($b: Flag::new($bd),)*
            $($f: Number::new($fd),)*
            $($i: Number::new($id as f32),)*
        };

        /// Host ids; 0 means the host refused that row and its default stays.
        pub struct Ids {
            $($b: ConfigId,)*
            $($f: ConfigId,)*
            $($i: ConfigId,)*
        }

        impl Ids {
            pub fn register(host: Host) -> Self {
                let c = host.config();
                Self {
                    $($b: c.register_bool(stringify!($b), $bl, $bh, $bd, None, 0).unwrap_or(0),)*
                    $($f: c.register_float(stringify!($f), $fl, "", $fd as f64, $lo, $hi, 0.05, None, 0).unwrap_or(0),)*
                    $($i: c.register_int(stringify!($i), $il, "", $id, $ilo, $ihi, $step, None, 0).unwrap_or(0),)*
                }
            }

            /// Copies the host values into `SETTINGS`.
            pub fn sync(&self, host: Host) {
                let c = host.config();
                $(if self.$b != 0 { SETTINGS.$b.0.store(c.get_bool(self.$b), Relaxed); })*
                $(if self.$f != 0 {
                    let v = sane(c.get_float(self.$f) as f32, $lo as f32, $hi as f32, $fd as f32);
                    SETTINGS.$f.0.store(v.to_bits(), Relaxed);
                })*
                $(if self.$i != 0 {
                    let v = c.get_int(self.$i).clamp($ilo, $ihi) as f32;
                    SETTINGS.$i.0.store(v.to_bits(), Relaxed);
                })*
            }
        }
    };
}

settings! {
    bools {
        enabled = true, "Enabled", "Master switch";
        persistent_brass = true, "Persistent brass", "Track ejected casings";
        include_npcs = true, "Include NPCs", "Casings from nearby shooters";
        surface_clinks = true, "Surface clinks", "3D sound when brass hits the ground";
        revolver_dump_on_reload = true, "Revolver dump on reload", "Revolvers drop spent brass when reloading";
        walk_scuff = true, "Walk-over brass scuff", "Subtle clink when walking over spent casings";
    }
    floats {
        clink_volume = 0.55, 0.0, 1.5, "Clink volume";
        npc_radius_m = 15.0, 5.0, 60.0, "NPC radius (m)";
    }
    ints {
        casing_lifetime_sec = 180, 10, 600, 10, "Casing lifetime (s)";
        max_casings = 250, 50, 1000, 50, "Max casings";
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_finite_values_fall_back() {
        assert_eq!(sane(f32::NAN, 0.0, 1.5, 0.85), 0.85);
        assert_eq!(sane(f32::INFINITY, 0.0, 1.5, 0.85), 0.85);
        assert_eq!(sane(9.0, 0.0, 1.5, 0.85), 1.5);
    }
}
