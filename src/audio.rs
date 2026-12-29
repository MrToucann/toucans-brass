//! Bundled and user WAV loading and playback; the built-in sounds live in `synth`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pengvin_mod::Host;

use crate::brass::{Rng, SurfaceType};
use crate::synth::{self, VARIANTS};
use crate::weapons::WeaponClass;

pub const RATE: u32 = 48_000;
const MAX_WAV_BYTES: u64 = 4 << 20;
/// Playback rate of a shared `brass_<surface>` pack on rifle brass.
const LARGE_PITCH: f32 = 0.88;
/// Active-window RMS and peak ceiling, linear: -22 / -6 dBFS.
const CLINK_LEVEL: (f32, f32) = (0.079_43, 0.501_2);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CasingKind {
    SmallBrass,
    LargeBrass,
    ShotgunHull,
}

impl CasingKind {
    pub const ALL: [Self; 3] = [Self::SmallBrass, Self::LargeBrass, Self::ShotgunHull];

    pub fn of(class: WeaponClass) -> Self {
        match class {
            WeaponClass::Pistol | WeaponClass::Smg | WeaponClass::Revolver => Self::SmallBrass,
            WeaponClass::Rifle | WeaponClass::Sniper | WeaponClass::Lmg => Self::LargeBrass,
            WeaponClass::Shotgun => Self::ShotgunHull,
        }
    }

    /// File stems in the per-surface tier and in the legacy tier.
    fn stems(self) -> (&'static str, &'static [&'static str]) {
        match self {
            Self::SmallBrass => ("brass_small", &["brass_small"]),
            Self::LargeBrass => ("brass_large", &["brass_large"]),
            Self::ShotgunHull => ("hull", &["shell_hull", "hull"]),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl Clip {
    pub fn mono48(samples: Vec<f32>) -> Self {
        Self { rate: RATE, channels: 1, samples }
    }

    /// Downmixes to mono and resamples to `RATE`.
    pub fn into_mono48(self) -> Self {
        let mono = if self.channels == 2 {
            self.samples.as_chunks::<2>().0.iter().map(|lr| 0.5 * (lr[0] + lr[1])).collect()
        } else {
            self.samples
        };
        Self::mono48(resample(&mono, self.rate, RATE))
    }
}

/// Hann-windowed sinc, low-passed at the lower of the two Nyquist frequencies.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    use std::f64::consts::PI;
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let step = f64::from(from) / f64::from(to);
    let cutoff = (1.0 / step).min(1.0);
    let half = 12.0 / cutoff;
    let len = (input.len() as f64 / step).round().max(1.0) as usize;
    (0..len)
        .map(|n| {
            let at = n as f64 * step;
            let first = (at - half).ceil().max(0.0) as usize;
            let last = ((at + half).floor() as usize).min(input.len() - 1);
            let (mut sum, mut weight) = (0.0f64, 0.0f64);
            for (i, &s) in input.iter().enumerate().take(last + 1).skip(first) {
                let x = i as f64 - at;
                let arg = PI * cutoff * x;
                let sinc = if arg.abs() < 1e-9 { 1.0 } else { arg.sin() / arg };
                let w = sinc * (0.5 + 0.5 * (PI * x / half).cos());
                sum += w * f64::from(s);
                weight += w;
            }
            if weight.abs() < 1e-9 { 0.0 } else { (sum / weight).clamp(-1.0, 1.0) as f32 }
        })
        .collect()
}

/// 16/24-bit PCM or 32-bit float, mono or stereo.
pub fn parse_wav(data: &[u8]) -> Option<Clip> {
    let u16_at = |b: &[u8], i: usize| Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?));
    let u32_at = |b: &[u8], i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
    if data.get(..4)? != b"RIFF" || data.get(8..12)? != b"WAVE" {
        return None;
    }
    // Chunks may come in any order, so collect both before decoding.
    let (mut at, mut fmt, mut pcm) = (12usize, None, None);
    while fmt.is_none() || pcm.is_none() {
        let id = data.get(at..at.checked_add(4)?)?;
        let size = u32_at(data, at + 4)? as usize;
        let body = data.get(at + 8..(at + 8).checked_add(size)?)?;
        if id == b"fmt " {
            fmt = Some(body);
        } else if id == b"data" {
            pcm = Some(body);
        }
        at = at.checked_add(8 + size + (size & 1))?;
    }
    let (fmt, body) = (fmt?, pcm?);
    let mut tag = u16_at(fmt, 0)?;
    if tag == 0xFFFE {
        if fmt.len() < 40 {
            return None;
        }
        tag = u16_at(fmt, 24)?;
    }
    let (channels, rate, bits) = (u16_at(fmt, 2)?, u32_at(fmt, 4)?, u16_at(fmt, 14)?);
    if !(1..=2).contains(&channels) || !(8_000..=192_000).contains(&rate) {
        return None;
    }
    let samples: Vec<f32> = match (tag, bits) {
        (1, 16) => body
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
            .collect(),
        (1, 24) => body
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[a, b, c]| (i32::from_le_bytes([0, a, b, c]) >> 8) as f32 / 8_388_608.0)
            .collect(),
        (3, 32) => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .map(|s| if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 })
            .collect(),
        _ => return None,
    };
    (samples.len() >= usize::from(channels)).then_some(Clip { rate, channels, samples })
}

fn peak_of(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0, |m, s| m.max(s.abs()))
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

/// RMS over the samples within 30 dB of the peak, so silence and tails do not count.
fn active_rms(samples: &[f32]) -> f32 {
    let floor = peak_of(samples) * 0.031_62;
    let (sum, n) = samples
        .iter()
        .filter(|s| s.abs() >= floor)
        .fold((0.0f32, 0usize), |(sum, n), s| (sum + s * s, n + 1));
    (sum / n.max(1) as f32).sqrt()
}

/// Scales to the target active RMS, held under the peak ceiling. Silence is left alone.
fn normalize(samples: &mut [f32], (target, ceiling): (f32, f32)) {
    let peak = peak_of(samples);
    if peak <= 1e-6 {
        return;
    }
    let scale = (target / active_rms(samples)).min(ceiling / peak);
    samples.iter_mut().for_each(|s| *s *= scale);
}

pub fn normalize_clink(samples: &mut [f32]) {
    normalize(samples, CLINK_LEVEL);
}

/// Starts the clip 2 ms before the first sample within 24 dB of the peak, with a 0.5 ms fade-in.
fn trim_lead(samples: &mut Vec<f32>, rate: u32) {
    let floor = peak_of(samples) * 0.063_1;
    if floor <= 0.0 {
        return;
    }
    let onset = samples.iter().position(|s| s.abs() >= floor).unwrap_or(0);
    samples.drain(..onset.saturating_sub(rate as usize / 500));
    let fade = (rate as usize / 2000).max(1);
    for (i, s) in samples.iter_mut().take(fade).enumerate() {
        *s *= i as f32 / fade as f32;
    }
}

/// Cuts at `len` samples, the last `fade` of them on a half cosine down to zero.
fn fade_to(samples: &mut Vec<f32>, len: usize, fade: usize) {
    samples.truncate(len);
    let fade = fade.min(samples.len());
    for (k, s) in samples.iter_mut().rev().take(fade).enumerate() {
        *s *= 0.5 - 0.5 * (std::f32::consts::PI * k as f32 / fade as f32).cos();
    }
}

/// Keeps only the first impact of a multi-bounce recording; the ballistic engine adds the rest.
fn single_hit(samples: &mut Vec<f32>, rate: u32) {
    let ms = |t: usize| t * rate as usize / 1000;
    if samples.len() <= ms(180) {
        return;
    }
    let peak = peak_of(samples);
    // No cut may reach the primary impact: a faint pre-scrape can put it past 45 ms.
    let peak_at = samples.iter().position(|s| s.abs() >= peak).unwrap_or(0);
    let first_cut = ms(45).max(peak_at + ms(25));
    let end = ms(180).max(peak_at + ms(60));
    let mut quietest = f32::INFINITY;
    let mut at = ms(20);
    while at + ms(4) <= end.min(samples.len()) {
        let now = rms(&samples[at..at + ms(4)]);
        if at >= first_cut && now > quietest * 2.5 && now > peak * 0.08 {
            fade_to(samples, at - ms(2), ms(15));
            return;
        }
        // The quiet before the impact must not make its own ring look like a new onset.
        if at >= peak_at {
            quietest = quietest.min(now);
        }
        at += ms(4);
    }
    fade_to(samples, end, ms(35));
}

/// Trim, single-impact extraction and loudness matching for a clink recording.
fn condition_clink(clip: &Clip, surface: SurfaceType) -> Clip {
    let mut samples = clip.samples.clone();
    trim_lead(&mut samples, clip.rate);
    if matches!(surface, SurfaceType::Water | SurfaceType::Soft) {
        let cap = clip.rate as usize * 450 / 1000;
        if samples.len() > cap {
            fade_to(&mut samples, cap, clip.rate as usize * 30 / 1000);
        }
    } else {
        single_hit(&mut samples, clip.rate);
    }
    normalize_clink(&mut samples);
    Clip { rate: clip.rate, channels: clip.channels, samples }
}

/// One `sounds` directory; each of its files is read at most once.
struct Source {
    dir: PathBuf,
    cache: HashMap<String, Option<Arc<Clip>>>,
    /// Names in `dir`, listed once so absent variants cost no `stat`.
    existing: HashSet<String>,
}

impl Source {
    fn new(dir: PathBuf) -> Self {
        let existing = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .collect();
        Self { dir, cache: HashMap::new(), existing }
    }

    fn file(&mut self, name: &str, rejected: &mut Vec<String>) -> Option<Arc<Clip>> {
        if let Some(clip) = self.cache.get(name) {
            return clip.clone();
        }
        if !self.existing.contains(name) {
            return None;
        }
        let path = self.dir.join(name);
        let meta = std::fs::metadata(&path).ok().filter(std::fs::Metadata::is_file);
        let clip = meta.and_then(|meta| {
            let clip = (meta.len() <= MAX_WAV_BYTES)
                .then(|| std::fs::read(&path).ok())
                .flatten()
                .and_then(|data| parse_wav(&data))
                .map(|clip| Arc::new(clip.into_mono48()));
            if clip.is_none() {
                rejected.push(name.to_owned());
            }
            clip
        });
        self.cache.insert(name.to_owned(), clip.clone());
        clip
    }
}

/// Loads `<stem>.wav` and `<stem>_1..9.wav` files from sources in priority order.
struct Loader {
    sources: Vec<Source>,
    rejected: Vec<String>,
}

impl Loader {
    fn new(dirs: Vec<PathBuf>) -> Self {
        Self { sources: dirs.into_iter().map(Source::new).collect(), rejected: Vec::new() }
    }

    /// Each file name comes from the first of the leading `depth` sources with a usable copy.
    fn variants(&mut self, stem: &str, depth: usize) -> Vec<Arc<Clip>> {
        let numbered = (1..=9).map(|n| format!("{stem}_{n}.wav"));
        numbered
            .chain([format!("{stem}.wav")])
            .filter_map(|name| {
                self.sources.iter_mut().take(depth).find_map(|source| source.file(&name, &mut self.rejected))
            })
            .collect()
    }

    /// The recordings for a slot, conditioned for its surface.
    fn casing(&mut self, kind: CasingKind, surface: SurfaceType) -> Vec<Arc<Clip>> {
        let (mut clips, pitched) = self.find_casing(kind, surface);
        for clip in &mut clips {
            let mut ready = condition_clink(clip, surface);
            if pitched {
                ready.rate = (RATE as f32 * LARGE_PITCH) as u32;
            }
            *clip = Arc::new(ready);
        }
        clips
    }

    /// First match of: kind and surface, shared surface pack, kind alone. The flag marks a shared
    /// pack that rifle brass plays lower.
    ///
    /// All of these are tried in the first source before any later one, so a user's generic file
    /// beats a bundled surface-specific one. Later sources fill the chosen stem's missing variants.
    fn find_casing(&mut self, kind: CasingKind, surface: SurfaceType) -> (Vec<Arc<Clip>>, bool) {
        let (stem, legacy) = kind.stems();
        let mut tiers = vec![
            (format!("{stem}_{}", surface.slug()), false),
            (format!("brass_{}", surface.slug()), kind == CasingKind::LargeBrass),
        ];
        tiers.extend(legacy.iter().map(|&stem| (stem.to_owned(), false)));
        let all = self.sources.len();
        for depth in [1, all] {
            for (stem, pitched) in &tiers {
                if !self.variants(stem, depth).is_empty() {
                    return (self.variants(stem, all), *pitched);
                }
            }
        }
        (Vec::new(), false)
    }
}

const SLOTS: usize = CasingKind::ALL.len() * SurfaceType::ALL.len();

pub struct Bank {
    casings: Vec<Vec<Arc<Clip>>>,
    /// Variant each slot played last; `usize::MAX` before the first.
    last_variant: [AtomicUsize; SLOTS],
    /// Distinct custom files in use.
    custom: usize,
    /// Kind/surface slots left on the built-in synthesis.
    procedural: usize,
    pub rejected: Vec<String>,
}

impl Bank {
    /// User sounds only; an empty `data_dir` means built-ins only.
    #[cfg(test)]
    pub fn load(data_dir: &str) -> Self {
        Self::load_with_fallback(data_dir, "")
    }

    /// Sounds come from `<data_dir>/sounds/` (user overrides), then `<mod_dir>/sounds/` (bundled),
    /// then the built-in synthesis. Empty directories are skipped.
    pub fn load_with_fallback(data_dir: &str, mod_dir: &str) -> Self {
        let mut dirs = vec![data_dir, mod_dir];
        dirs.dedup();
        dirs.retain(|dir| !dir.is_empty());
        let mut loader = Loader::new(dirs.into_iter().map(|dir| Path::new(dir).join("sounds")).collect());
        let mut procedural = 0;
        let mut or_built_in = |custom: Vec<Arc<Clip>>, build: &dyn Fn() -> Vec<Vec<f32>>| {
            if !custom.is_empty() {
                return custom;
            }
            procedural += 1;
            build().into_iter().map(|s| Arc::new(Clip::mono48(s))).collect()
        };
        let casings = CasingKind::ALL
            .iter()
            .flat_map(|&kind| SurfaceType::ALL.map(|surface| (kind, surface)))
            .map(|(kind, surface)| {
                let custom = loader.casing(kind, surface);
                or_built_in(custom, &|| (0..VARIANTS).map(|v| synth::casing(kind, surface, v)).collect())
            })
            .collect();
        let custom = loader.sources.iter().flat_map(|s| s.cache.values()).filter(|c| c.is_some()).count();
        let last_variant = [const { AtomicUsize::new(usize::MAX) }; SLOTS];
        Self { casings, last_variant, custom, procedural, rejected: loader.rejected }
    }

    pub fn summary(&self) -> String {
        format!(
            "sounds: {} WAV files loaded, {} of {} slots procedural",
            self.custom,
            self.procedural,
            self.casings.len()
        )
    }

    fn casing(&self, kind: CasingKind, surface: SurfaceType) -> &[Arc<Clip>] {
        &self.casings[Self::slot(kind, surface)]
    }

    fn slot(kind: CasingKind, surface: SurfaceType) -> usize {
        kind as usize * SurfaceType::ALL.len() + surface as usize
    }

    /// The casing's own variant, or a random one; never the clip the slot played last.
    fn clink_clip(&self, slot: (CasingKind, SurfaceType), variant: Option<usize>, rng: &mut Rng) -> &Clip {
        let clips = self.casing(slot.0, slot.1);
        let len = clips.len();
        let last = &self.last_variant[Self::slot(slot.0, slot.1)];
        let mut idx = variant.map_or_else(|| index(len, rng), |v| v % len);
        if len >= 2 && idx == last.load(Ordering::Relaxed) {
            idx = (idx + 1) % len;
        }
        last.store(idx, Ordering::Relaxed);
        &clips[idx]
    }

    /// Plays at `pitch_scale` times the clip rate; the host mixer interpolates linearly.
    #[allow(clippy::too_many_arguments)]
    pub fn clink(
        &self,
        host: Host,
        slot: (CasingKind, SurfaceType),
        variant_idx: Option<usize>,
        pitch_scale: f32,
        at: [f32; 3],
        volume: f32,
        rng: &mut Rng,
    ) {
        let c = self.clink_clip(slot, variant_idx, rng);
        let rate = (c.rate as f32 * pitch_scale) as u32;
        host.audio().spatial_play_at(&c.samples, rate, c.channels, at[0], at[1], at[2], 2.0, 15.0, volume);
    }
}

/// Every slot holds at least one clip, so `len` is never zero.
fn index(len: usize, rng: &mut Rng) -> usize {
    (rng.range(0.0, len as f32) as usize).min(len - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(tag: u16, bits: u16, rate: u32, channels: u16, body: &[u8]) -> Vec<u8> {
        let mut d = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        d.extend(tag.to_le_bytes());
        d.extend(channels.to_le_bytes());
        d.extend(rate.to_le_bytes());
        d.extend([0; 6]);
        d.extend(bits.to_le_bytes());
        d.extend(b"data");
        d.extend((body.len() as u32).to_le_bytes());
        d.extend(body);
        d
    }

    #[test]
    fn parses_pcm16_pcm24_and_float() {
        let pcm = parse_wav(&wav(1, 16, RATE, 1, &16384i16.to_le_bytes())).unwrap();
        assert_eq!(pcm.samples, vec![0.5]);
        let deep = parse_wav(&wav(1, 24, RATE, 1, &[0, 0, 0x40, 0, 0, 0xC0])).unwrap();
        assert_eq!(deep.samples, vec![0.5, -0.5]);
        let float = parse_wav(&wav(3, 32, RATE, 1, &0.25f32.to_le_bytes())).unwrap();
        assert_eq!(float.samples, vec![0.25]);
    }

    #[test]
    fn rejects_bad_wav() {
        assert_eq!(parse_wav(b"nope"), None);
        assert_eq!(parse_wav(&wav(1, 8, RATE, 1, &[1, 2])), None);
        assert_eq!(parse_wav(&wav(1, 16, RATE, 2, &[0; 2])), None);
        let mut truncated = wav(1, 16, RATE, 1, &[0; 8]);
        truncated.truncate(truncated.len() - 4);
        assert_eq!(parse_wav(&truncated), None);
    }

    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut d = b"RIFF\0\0\0\0WAVE".to_vec();
        for (id, body) in chunks {
            d.extend(*id);
            d.extend((body.len() as u32).to_le_bytes());
            d.extend(*body);
        }
        d
    }

    #[test]
    fn accepts_data_before_fmt_and_checks_extensible() {
        let mut fmt = wav(1, 16, RATE, 1, &[])[20..36].to_vec();
        let pcm = 16384i16.to_le_bytes();
        let swapped = parse_wav(&riff(&[(b"data", &pcm), (b"fmt ", &fmt)])).unwrap();
        assert_eq!(swapped.samples, vec![0.5]);

        fmt[..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
        fmt.resize(40, 0);
        fmt[24] = 1;
        assert!(parse_wav(&riff(&[(b"fmt ", &fmt), (b"data", &pcm)])).is_some());
        assert_eq!(parse_wav(&riff(&[(b"fmt ", &fmt[..26]), (b"data", &pcm)])), None);
    }

    /// A decaying 3 kHz hit at `at_ms`.
    fn hit(buf: &mut [f32], at_ms: usize, amp: f32) {
        for (i, s) in buf.iter_mut().skip(at_ms * 48).enumerate() {
            let t = i as f32 / RATE as f32;
            *s += amp * (std::f32::consts::TAU * 3000.0 * t).sin() * (-t / 0.008).exp();
        }
    }

    #[test]
    fn trims_leading_silence_and_fades_in() {
        let mut buf = vec![0.0; 4800];
        hit(&mut buf, 40, 0.5);
        trim_lead(&mut buf, RATE);
        let onset = buf.iter().position(|s| s.abs() > 0.008).unwrap();
        assert!(onset <= 100 && buf[0] == 0.0, "{onset}");
        assert!((4800 - 40 * 48..=4800 - 38 * 48).contains(&buf.len()));
    }

    #[test]
    fn a_pre_scrape_never_cuts_the_main_hit() {
        // Faint scrape (-20 dB, above the lead trim), main hit at 55 ms, then a real bounce.
        for main_at in [55, 170] {
            let mut buf = vec![0.0; 24_000];
            hit(&mut buf, 0, 0.08);
            hit(&mut buf, main_at, 0.8);
            hit(&mut buf, main_at + 80, 0.3);
            let peak = peak_of(&buf);
            let condition = |mut b: Vec<f32>| {
                trim_lead(&mut b, RATE);
                single_hit(&mut b, RATE);
                b
            };
            let out = condition(buf);
            assert_eq!(peak_of(&out), peak, "{main_at}");
            let peak_at = out.iter().position(|s| s.abs() >= peak).unwrap();
            assert!(out.len() >= peak_at + 8 * 48, "{main_at}: {} {peak_at}", out.len());
            // The later bounce is still cut.
            assert!(out.len() <= peak_at + 80 * 48, "{main_at}: {} {peak_at}", out.len());
        }
    }

    #[test]
    fn keeps_only_the_first_impact() {
        let mut two = vec![0.0; 24_000];
        hit(&mut two, 0, 0.8);
        hit(&mut two, 100, 0.4);
        single_hit(&mut two, RATE);
        assert!((90 * 48..=98 * 48).contains(&two.len()), "{}", two.len());
        assert_eq!(two.last(), Some(&0.0));

        let mut ringing = vec![0.1; 24_000];
        single_hit(&mut ringing, RATE);
        assert_eq!((ringing.len(), ringing[6_000], ringing[8_639]), (8_640, 0.1, 0.0));

        let long = Clip::mono48(vec![0.1; 30_000]);
        assert_eq!(condition_clink(&long, SurfaceType::Water).samples.len(), 21_600);
        assert_eq!(condition_clink(&long, SurfaceType::Metal).samples.len(), 8_640);
    }

    #[test]
    fn matches_loudness_without_clipping() {
        let [loud, quiet] = [1.0, 0.031_62].map(|amp| {
            let mut buf = vec![0.0; 4800];
            hit(&mut buf, 0, amp);
            condition_clink(&Clip::mono48(buf), SurfaceType::Concrete).samples
        });
        let ratio = 20.0 * (active_rms(&loud) / active_rms(&quiet)).log10();
        assert!(ratio.abs() < 1.0, "{ratio}");
        assert!(peak_of(&loud) <= CLINK_LEVEL.1 + 1e-6 && active_rms(&loud) <= CLINK_LEVEL.0 + 1e-4);
    }

    #[test]
    fn a_variant_index_picks_one_clip_but_never_twice_running() {
        let bank = Bank::load("");
        let slot = (CasingKind::SmallBrass, SurfaceType::Concrete);
        let mut rng = Rng::default();
        for seed in 0..9 {
            let clip = bank.clink_clip(slot, Some(seed), &mut rng);
            assert!(std::ptr::eq(clip, &*bank.casing(slot.0, slot.1)[seed % VARIANTS]));
        }
        for variant in [Some(1), None] {
            let mut last = bank.clink_clip(slot, variant, &mut rng);
            for _ in 0..50 {
                let next = bank.clink_clip(slot, variant, &mut rng);
                assert!(!std::ptr::eq(last, next), "{variant:?}");
                last = next;
            }
        }
        // Slots remember independently.
        let other = (CasingKind::LargeBrass, SurfaceType::Metal);
        bank.clink_clip(slot, Some(2), &mut rng);
        let clip = bank.clink_clip(other, Some(2), &mut rng);
        assert!(std::ptr::eq(clip, &*bank.casing(other.0, other.1)[2 % VARIANTS]));
    }

    #[test]
    fn downmixes_and_resamples_to_48k() {
        let stereo = Clip { channels: 2, ..Clip::mono48(vec![0.5, -0.1, 0.2, 0.4]) };
        let mono = stereo.into_mono48().samples;
        assert!((mono[0] - 0.2).abs() < 1e-6 && (mono[1] - 0.3).abs() < 1e-6);
        for rate in [22_050, 44_100, 96_000] {
            let tone: Vec<f32> = (0..rate / 10)
                .map(|i| 0.5 * (std::f32::consts::TAU * 1000.0 * i as f32 / rate as f32).sin())
                .collect();
            let out = resample(&tone, rate, RATE);
            assert_eq!(out.len(), 4800);
            for (i, s) in out.iter().enumerate().take(4700).skip(100) {
                let want = 0.5 * (std::f32::consts::TAU * 1000.0 * i as f32 / RATE as f32).sin();
                assert!((s - want).abs() < 0.01, "{rate} {i}: {s} {want}");
            }
        }
    }

    #[test]
    fn override_priority_and_variants() {
        let root = std::env::temp_dir().join(format!("toucans-brass-test-{}", std::process::id()));
        let sounds = root.join("sounds");
        std::fs::create_dir_all(&sounds).unwrap();
        let put = |name: &str, len: usize| {
            std::fs::write(sounds.join(name), wav(1, 16, RATE, 1, &1000i16.to_le_bytes().repeat(len))).unwrap();
        };
        put("brass_small_concrete_1.wav", 100);
        put("brass_small_concrete_3.wav", 101);
        put("brass_small_concrete.wav", 102);
        put("brass_concrete_1.wav", 200);
        put("brass_metal.wav", 201);
        put("brass_small.wav", 300);
        put("brass_large_2.wav", 301);
        put("shell_hull.wav", 302);
        put("hull_wood_1.wav", 303);
        put("brass_small_cabin_1.wav", 304);
        put("brass_large_cabin_1.wav", 305);
        put("hull_cabin_1.wav", 306);
        std::fs::write(sounds.join("brass_water.wav"), b"junk").unwrap();

        let bank = Bank::load(root.to_str().unwrap());
        std::fs::remove_dir_all(&root).unwrap();

        let levels = |clips: &[Arc<Clip>]| -> Vec<usize> { clips.iter().map(|c| c.samples.len()).collect() };
        use CasingKind::{LargeBrass, ShotgunHull, SmallBrass};
        use SurfaceType as S;
        assert_eq!(levels(bank.casing(SmallBrass, S::Concrete)), [100, 101, 102]);
        assert_eq!(levels(bank.casing(LargeBrass, S::Concrete)), [200]);
        assert_eq!(bank.casing(LargeBrass, S::Concrete)[0].rate, 42_240);
        assert_eq!(bank.casing(ShotgunHull, S::Concrete)[0].rate, RATE);
        assert_eq!(levels(bank.casing(SmallBrass, S::Metal)), [201]);
        assert_eq!(levels(bank.casing(SmallBrass, S::Wood)), [300]);
        assert_eq!(levels(bank.casing(LargeBrass, S::Wood)), [301]);
        assert_eq!(levels(bank.casing(ShotgunHull, S::Wood)), [303]);
        assert_eq!(levels(bank.casing(ShotgunHull, S::Soft)), [302]);
        assert_eq!(bank.rejected, ["brass_water.wav"]);
        assert_eq!(levels(bank.casing(SmallBrass, S::Cabin)), [304]);
        assert_eq!(levels(bank.casing(LargeBrass, S::Cabin)), [305]);
        assert_eq!(levels(bank.casing(ShotgunHull, S::Cabin)), [306]);
        assert_eq!(bank.casings.len(), 21);
        assert_eq!(bank.custom, 12);
        assert_eq!(bank.procedural, 0);
    }

    #[test]
    fn user_sounds_override_bundled_ones() {
        let root = std::env::temp_dir().join(format!("toucans-brass-fallback-{}", std::process::id()));
        let (data, bundled) = (root.join("data"), root.join("mod"));
        for dir in [&data, &bundled] {
            std::fs::create_dir_all(dir.join("sounds")).unwrap();
        }
        let put = |dir: &Path, name: &str, len: usize| {
            let body = 1000i16.to_le_bytes().repeat(len);
            std::fs::write(dir.join("sounds").join(name), wav(1, 16, RATE, 1, &body)).unwrap();
        };
        put(&bundled, "brass_small_concrete_1.wav", 100);
        put(&bundled, "brass_small_concrete_2.wav", 101);
        put(&bundled, "brass_small_metal.wav", 102);
        put(&bundled, "brass_small_wood.wav", 103);
        put(&bundled, "brass_small_dirt.wav", 104);
        let load = || Bank::load_with_fallback(data.to_str().unwrap(), bundled.to_str().unwrap());
        let level = |bank: &Bank, surface| -> Vec<usize> {
            bank.casing(CasingKind::SmallBrass, surface).iter().map(|c| c.samples.len()).collect()
        };
        use SurfaceType as S;

        let bank = load();
        assert_eq!(level(&bank, S::Concrete), [100, 101]);
        assert_eq!(level(&bank, S::Metal), [102]);
        assert_eq!(bank.custom, 5);

        put(&data, "brass_small_concrete_2.wav", 200);
        put(&data, "brass_metal.wav", 201);
        std::fs::write(data.join("sounds/brass_small_dirt.wav"), b"junk").unwrap();
        let bank = load();
        let same_dir = Bank::load_with_fallback(bundled.to_str().unwrap(), bundled.to_str().unwrap());
        std::fs::remove_dir_all(&root).unwrap();

        // One variant replaced, its sibling still bundled.
        assert_eq!(level(&bank, S::Concrete), [100, 200]);
        // A user's generic file beats the bundled surface-specific one.
        assert_eq!(level(&bank, S::Metal), [201]);
        assert_eq!(level(&bank, S::Wood), [103]);
        // An unreadable user file falls back to the bundled copy.
        assert_eq!(level(&bank, S::DirtGravel), [104]);
        assert_eq!(bank.rejected, ["brass_small_dirt.wav"]);
        assert_eq!(same_dir.custom, 5);
    }

    #[test]
    fn empty_data_dir_is_all_procedural() {
        let bank = Bank::load("");
        assert_eq!((bank.custom, bank.procedural), (0, 21));
        assert!(bank.casings.iter().all(|v| v.len() == VARIANTS));
    }
}
