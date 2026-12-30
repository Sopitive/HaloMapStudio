//! Hearing a Halo 3 object's sound without starting the game. #h3-sound
//!
//! An object makes noise through its attachments (`attach.rs::OFF_ATTACHMENTS`): a looping sound (`lsnd`), a sound (`snd!`), or an
//! effect (`effe`) that carries either. A `snd!` names pitch ranges in the cache's one `ugh!`, those
//! name permutations, and each permutation carries the hash of an FMOD sample in
//! `halo3/fmod/pc/{sfx,<language>}.fsb`. The Vorbis setup headers are in `halo3.dll`.
use super::cache::H3Cache;
use crate::h4::cache::ByteRead;
use hms_sound::{Output, Pcm, SetupTable, SoundBank, VoiceId};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

const BANKS: [&str; 2] = ["sfx", "english"];

/// One thing that plays: its takes (FMOD sample hash, gain dB) and how it repeats.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub name: String,
    pub takes: Vec<(u32, f32)>,
    pub repeat: Repeat,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Repeat { Once, Loop, Every(f32, f32) }

/// Offsets into `ugh!`.
const UGH_PLAYBACKS: (usize, usize) = (0x10, 0x44);
const UGH_PITCH_RANGES: (usize, usize) = (0x40, 0xC);
const UGH_PERMUTATIONS: (usize, usize) = (0x4C, 0x14);
const PLAYBACK_GAIN: usize = 0x1C;

/// The takes of a `snd!`: every permutation of its first pitch range, each with its own gain on top
/// of the sound's. (Further pitch ranges are the same sound at other speeds.)
pub fn takes_of(c: &H3Cache, snd: usize) -> Vec<(u32, f32)> {
    let read = || -> Option<Vec<(u32, f32)>> {
        let d = c.data();
        let s = c.tag_meta(snd)?;
        let u = c.tag_meta(*c.find_tags(b"ugh!").first()?)?;
        if d.get(s + 3).copied()? == 0 { return None; }
        let row = |(off, size): (usize, usize), i: usize| c.block(u + off).filter(|&(n, _)| i < n).map(|(_, o)| o + i * size);
        let base = row(UGH_PLAYBACKS, d.u16_at(s + 0xC) as usize).map_or(0.0, |o| d.f32_at(o + PLAYBACK_GAIN));
        let pr = row(UGH_PITCH_RANGES, d.u16_at(s + 6) as usize)?;
        let (first, count) = crate::reach_sound::decode_first_permutation_and_counts(d.u32_at(pr + 8));
        Some((first..first + count).filter_map(|i| row(UGH_PERMUTATIONS, i)).map(|p| (d.u32_at(p + 0x10), base + d[p + 0xE] as i8 as f32)).filter(|t| t.0 != 0).collect())
    };
    read().unwrap_or_default()
}

fn leaf(c: &H3Cache, t: usize) -> String { c.tag_name(t).rsplit('\\').next().unwrap_or("").to_string() }

fn push(c: &H3Cache, snd: usize, gain: f32, repeat: Repeat, out: &mut Vec<Layer>) {
    let takes: Vec<_> = takes_of(c, snd).into_iter().map(|(h, g)| (h, g + gain)).collect();
    if !takes.is_empty() { out.push(Layer { name: leaf(c, snd), takes, repeat }); }
}

/// `lsnd`: its tracks play together and loop; its detail sounds play at random times over them.
fn looping(c: &H3Cache, lsnd: usize, out: &mut Vec<Layer>) {
    let (Some(m), d) = (c.tag_meta(lsnd), c.data()) else { return };
    if let Some((n, o)) = c.block(m + 0x28) {
        for t in (0..n).map(|i| o + i * 0x90) {
            // a track with no loop of its own (only an "in" or the alternate) still has something to hear
            let Some(s) = [0x24, 0x14, 0x44].into_iter().find_map(|r| c.tag_ref_of(t + r, b"snd!")) else { continue };
            push(c, s, d.f32_at(t + 8), Repeat::Loop, out);
        }
    }
    if let Some((n, o)) = c.block(m + 0x34) {
        for t in (0..n).map(|i| o + i * 0x3C) {
            let Some(s) = c.tag_ref_of(t + 4, b"snd!") else { continue };
            let (a, b) = (d.f32_at(t + 0x14).max(0.25), d.f32_at(t + 0x18));
            push(c, s, d.f32_at(t + 0x1C), Repeat::Every(a, b.max(a)), out);
        }
    }
}

fn sound_ref(c: &H3Cache, off: usize, out: &mut Vec<Layer>) {
    match c.tag_ref(off) {
        Some((k, t)) if &k == b"lsnd" && c.tag_class(t) == Some(k) => looping(c, t, out),
        Some((k, t)) if &k == b"snd!" && c.tag_class(t) == Some(k) => push(c, t, 0.0, Repeat::Once, out),
        Some((k, t)) if &k == b"effe" && c.tag_class(t) == Some(k) => {
            let Some(e) = c.tag_meta(t) else { return };
            if let Some(l) = c.tag_ref_of(e + 0x38, b"lsnd") { looping(c, l, out); }
            let Some((n, o)) = c.block(e + 0x2C) else { return };
            for ev in (0..n).map(|i| o + i * 0x44) {
                let Some((np, p)) = c.block(ev + 0x20) else { continue };
                for part in (0..np).map(|i| p + i * 0x60) {
                    if c.tag_ref(part + 0x10).map_or(false, |(k, _)| &k == b"snd!" || &k == b"lsnd") { sound_ref(c, part + 0x10, out); }
                }
            }
        }
        _ => {}
    }
}

/// Everything an object plays through its attachments, in tag order.
pub fn sounds_of(c: &H3Cache, obje: usize) -> Vec<Layer> {
    let mut out = Vec::new();
    let Some(m) = c.tag_meta(obje) else { return out };
    if let Some((n, o)) = c.block(m + super::attach::OFF_ATTACHMENTS) {
        for a in (0..n.min(64)).map(|i| o + i * super::attach::ATTACHMENT_ELEM) { sound_ref(c, a, &mut out); }
    }
    out
}

/// The banks and setup headers of the Halo 3 the map belongs to.
struct Banks { banks: Vec<SoundBank>, setups: SetupTable }
impl Banks {
    fn open(map: &Path) -> Result<Banks, String> {
        let dir = SoundBank::bank_dir_for_reach(map).ok_or_else(|| format!("no fmod/pc folder next to {}", map.display()))?;
        let dll = dir.ancestors().nth(2).map(|p| p.join("halo3.dll")).filter(|p| p.is_file()).ok_or("halo3.dll is not next to the sound banks")?;
        let banks: Vec<SoundBank> = BANKS.iter().filter_map(|b| SoundBank::open(&dir, b).map_err(|e| log::warn!("h3 sound: {b}: {e:#}")).ok()).collect();
        if banks.is_empty() { return Err(format!("no sound bank in {}", dir.display())); }
        Ok(Banks { banks, setups: SetupTable::from_module(&dll).map_err(|e| format!("{e:#}"))? })
    }
    fn decode(&self, hash: u32) -> Result<Pcm, String> {
        let (b, i) = self.banks.iter().find_map(|b| b.index_of_subsound(hash).map(|i| (b, i))).ok_or_else(|| format!("sample {hash:08x} is in no bank"))?;
        b.decode_sample_playback(i, &self.setups).map_err(|e| format!("{e:#}"))
    }
}

/// A decoded layer, ready to mix.
struct Ready { takes: Vec<(Arc<Pcm>, f32)>, repeat: Repeat, next: Instant, turn: usize }

/// At most this many takes of one layer are decoded for a preview.
const MAX_TAKES: usize = 6;

fn decode_all(b: &Banks, layers: &[Layer]) -> Result<Vec<Ready>, String> {
    let mut err = String::new();
    let mut out = Vec::new();
    for l in layers {
        let mut takes = Vec::new();
        for &(h, g) in l.takes.iter().take(MAX_TAKES) {
            match b.decode(h) {
                // a single-take loop ticks where it wraps unless its ends are blended
                Ok(p) => takes.push((Arc::new(if l.repeat == Repeat::Loop && l.takes.len() == 1 { hms_sound::decode::loop_crossfade(&p) } else { p }), g)),
                Err(e) => err = e,
            }
        }
        if !takes.is_empty() { out.push(Ready { takes, repeat: l.repeat, next: Instant::now(), turn: 0 }); }
    }
    if out.is_empty() { Err(err) } else { Ok(out) }
}

type Job = (u64, PathBuf, Vec<Layer>);
type Answer = (u64, Result<Vec<Ready>, String>);

/// The one sound being previewed. Decoding happens on its own thread; nothing here waits for it.
#[derive(Default)]
pub struct H3SoundPreview {
    out: Option<Output>,
    worker: Option<(Sender<Job>, Receiver<Answer>)>,
    /// Which object definition is playing (or loading), and its request number.
    now: Option<(usize, u64)>,
    serial: u64,
    ready: Vec<Ready>,
    voices: Vec<VoiceId>,
    /// Why the last request made no sound.
    pub error: Option<String>,
}

impl H3SoundPreview {
    pub fn playing(&self) -> Option<usize> { self.now.map(|n| n.0) }
    pub fn loading(&self) -> bool { self.now.is_some() && self.ready.is_empty() }

    pub fn play(&mut self, map: &Path, tag: usize, layers: Vec<Layer>) {
        self.stop();
        self.error = None;
        if self.out.is_none() { self.out = Some(Output::open_or_silent(false)); }
        self.serial += 1;
        self.now = Some((tag, self.serial));
        let (tx, _) = self.worker.get_or_insert_with(|| {
            let (tx, jobs) = channel::<Job>();
            let (done, rx) = channel::<Answer>();
            std::thread::Builder::new().name("h3-sound".into()).spawn(move || {
                let mut banks: Option<(PathBuf, Banks)> = None;
                while let Ok(mut job) = jobs.recv() {
                    while let Ok(newer) = jobs.try_recv() { job = newer; }
                    let (n, map, layers) = job;
                    let dir = map.parent().map(Path::to_path_buf).unwrap_or_default();
                    if banks.as_ref().map_or(true, |b| b.0 != dir) {
                        match Banks::open(&map) { Ok(b) => banks = Some((dir, b)), Err(e) => { if done.send((n, Err(e))).is_err() { return; } continue; } }
                    }
                    let r = decode_all(&banks.as_ref().unwrap().1, &layers);
                    if done.send((n, r)).is_err() { return; }
                }
            }).ok();
            (tx, rx)
        });
        if tx.send((self.serial, map.to_path_buf(), layers)).is_err() { self.error = Some("the sound thread stopped".into()); self.now = None; self.worker = None; }
    }

    pub fn stop(&mut self) {
        if let Some(o) = &self.out { for v in self.voices.drain(..) { o.stop(v); } o.reap(); }
        self.voices.clear();
        self.ready.clear();
        self.now = None;
    }

    /// Per frame: start what finished decoding and the detail sounds that are due. True while
    /// something is playing or loading (the caller keeps repainting).
    pub fn tick(&mut self) -> bool {
        if let Some((_, rx)) = &self.worker {
            while let Ok((n, r)) = rx.try_recv() {
                if self.now.map(|x| x.1) != Some(n) { continue; }
                match r { Ok(r) => self.ready = r, Err(e) => { self.error = Some(e); self.now = None; } }
            }
        }
        let Some(o) = &self.out else { return false };
        let now = Instant::now();
        let mut left = false;
        for (k, r) in self.ready.iter_mut().enumerate() {
            let gain = |db: f32| [crate::reach_sound::db_to_linear(db); 2];
            match r.repeat {
                Repeat::Loop if r.turn == 0 => {
                    r.turn = 1;
                    let g = gain(r.takes[0].1);
                    self.voices.extend(o.play_playlist(r.takes.iter().map(|t| t.0.clone()).collect(), false, g, 1.0));
                    left = true;
                }
                Repeat::Loop => left = true,
                Repeat::Once if r.turn == 0 => {
                    let (p, g) = &r.takes[0];
                    r.next = now + Duration::from_secs_f32(p.frames() as f32 / p.sample_rate.max(1) as f32);
                    r.turn = 1;
                    self.voices.extend(o.play(p.clone(), gain(*g), 1.0, false));
                    left = true;
                }
                Repeat::Once => left |= now < r.next,
                Repeat::Every(a, b) => {
                    left = true;
                    if now >= r.next {
                        // the takes in turn, at a time picked from the tag's range
                        let (p, g) = &r.takes[r.turn % r.takes.len()];
                        self.voices.extend(o.play(p.clone(), gain(*g), 1.0, false));
                        r.turn += 1;
                        let f = (r.turn as f32 * 0.618_034 + k as f32 * 0.37).fract();
                        r.next = now + Duration::from_secs_f32(a + (b - a) * f);
                    }
                }
            }
        }
        o.reap();
        if self.voices.len() > 64 { self.voices.drain(..32); }
        if !self.ready.is_empty() && !left { self.stop(); }
        self.now.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every sound row of the palette, on every installed map, leads to samples that are really in
    /// the game's banks, and one of each map's decodes to something audible.
    #[test]
    fn sound_rows_decode_to_audible_samples() {
        let maps: Vec<PathBuf> = super::super::cache::installed_caches().into_iter().collect();
        let Some(first) = maps.first() else { return };
        let Ok(b) = Banks::open(first) else { return };
        let (mut rows, mut silent, mut missing, mut takes, mut heard) = (0, Vec::new(), 0, 0, 0);
        for p in &maps {
            let Ok(c) = H3Cache::open(p) else { continue };
            let items = super::super::palette::palette(&c);
            let mut tried = false;
            for it in items.iter().filter(|i| i.block == super::super::palette::CATEGORY_SOUNDS) {
                rows += 1;
                let l = sounds_of(&c, it.tag);
                if l.is_empty() { silent.push(format!("{} {}", p.file_stem().unwrap().to_string_lossy(), it.name)); continue; }
                for (h, _) in l.iter().flat_map(|l| &l.takes) { takes += 1; if !b.banks.iter().any(|b| b.index_of_subsound(*h).is_some()) { missing += 1; } }
                if !tried {
                    tried = true;
                    let r = decode_all(&b, &l[..1]).unwrap();
                    let peak = r[0].takes[0].0.samples.iter().fold(0f32, |a, s| a.max(s.abs()));
                    assert!(peak > 0.001, "{}: silent", it.name);
                    heard += 1;
                }
            }
        }
        eprintln!("H3SND rows {rows} takes {takes} missing {missing} heard {heard} no-sound {}: {:?}", silent.len(), &silent[..silent.len().min(20)]);
        assert!(rows > 0 && heard > 0 && missing * 50 <= takes, "{missing} of {takes} takes are in no bank");
        assert!(silent.len() * 10 <= rows, "{} of {rows} sound rows lead to no sound", silent.len());
    }
}
