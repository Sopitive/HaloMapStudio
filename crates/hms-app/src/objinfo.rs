//! `ObjectInfo` -- the placed-object record the editor, the Play-mode world and the
//! renderers share (position, orientation, identity tags, attachments). Pure data; it is
//! built from a variant / scenario / saved film, never read from a running game.

/// One placed object (the fields the viewer needs to place + identify).
#[derive(Clone, Copy, Debug, PartialEq)] // #outline-ui: PartialEq so an edit snapshot can detect "nothing changed"
pub struct ObjectInfo {
    pub datum: u32,
    pub type_sig: u16,
    pub sig0: u8,
    pub sig1: u8,
    pub pos: [f32; 3],
    pub health: f32,
    pub shield: f32,
    pub mode_tag: u32,
    pub fwd: [f32; 3],
    pub up: [f32; 3],
    pub attached: [u32; 8],
    pub primary_tag: u32,
    /// hlmt model-variant Name stringId for this placement (e.g. "rocket" for a rocket
    /// warthog), threaded from the forge palette. 0 = default variant.
    pub variant_name_sid: u32,
}
