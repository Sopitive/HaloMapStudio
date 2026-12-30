//! Halo 3 collision (`coll`) and physics (`phmo`) models, for the editor's hull overlays. #h3-phys
//!
//! `obje` -> `hlmt` -> `coll` at +0x10, `phmo` at +0x30 (Halo 4's offsets). The physics blocks go
//! through the shared walker (`phmo_shapes`, layout `HALO3`). The collision BSPs are still inside
//! the tag here: regions +0x20 (0x10) -> permutations +4 (0x28) -> BSPs +4 (0x64: node i16 @0,
//! surfaces +0x40, edges +0x4C, vertices +0x58, elements as in Halo 4). Both models are in the
//! space of the node they name.
use glam::{Mat4, Vec3};
use hms_render::MeshVertex;

use super::attach::{hlmt_of, NODE_ELEM, OFF_MODE_NODES};
use super::cache::H3Cache;
use super::scene::{H3GeomMesh, H3ModelGeom};
use crate::h4::cache::ByteRead;
use crate::h4::collision::{emit_pill, emit_sphere, hull_triangulate, HullGeom, OFF_HLMT_COLL, OFF_HLMT_PHMO};
use crate::phmo_shapes::{node_xforms, rigid_bodies, PhmoBlocks, HALO3};
use crate::physics_settle::ShapeGeom;

/// A hull smaller than this (world units, longest side) is not worth drawing (Reach's number).
pub const HULL_MIN: f32 = 0.25;
/// The hidden-block overlay colours, the same in every game.
const SOLID: [f32; 4] = [1.0, 0.55, 0.15, 0.28];
const LINE: [f32; 3] = [1.0, 0.62, 0.20];

fn nodes_of(c: &H3Cache, obje: usize) -> Vec<Mat4> {
    let block = || {
        let (n, o) = c.block(c.tag_meta(super::objects::model_of(c, obje)?)? + OFF_MODE_NODES)?;
        c.data().get(o..o + n * NODE_ELEM)
    };
    block().map(|b| node_xforms(b, NODE_ELEM)).unwrap_or_default()
}

pub fn phmo_blocks(c: &H3Cache, obje: usize) -> Option<PhmoBlocks> {
    let pm = c.tag_meta(c.tag_ref_of(c.tag_meta(hlmt_of(c, obje)?)? + OFF_HLMT_PHMO, b"phmo")?)?;
    Some(PhmoBlocks::read(&HALO3, |off, elem| c.block(pm + off).and_then(|(n, o)| c.data().get(o..o + n * elem)).map(<[u8]>::to_vec).unwrap_or_default()))
}

/// What the object is solid with, in model space.
pub fn physics_hull(c: &H3Cache, obje: usize) -> Option<HullGeom> {
    let (bodies, _) = rigid_bodies(&phmo_blocks(c, obje)?, &HALO3, &nodes_of(c, obje));
    let mut out = HullGeom::default();
    for s in bodies.iter().flat_map(|b| &b.shapes) {
        match &s.geom {
            ShapeGeom::Sphere { c, r } => emit_sphere(*c, *r, &Mat4::IDENTITY, &mut out),
            ShapeGeom::Capsule { a, b, r } => emit_pill(*a, *b, *r, &Mat4::IDENTITY, &mut out),
            ShapeGeom::Hull { pts, .. } => hull_triangulate(pts, &Mat4::IDENTITY, &mut out),
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The object's collision model (what bullets and players touch), in model space.
pub fn collision_hull(c: &H3Cache, obje: usize) -> Option<HullGeom> {
    let cm = c.tag_meta(c.tag_ref_of(c.tag_meta(hlmt_of(c, obje)?)? + OFF_HLMT_COLL, b"coll")?)?;
    let (nodes, d) = (nodes_of(c, obje), c.data());
    let rows = |off: usize, size: usize| c.block(off).filter(|&(n, o)| o + n * size <= d.len()).into_iter().flat_map(move |(n, o)| (0..n).map(move |i| o + i * size));
    let mut out = HullGeom::default();
    for bsp in rows(cm + 0x20, 0x10).flat_map(|r| rows(r + 4, 0x28)).flat_map(|p| rows(p + 4, 0x64)) {
        let m = usize::try_from(d.i16_at(bsp)).ok().and_then(|i| nodes.get(i).copied()).unwrap_or(Mat4::IDENTITY);
        let edges: Vec<usize> = rows(bsp + 0x4C, 0xC).collect();
        let base = out.base();
        for v in rows(bsp + 0x58, 0x10) { out.verts.push(m.transform_point3(Vec3::new(d.f32_at(v), d.f32_at(v + 4), d.f32_at(v + 8))).to_array()); }
        for (s, surf) in rows(bsp + 0x40, 0xC).enumerate() {
            if d.u8_at(surf + 0xA) & 0x12 != 0 { continue; } // invisible, invalid
            // walk the edge ring; the surface is on one side of each edge, which gives its vertex and the next edge
            let first = d.u16_at(surf + 2) as usize;
            let (mut ring, mut at) = (Vec::new(), first);
            while let Some(&e) = edges.get(at) {
                let (v, next) = if d.u16_at(e + 8) as usize == s { (d.u16_at(e), d.u16_at(e + 4)) } else { (d.u16_at(e + 2), d.u16_at(e + 6)) };
                ring.push(base + v as u32);
                at = next as usize;
                if at == first || ring.len() > 256 { break; }
            }
            for k in 1..ring.len().saturating_sub(1) {
                if ring.iter().all(|&v| (v as usize) < out.verts.len()) { out.push_tri(ring[0], ring[k], ring[k + 1]); }
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The shape that stands in for an object with nothing to see: collision first (what players stand
/// on), then physics, if it has any size. Effect and sound scenery are never solid.
pub fn hidden_hull(c: &H3Cache, obje: usize) -> Option<H3ModelGeom> {
    let h = collision_hull(c, obje).or_else(|| physics_hull(c, obje)).filter(|h| h.extent() > HULL_MIN)?;
    let (min, max) = h.bounds()?;
    let verts = h.verts.iter().map(|&pos| MeshVertex { pos, ..Default::default() }).collect();
    Some(H3ModelGeom { name: format!("{} (physics)", c.tag_name(obje)), materials: Vec::new(), meshes: vec![H3GeomMesh { verts, indices: h.indices, parts: Vec::new() }], min, max })
}

/// Does the hull stand in for the render model `g` (None = no model)? Only when there is nothing to see:
/// no visible part, or a leftover speck far smaller than the solid.
pub fn stands_in(tex: &mut super::scene::TexCtx, g: Option<&H3ModelGeom>, hull: &H3ModelGeom) -> bool {
    let Some(g) = g else { return true };
    let size = |g: &H3ModelGeom| (g.max - g.min).max_element();
    !super::scene::has_visible_part(tex, g) || (size(g) < HULL_MIN && size(hull) > 2.0 * size(g))
}

/// The overlay's volume triangles and outline segments.
#[derive(Default)]
pub struct Overlay {
    pub tris: Vec<([f32; 3], [f32; 4])>,
    pub lines: Vec<([f32; 3], [f32; 3], [f32; 3])>,
}

impl Overlay {
    /// The volumes as one translucent mesh (the palette preview, which has no overlay pass).
    pub fn preview_mesh(&self, mr: &hms_render::MeshRenderer, device: &eframe::wgpu::Device, queue: &eframe::wgpu::Queue) -> Option<hms_render::GpuMesh> {
        let verts: Vec<MeshVertex> = self.tris.chunks_exact(3).flat_map(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(t[k].0));
            let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
            [a, b, c].map(|p| MeshVertex { pos: p.to_array(), normal, color: [SOLID[0], SOLID[1], SOLID[2], 0.5], ..Default::default() })
        }).collect();
        let idx: Vec<u32> = (0..verts.len() as u32).collect();
        (!idx.is_empty()).then(|| super::scene::upload_part(mr, device, queue, &verts, &idx, &[Mat4::IDENTITY], None))
    }
    pub fn add(&mut self, g: &H3ModelGeom, m: &Mat4) {
        for t in g.meshes.iter().flat_map(|k| k.indices.chunks_exact(3).map(move |t| [0, 1, 2].map(|i| m.transform_point3(Vec3::from(k.verts[t[i] as usize].pos)).to_array()))) {
            self.tris.extend(t.map(|p| (p, SOLID)));
            self.lines.extend([(t[0], t[1], LINE), (t[1], t[2], LINE), (t[2], t[0], LINE)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::cache::installed_caches;
    use super::super::palette::palette;
    use super::*;

    fn size(h: &HullGeom) -> Vec3 { h.bounds().map_or(Vec3::ZERO, |(a, b)| b - a) }

    /// The tag's own numbers and the render model both say whether the shapes were read right: every
    /// polyhedron fills the box stored beside it, and the hulls of the palette's structures are the
    /// size of what is drawn.
    #[test]
    fn hulls_match_the_stored_boxes_and_the_drawn_models() {
        let (mut polys, mut worst, mut bad) = (0, 0.0f32, Vec::new());
        let (mut n, mut near) = ([0; 2], [0; 2]);
        for p in installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            for it in palette(&c) {
                if let Some(b) = phmo_blocks(&c, it.tag) {
                    let f = |d: &[u8], o: usize| f32::from_le_bytes(d[o..o + 4].try_into().unwrap());
                    let mut at = 0;
                    for e in b.polyhedra.chunks_exact(HALO3.poly_elem) {
                        let (fv, nv) = (e[0x78] as usize, e[0x80] as usize);
                        let pts = (0..nv).map(|k| { let o = (at + k / 4) * 0x30 + (k % 4) * 4; Vec3::new(f(&b.four_vectors, o), f(&b.four_vectors, o + 0x10), f(&b.four_vectors, o + 0x20)) });
                        let (lo, hi) = pts.fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
                        let (half, mid) = (Vec3::new(f(e, 0x50), f(e, 0x54), f(e, 0x58)), Vec3::new(f(e, 0x60), f(e, 0x64), f(e, 0x68)));
                        worst = worst.max(((hi - lo) * 0.5 - half).abs().max_element()).max(((hi + lo) * 0.5 - mid).abs().max_element());
                        at += fv; polys += 1;
                    }
                    assert_eq!(at * 0x30, b.four_vectors.len(), "{}: the vertex pool is not used up", it.name);
                }
                let Some(g) = it.mode_tag.filter(|_| it.block == 3).and_then(|m| super::super::scene::decode_model_geom(&c, m).ok()) else { continue };
                for (k, h) in [collision_hull(&c, it.tag), physics_hull(&c, it.tag)].into_iter().enumerate() {
                    let Some(h) = h else { continue };
                    n[k] += 1;
                    let (a, b) = (size(&h), g.max - g.min);
                    if (a - b).abs().max_element() < 0.15 * b.max_element() + 0.1 { near[k] += 1 } else { bad.push(format!("{} {} {a:.2} drawn {b:.2}", ["coll", "phmo"][k], it.name)) }
                }
            }
        }
        if n[0] + n[1] == 0 { return; } // no Halo 3 installed
        println!("{polys} polyhedra, worst {worst:.4}; {near:?} of {n:?} structure hulls (coll, phmo) are the drawn size");
        bad.sort(); bad.dedup();
        for b in &bad { println!("  {b}"); }
        assert!(worst < 0.03, "a polyhedron misses its stored box by {worst}");
        assert!((0..2).all(|k| near[k] * 10 >= n[k] * 9), "{near:?} of {n:?}");
    }

    /// Lists what the palette holds with nothing (or next to nothing) to see.
    #[test]
    #[ignore]
    fn list_small_models() {
        for p in installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            println!("== {}", p.file_stem().unwrap().to_string_lossy());
            for it in palette(&c).into_iter().filter(|i| !matches!(c.tag_class(i.tag).as_ref(), Some(b"efsc" | b"ssce"))) {
                let ext = it.mode_tag.and_then(|m| super::super::scene::decode_model_geom(&c, m).ok()).map_or(0.0, |g| (g.max - g.min).max_element());
                let sz = |h: Option<HullGeom>| h.map_or("-".into(), |h| format!("{:.2}", size(&h)));
                let small = ext < 0.25 || c.tag_name(it.tag).contains("invis") || c.tag_name(it.tag).contains("block");
                if small { println!("{:<34} cat {:<2} ext {ext:.2} coll {} phmo {} {}", it.name, it.block, sz(collision_hull(&c, it.tag)), sz(physics_hull(&c, it.tag)), c.tag_name(it.tag)); }
            }
        }
    }
}

