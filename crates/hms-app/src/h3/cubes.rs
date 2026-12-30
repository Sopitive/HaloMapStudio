//! The environment cubes of a Halo 3 map: every structure BSP has a group of baked cubes (scenario BSP element
//! +0x48) and every cluster lists the ones it uses with the point each was taken from (sbsp cluster +0x10C:
//! point3, scenario cubemap index, image index). A material with a dynamic environment map reflects the
//! nearest of them; one with its own `environment_map` reflects that.
//!
//! The engine blends the two nearest for a moving object; one cube per draw is bound here.

use glam::Vec3;

use super::cache::H3Cache;
use crate::h4::cache::ByteRead;

const SCNR_BSPS: usize = 0x18;
const SCNR_BSP_ELEM: usize = 0x6C;
const SCNR_BSP_CUBES: usize = 0x48;
const CLUSTER_CUBES: usize = 0x10C;

struct Cluster { min: Vec3, max: Vec3, cubes: Vec<(Vec3, usize)> }
struct Bsp { sbsp: usize, group: usize, clusters: Vec<Cluster> }

/// Every baked cube of the map, by BSP and cluster.
pub(super) struct Rooms(Vec<Bsp>);

impl Rooms {
    pub(super) fn load(c: &H3Cache) -> Rooms {
        let d = c.data();
        let mut out = Vec::new();
        let bsps = c.find_tags(b"scnr").first().and_then(|t| c.tag_meta(*t)).and_then(|m| c.block(m + SCNR_BSPS));
        for e in bsps.into_iter().flat_map(|(n, o)| (0..n).map(move |i| o + i * SCNR_BSP_ELEM)) {
            let (Some(sbsp), Some(group)) = (c.tag_ref_of(e, b"sbsp"), c.tag_ref_of(e + SCNR_BSP_CUBES, b"bitm")) else { continue };
            let Some((n, o)) = c.tag_meta(sbsp).and_then(|m| c.block(m + super::geometry::OFF_SBSP_CLUSTERS)) else { continue };
            let clusters = (0..n).map(|i| {
                let k = o + i * super::geometry::CLUSTER_ELEM;
                let f = |x: usize| d.f32_at(k + x);
                let cubes = c.block(k + CLUSTER_CUBES).map(|(n, q)| (0..n).filter_map(|j| {
                    let q = q + j * 0x10;
                    Some((Vec3::new(d.f32_at(q), d.f32_at(q + 4), d.f32_at(q + 8)), usize::try_from(d.i16_at(q + 0xE)).ok()?))
                }).collect()).unwrap_or_default();
                Cluster { min: Vec3::new(f(0), f(8), f(0x10)), max: Vec3::new(f(4), f(0xC), f(0x14)), cubes }
            }).collect();
            out.push(Bsp { sbsp, group, clusters });
        }
        Rooms(out)
    }

    /// The cube for a surface at `p` as (bitmap group, image): the nearest one of `cluster` when the surface
    /// belongs to one, else of the smallest cluster around the point, else of the whole map.
    pub(super) fn nearest(&self, p: Vec3, cluster: Option<(usize, usize)>) -> Option<(usize, usize)> {
        let near = |it: &mut dyn Iterator<Item = (usize, &(Vec3, usize))>| it.min_by(|a, b| a.1.0.distance_squared(p).total_cmp(&b.1.0.distance_squared(p))).map(|(g, c)| (g, c.1));
        let of = |g: usize, c: &Cluster| near(&mut c.cubes.iter().map(|x| (g, x)));
        if let Some((sbsp, k)) = cluster {
            if let Some(v) = self.0.iter().find(|b| b.sbsp == sbsp).and_then(|b| of(b.group, b.clusters.get(k)?)) { return Some(v); }
        }
        let size = |c: &Cluster| { let e = c.max - c.min; e.x * e.y * e.z };
        self.0.iter().flat_map(|b| b.clusters.iter().map(move |c| (b.group, c)))
            .filter(|(_, c)| !c.cubes.is_empty() && p.cmpge(c.min).all() && p.cmple(c.max).all())
            .min_by(|a, b| size(a.1).total_cmp(&size(b.1))).and_then(|(g, c)| of(g, c))
            .or_else(|| near(&mut self.0.iter().flat_map(|b| b.clusters.iter().flat_map(move |c| c.cubes.iter().map(move |x| (b.group, x))))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Every multiplayer map's clusters name cubes that exist, decode, and hold light; the nearest one to a
    /// cube's own point is that cube.
    #[test]
    fn every_cluster_cube_decodes() {
        let Some(dir) = crate::h3::cache::maps_dir() else { return };
        let mut seen = 0;
        for map in ["guardian", "shrine", "snowbound", "sidewinder"] {
            let Ok(c) = H3Cache::open(&dir.join(format!("{map}.map"))) else { continue };
            let r = Rooms::load(&c);
            assert!(!r.0.is_empty(), "{map}: no baked cubes");
            for b in &r.0 { for (k, cl) in b.clusters.iter().enumerate() { for (p, image) in &cl.cubes {
                let (i, f) = crate::h3::bitmaps::cube_faces(&c, b.group, *image).unwrap_or_else(|| panic!("{map}: image {image}"));
                assert_eq!(f.len(), i.levels as usize * 6);
                assert_eq!(r.nearest(*p, Some((b.sbsp, k))).map(|v| v.0), Some(b.group));
                seen += 1;
            } } }
        }
        assert!(seen > 100 || !dir.join("guardian.map").is_file(), "{seen}");
    }
}
