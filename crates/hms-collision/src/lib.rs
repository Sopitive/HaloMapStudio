//! hms-collision: the collision half of building a Reach level natively.
//!
//! * [`mopp`]  -- the Havok MOPP bytecode the engine's `c_environment_mopp_bv_tree_shape` runs:
//!   faithful interpreters (AABB and sphere VMs, from the decompiled runtime VM), a structural
//!   walker and an encoder.
//! * [`bsp`]   -- triangles + materials -> the engine's `global_collision_bsp`
//!   (planes, bsp3d nodes, leaves, bsp2d, surfaces, edges, vertices), its serialiser in the
//!   small and large resource formats, and a reference engine-faithful ray/point query.
//!
//! Evidence and labels: `research/new-maps/13-collision-mopp-encoder.md`.
//! No code from other community tools or from Havok is used; the byte formats come from the
//! game's own runtime code (decompiled) and shipped data.
pub mod bsp;
pub mod mopp;
pub mod physics;
