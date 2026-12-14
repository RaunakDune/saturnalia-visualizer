use std::collections::HashMap;
use glam::Vec3;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ParticleVertex {
    pub position: [f32; 3],
}

pub struct LodMeshSlice {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
}

pub struct ParticleLodMeshes {
    pub vertices: Vec<ParticleVertex>,
    pub indices: Vec<u32>,
    /// LOD 0: Subdiv-2 icosphere (320 tris) for close-up craggy boulders
    /// LOD 1: Subdiv-1 icosphere (80 tris) for medium ice chunks
    /// LOD 2: Subdiv-0 icosahedron (20 tris) for distant sparkling boulders
    pub lods: [LodMeshSlice; 3],
}

fn build_icosphere(subdivisions: u32) -> (Vec<Vec3>, Vec<u32>) {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw_verts = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ];

    let mut verts: Vec<Vec3> = raw_verts.iter().map(|v| v.normalize()).collect();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdivisions {
        let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);

        let mut get_mid = |a: u32, b: u32, verts: &mut Vec<Vec3>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let mid = (verts[a as usize] + verts[b as usize]).normalize();
            let idx = verts.len() as u32;
            verts.push(mid);
            mid_cache.insert(key, idx);
            idx
        };

        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let mut indices = Vec::with_capacity(tris.len() * 3);
    for [a, b, c] in tris {
        indices.push(a);
        indices.push(b);
        indices.push(c);
    }
    (verts, indices)
}

pub fn build_particle_lod_meshes() -> ParticleLodMeshes {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    let subdivs = [2u32, 1u32, 0u32];
    let mut slices = Vec::with_capacity(3);

    for s in subdivs {
        let base_vertex = vertices.len() as i32;
        let first_index = indices.len() as u32;
        let (v, idx) = build_icosphere(s);
        for p in v {
            vertices.push(ParticleVertex {
                position: p.to_array(),
            });
        }
        let index_count = idx.len() as u32;
        indices.extend(idx);
        slices.push(LodMeshSlice {
            first_index,
            index_count,
            base_vertex,
        });
    }

    let [l0, l1, l2]: [LodMeshSlice; 3] = slices.try_into().ok().unwrap();
    ParticleLodMeshes {
        vertices,
        indices,
        lods: [l0, l1, l2],
    }
}
