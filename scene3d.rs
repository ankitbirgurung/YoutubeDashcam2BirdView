//! Tesla-style 3D view: detections and road/lane masks are lifted into metres
//! using the depth map, then redrawn from a virtual camera (no ego car).

use super::*;

#[path = "vehicles.rs"]
mod vehicles;

// ── Knobs: change these to change the look ──────────────────────────────────
const CAM_H: f32 = 2.6;      // virtual eye height in metres
const CAM_BACK: f32 = 2.0;   // metres behind the real camera
const HORIZON: f32 = 0.30;   // horizon position, as a fraction of view height
const VFOV_ZOOM: f32 = 1.0;  // >1 zooms in, <1 goes wider
const NEAR_FILL: f32 = 7.0;  // closer road repeats what is seen at this distance
const FOG_END: f32 = 90.0;   // metres at which things fade into the background

const SKY: [f32; 3] = [228.0, 230.0, 233.0];
const GROUND: [f32; 3] = [208.0, 210.0, 213.0];
const ROAD: [f32; 3] = [243.0, 243.0, 244.0];
const LANE: [f32; 3] = [128.0, 134.0, 142.0];
const GLASS: [f32; 3] = [52.0, 58.0, 68.0];
const TYRE: [f32; 3] = [40.0, 42.0, 46.0];

// ── Lane fitting ────────────────────────────────────────────────────────────
const LANE_WIDTH: f32 = 0.15;          // painted line width, metres
const LANE_Z_MIN: f32 = 1.5;           // ignore ground points nearer than this
const LANE_Z_MAX: f32 = 60.0;          // ignore ground points farther than this
const LANE_BAND: f32 = 1.0;            // z slice used to group lane pixels
const LANE_CLUSTER_GAP: f32 = 0.45;    // x gap that separates two lines in a band
const LANE_MAX_CLUSTER_SPAN: f32 = 1.0; // wider clusters are sideways markings
const LANE_MAX_GAP_BANDS: usize = 6;   // bridge dashed-line gaps up to ~6 m
const LANE_MIN_LEN: f32 = 5.0;         // shorter groups are arrows / clutter
const LANE_MAX_AGE: u32 = 5;           // frames a missing line lingers
const LANE_SMOOTH_ALPHA: f32 = 0.30;   // temporal smoothing (new weight)
const LANE_FIT_ZC: f32 = 15.0;         // shared polynomial basis centre
const LANE_FIT_SCALE: f32 = 15.0;      // shared polynomial basis scale

/// A smooth lane line x = f(z) in ground metres, fitted as a quadratic in
/// t = (z - LANE_FIT_ZC) / LANE_FIT_SCALE.
#[derive(Clone, Copy)]
struct LaneCurve {
    c: [f32; 3],
    z0: f32,
    z1: f32,
    age: u32,
}

impl LaneCurve {
    fn x_at(&self, z: f32) -> f32 {
        let t = (z - LANE_FIT_ZC) / LANE_FIT_SCALE;
        self.c[0] + t * (self.c[1] + t * self.c[2])
    }
}

/// Smoothed state so the scene does not jitter from frame to frame.
struct Memory {
    horizon: f32,                 // real camera horizon row
    height: f32,                  // real camera height, metres
    objs: Vec<(u32, f32, f32)>,   // id, x, z
    lanes: Vec<LaneCurve>,        // temporally averaged lane lines
}
static MEMORY: std::sync::Mutex<Memory> =
    std::sync::Mutex::new(Memory { horizon: 0.0, height: 1.5, objs: Vec::new(), lanes: Vec::new() });
static LAST_VEHICLE_DUMP: std::sync::Mutex<Option<std::time::Instant>> =
    std::sync::Mutex::new(None);

struct View<'a> {
    out: &'a mut [u8],
    w: usize,
    h: usize,
    f: f32,
    hv: f32,
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}
fn shade(c: [f32; 3], k: f32) -> [f32; 3] {
    c.map(|v| (v * k).min(255.0))
}
fn fog(c: [f32; 3], z: f32) -> [f32; 3] {
    mix(c, SKY, ((z - 20.0) / (FOG_END - 20.0)).clamp(0.0, 0.85))
}

impl View<'_> {
    /// World (x right, y up, z ahead) to screen.
    fn project(&self, p: [f32; 3]) -> (f32, f32) {
        let d = (p[2] + CAM_BACK).max(0.5);
        (self.w as f32 * 0.5 + p[0] * self.f / d, self.hv + (CAM_H - p[1]) * self.f / d)
    }

    fn blend(&mut self, x: usize, y: usize, c: [f32; 3], a: f32) {
        let i = (y * self.w + x) * 4;
        for k in 0..3 {
            self.out[i + k] = (self.out[i + k] as f32 * (1.0 - a) + c[k] * a) as u8;
        }
        self.out[i + 3] = 255;
    }

    /// Fill a convex polygon given in world coordinates.
    fn poly(&mut self, pts: &[[f32; 3]], c: [f32; 3]) {
        let s: Vec<(f32, f32)> = pts.iter().map(|&p| self.project(p)).collect();
        let c = fog(c, pts.iter().map(|p| p[2]).sum::<f32>() / pts.len() as f32);
        let top = s.iter().map(|p| p.1).fold(f32::MAX, f32::min).max(0.0) as usize;
        let bot = s.iter().map(|p| p.1).fold(f32::MIN, f32::max).min(self.h as f32) as usize;
        for y in top..bot {
            let yc = y as f32 + 0.5;
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for i in 0..s.len() {
                let (a, b) = (s[i], s[(i + 1) % s.len()]);
                if (a.1 <= yc) != (b.1 <= yc) {
                    let x = a.0 + (yc - a.1) / (b.1 - a.1) * (b.0 - a.0);
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
            for x in lo.max(0.0) as usize..hi.clamp(0.0, self.w as f32) as usize {
                self.blend(x, y, c, 1.0);
            }
        }
    }

    /// Soft contact shadow on the ground.
    fn shadow(&mut self, x: f32, z: f32, rx: f32, rz: f32) {
        let (_, far) = self.project([x, 0.0, z + rz]);
        let (l, _) = self.project([x - rx, 0.0, z]);
        let (_, near) = self.project([x, 0.0, z - rz]);
        let (cx, _) = self.project([x, 0.0, z]);
        let half = (cx - l).abs().max(1.0) * 1.15;
        let (cy, ry) = ((near + far) * 0.5, ((near - far) * 0.5).max(2.0));
        for y in (cy - ry).max(0.0) as usize..(cy + ry).clamp(0.0, self.h as f32) as usize {
            for px in (cx - half).max(0.0) as usize..(cx + half).clamp(0.0, self.w as f32) as usize {
                let d = ((px as f32 - cx) / half).powi(2) + ((y as f32 - cy) / ry).powi(2);
                if d < 1.0 {
                    self.blend(px, y, [60.0, 64.0, 72.0], 0.38 * (1.0 - d));
                }
            }
        }
    }

    /// A box whose roof can be narrower and shorter than its base.
    /// `base`/`roof` are (half width, near z, far z, y).
    fn solid(&mut self, x: f32, base: [f32; 4], roof: [f32; 4], side: [f32; 3], end: [f32; 3], top: [f32; 3]) {
        let [bw, bn, bf, by] = base;
        let [tw, tn, tf, ty] = roof;
        // Only the sides facing the viewer are drawn.
        if x - bw > 0.0 {
            self.poly(&[[x - bw, by, bn], [x - bw, by, bf], [x - tw, ty, tf], [x - tw, ty, tn]], shade(side, 0.82));
        }
        if x + bw < 0.0 {
            self.poly(&[[x + bw, by, bn], [x + bw, by, bf], [x + tw, ty, tf], [x + tw, ty, tn]], shade(side, 0.82));
        }
        if ty < CAM_H {
            self.poly(&[[x - tw, ty, tn], [x + tw, ty, tn], [x + tw, ty, tf], [x - tw, ty, tf]], top);
        }
        self.poly(&[[x - bw, by, bn], [x + bw, by, bn], [x + tw, ty, tn], [x - tw, ty, tn]], end);
    }

    fn person(&mut self, x: f32, z: f32, c: [f32; 3]) {
        self.shadow(x, z, 0.45, 0.45);
        for dx in [-0.13, 0.13] {
            self.solid(x + dx, [0.09, z, z + 0.18, 0.0], [0.1, z, z + 0.18, 0.8], shade(c, 0.7), shade(c, 0.75), c);
        }
        self.solid(x, [0.22, z, z + 0.25, 0.8], [0.29, z, z + 0.25, 1.42], c, c, shade(c, 1.15));
        let head: Vec<[f32; 3]> = (0..12)
            .map(|i| {
                let a = i as f32 * std::f32::consts::TAU / 12.0;
                [x + 0.17 * a.cos(), 1.66 + 0.19 * a.sin(), z]
            })
            .collect();
        self.poly(&head, shade(c, 1.1));
    }
}

/// Learn the real camera's horizon and height from road depth
/// (on flat ground, 1/z grows linearly with the image row).
fn fit_ground(mem: &mut Memory, depth: &[f32], road: &[bool], w: usize, h: usize, sf: f32) {
    let (mut n, mut sv, mut si, mut svv, mut svi) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    for y in (h / 2..h).step_by(4) {
        for x in (w / 4..w * 3 / 4).step_by(8) {
            let z = depth[y * w + x];
            if road[y * w + x] && z > 2.0 && z < 40.0 {
                let (v, i) = (y as f64, 1.0 / z as f64);
                n += 1.0;
                sv += v;
                si += i;
                svv += v * v;
                svi += v * i;
            }
        }
    }
    let den = n * svv - sv * sv;
    if n < 60.0 || den <= 0.0 {
        return;
    }
    let a = (n * svi - sv * si) / den;
    if a <= 0.0 {
        return;
    }
    let b = (si - a * sv) / n;
    let hz = ((-b / a) as f32).clamp(h as f32 * 0.25, h as f32 * 0.75);
    let ht = ((1.0 / (a * sf as f64)) as f32).clamp(0.8, 3.5);
    mem.horizon += 0.15 * (hz - mem.horizon);
    mem.height += 0.15 * (ht - mem.height);
}

/// Least-squares quadratic x(z) in the shared polynomial basis.
fn fit_poly(pts: &[(f32, f32)]) -> Option<[f32; 3]> {
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for &(z, x) in pts {
        let t = ((z - LANE_FIT_ZC) / LANE_FIT_SCALE) as f64;
        let v = [1.0, t, t * t];
        let xf = x as f64;
        for i in 0..3 {
            b[i] += v[i] * xf;
            for j in 0..3 {
                a[i][j] += v[i] * v[j];
            }
        }
    }
    // Mild ridge on the quadratic term keeps short noisy tracks straight-ish.
    let n = pts.len() as f64;
    a[2][2] += n * 1e-3;
    // Solve the 3×3 normal equations with partial pivoting.
    for col in 0..3 {
        let mut piv = col;
        for r in col + 1..3 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-9 {
            return None;
        }
        if piv != col {
            a.swap(piv, col);
            b.swap(piv, col);
        }
        let d = a[col][col];
        for j in col..3 {
            a[col][j] /= d;
        }
        b[col] /= d;
        for r in 0..3 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f != 0.0 {
                for j in col..3 {
                    a[r][j] -= f * a[col][j];
                }
                b[r] -= f * b[col];
            }
        }
    }
    Some([b[0] as f32, b[1] as f32, b[2] as f32])
}

/// Lift lane-mask pixels onto the ground plane, group them into lines and fit
/// a smooth curve to each. Short or sideways groups (arrows, crosswalks) are
/// discarded.
fn fit_lanes(
    lane: &[bool],
    depth: &[f32],
    filter: ClassFilter,
    w: usize,
    h: usize,
    shz: f32,
    sh: f32,
    sf: f32,
) -> Vec<LaneCurve> {
    if w == 0 || h == 0 || lane.len() < w * h || !sh.is_finite() || sh <= 0.0
        || !sf.is_finite() || sf <= 0.0
    {
        return Vec::new();
    }
    let z_max = filter.depth_far.min(LANE_Z_MAX).max(LANE_Z_MIN + LANE_BAND);
    let n_bands = (((z_max - LANE_Z_MIN) / LANE_BAND).ceil() as usize).max(1);
    let mut bands: Vec<Vec<(f32, f32)>> = vec![Vec::new(); n_bands];
    let y_start = (shz.ceil() as usize).saturating_add(1).min(h);
    for y in y_start..h {
        let dy = y as f32 + 0.5 - shz;
        if dy <= 0.5 {
            continue;
        }
        let z = sf * sh / dy;
        if z < LANE_Z_MIN || z > z_max {
            continue;
        }
        let band = (((z - LANE_Z_MIN) / LANE_BAND) as usize).min(n_bands - 1);
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            if !lane[i] || depth.get(i).map_or(false, |d| !d.is_finite()) {
                continue;
            }
            let wx = (x as f32 + 0.5 - w as f32 * 0.5) * z / sf;
            if wx.abs() > 15.0 {
                continue;
            }
            bands[band].push((wx, z));
        }
    }

    // Split each z band into x clusters; a wide cluster is a crosswise marking.
    let mut clusters_by_band: Vec<Vec<(f32, f32)>> = Vec::with_capacity(n_bands);
    for pts in &mut bands {
        if pts.is_empty() {
            clusters_by_band.push(Vec::new());
            continue;
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut clusters = Vec::new();
        let mut start = 0;
        for i in 1..=pts.len() {
            if i == pts.len() || pts[i].0 - pts[i - 1].0 > LANE_CLUSTER_GAP {
                let slice = &pts[start..i];
                let span = slice[slice.len() - 1].0 - slice[0].0;
                if slice.len() >= 2 && span <= LANE_MAX_CLUSTER_SPAN {
                    let mut sx = 0.0;
                    let mut sz = 0.0;
                    for &(px, pz) in slice {
                        sx += px;
                        sz += pz;
                    }
                    let n = slice.len() as f32;
                    clusters.push((sz / n, sx / n)); // (z, x)
                }
                start = i;
            }
        }
        clusters_by_band.push(clusters);
    }

    // Link clusters across neighbouring bands into continuous line tracks.
    struct Track {
        pts: Vec<(f32, f32)>, // (z, x)
        last_band: usize,
        slope: f32,
    }
    let mut tracks: Vec<Track> = Vec::new();
    for (b, clusters) in clusters_by_band.iter().enumerate() {
        for &(cz, cx) in clusters {
            let mut best: Option<(usize, f32)> = None;
            for (ti, tr) in tracks.iter().enumerate() {
                if tr.last_band >= b {
                    continue;
                }
                let gap = b - tr.last_band;
                if gap > LANE_MAX_GAP_BANDS {
                    continue;
                }
                let Some(&(lz, lx)) = tr.pts.last() else { continue };
                let dz = cz - lz;
                if dz <= 0.0 {
                    continue;
                }
                let pred = lx + tr.slope * dz;
                let tol = 0.55 + 0.12 * gap as f32;
                let dist = (pred - cx).abs();
                if dist <= tol && best.map_or(true, |(_, bd)| dist < bd) {
                    best = Some((ti, dist));
                }
            }
            if let Some((ti, _)) = best {
                let tr = &mut tracks[ti];
                if let Some(&(lz, lx)) = tr.pts.last() {
                    let dz = cz - lz;
                    if dz > 0.1 {
                        let s = ((cx - lx) / dz).clamp(-0.6, 0.6);
                        tr.slope = tr.slope * 0.5 + s * 0.5;
                    }
                }
                tr.pts.push((cz, cx));
                tr.last_band = b;
            } else {
                tracks.push(Track { pts: vec![(cz, cx)], last_band: b, slope: 0.0 });
            }
        }
    }

    let mut curves = Vec::new();
    for tr in tracks {
        if tr.pts.len() < 4 {
            continue;
        }
        let (mut zmin, mut zmax, mut xmin, mut xmax) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &(z, x) in &tr.pts {
            zmin = zmin.min(z);
            zmax = zmax.max(z);
            xmin = xmin.min(x);
            xmax = xmax.max(x);
        }
        let zspan = zmax - zmin;
        let xspan = xmax - xmin;
        // Drop short blobs (arrows) and mostly sideways ones (crosswalks).
        if zspan < LANE_MIN_LEN || xspan > 0.8 * zspan || xspan > 12.0 {
            continue;
        }
        if let Some(c) = fit_poly(&tr.pts) {
            curves.push(LaneCurve { c, z0: zmin, z1: zmax, age: 0 });
        }
    }
    curves
}

/// Average fresh fits with the previous frame's curves and let missing lines
/// coast for a few frames so they do not flicker.
fn smooth_lanes(prev: &mut Vec<LaneCurve>, fresh: Vec<LaneCurve>) {
    let mut used = vec![false; prev.len()];
    let mut next = Vec::with_capacity(fresh.len().max(prev.len()));
    for nc in fresh {
        let mut best: Option<(usize, f32)> = None;
        for (i, oc) in prev.iter().enumerate() {
            if used[i] {
                continue;
            }
            let lo = nc.z0.max(oc.z0);
            let hi = nc.z1.min(oc.z1);
            if hi - lo < 0.5 {
                continue;
            }
            let probe = 12.0f32.clamp(lo, hi);
            let dist = (nc.x_at(probe) - oc.x_at(probe)).abs();
            if dist < 0.9 && best.map_or(true, |(_, bd)| dist < bd) {
                best = Some((i, dist));
            }
        }
        if let Some((i, _)) = best {
            used[i] = true;
            let oc = prev[i];
            let a = LANE_SMOOTH_ALPHA;
            next.push(LaneCurve {
                c: std::array::from_fn(|k| oc.c[k] + a * (nc.c[k] - oc.c[k])),
                z0: oc.z0 + a * (nc.z0 - oc.z0),
                z1: oc.z1 + a * (nc.z1 - oc.z1),
                age: 0,
            });
        } else {
            next.push(nc);
        }
    }
    for (i, oc) in prev.iter().enumerate() {
        if used[i] {
            continue;
        }
        let mut aged = *oc;
        aged.age += 1;
        if aged.age <= LANE_MAX_AGE {
            next.push(aged);
        }
    }
    *prev = next;
}

pub fn render(out: &mut [u8], depth: &[f32], scene: &FsdScene, fw: u32, fh: u32, filter: ClassFilter) {
    let (w, h) = (fw as usize, fh as usize);
    let sf = 0.5 * fw as f32 / (HFOV_DEG.to_radians() * 0.5).tan();
    let mut mem = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if mem.horizon <= 0.0 || mem.horizon > fh as f32 {
        mem.horizon = fh as f32 * 0.5;
    }
    fit_ground(&mut mem, depth, &scene.road, w, h, sf);
    let (shz, sh) = (mem.horizon, mem.height);
    let lane_curves = if filter.road {
        let fresh = fit_lanes(&scene.lane, depth, filter, w, h, shz, sh, sf);
        smooth_lanes(&mut mem.lanes, fresh);
        mem.lanes.clone()
    } else {
        mem.lanes.clear();
        Vec::new()
    };

    let mut view = View { out, w, h, f: sf * VFOV_ZOOM, hv: fh as f32 * HORIZON };

    // 1. Ground: for every screen pixel, find the matching spot in the masks.
    let z_fill = (sf * sh / (fh as f32 - 1.0 - shz).max(1.0)).max(NEAR_FILL);
    let mut row = vec![0u8; w]; // 0 ground, 1 road / lane
    let mut lane_a = vec![0f32; w];
    let mut spans: Vec<(f32, f32)> = Vec::with_capacity(lane_curves.len());
    for y in 0..h {
        let below = y as f32 + 0.5 - view.hv;
        if below <= 0.0 {
            for x in 0..w {
                view.blend(x, y, SKY, 1.0);
            }
            continue;
        }
        let d = view.f * CAM_H / below;
        let z = d - CAM_BACK;
        let zs = z.max(z_fill);
        let v = (shz + sf * sh / zs) as usize;
        let px_w = d / view.f;
        spans.clear();
        if filter.road && z <= filter.depth_far {
            let half = (LANE_WIDTH * 0.5).max(0.55 * px_w);
            for c in &lane_curves {
                if z > c.z1 {
                    continue;
                }
                let ze = z.clamp(c.z0, c.z1);
                spans.push((c.x_at(ze), half));
            }
        }
        for x in 0..w {
            let wx = (x as f32 - w as f32 * 0.5) * d / view.f;
            let u = fw as f32 * 0.5 + sf * wx / zs;
            let in_frame = v < h && u >= 0.0 && u < fw as f32;
            let mut cov = 0.0f32;
            if filter.road && z <= filter.depth_far {
                for &(cx, half) in &spans {
                    let c = ((half - (wx - cx).abs()) / px_w + 0.5).clamp(0.0, 1.0);
                    if c > cov {
                        cov = c;
                    }
                }
            }
            let road_here = filter.road
                && z <= filter.depth_far
                && in_frame
                && scene.road[v * w + u as usize];
            lane_a[x] = cov;
            row[x] = if road_here || cov > 0.0 { 1 } else { 0 };
        }
        // Fill gaps left where cars hide the road.
        let first = row.iter().position(|&c| c > 0);
        let last = row.iter().rposition(|&c| c > 0);
        for x in 0..w {
            let inside = matches!((first, last), (Some(a), Some(b)) if x >= a && x <= b);
            let base = if inside { ROAD } else { GROUND };
            let c = mix(base, LANE, lane_a[x]);
            view.blend(x, y, fog(c, z), 1.0);
        }
    }

    // 2. Objects: place in metres, smooth per track, draw far to near.
    let dump_vehicles = if std::env::var_os("V2T_DUMP").is_some() {
        let mut last = LAST_VEHICLE_DUMP.lock().unwrap_or_else(|e| e.into_inner());
        if last.map_or(true, |t| t.elapsed().as_secs_f32() >= 1.0) {
            *last = Some(std::time::Instant::now());
            true
        } else {
            false
        }
    } else {
        false
    };
    let mut objs = Vec::new();
    let mut seen = Vec::new();
    for (idx, td) in scene.boxes.iter().enumerate() {
        if td.age > 1 {
            continue;
        }
        let d = &td.det;
        let group = yolo_group(d.cls);
        let wanted = match group {
            ObjClass::Vehicle => filter.vehicles,
            ObjClass::Moto => filter.motos,
            ObjClass::Person => filter.persons,
            ObjClass::Other => false,
        };
        let Some(b) = blob_from_det(d, depth, fw, fh, filter).filter(|_| wanted) else {
            continue;
        };
        let depth_z = b.z;
        let mut z = depth_z;
        if group == ObjClass::Vehicle {
            // Guard against a far vehicle whose depth leaks onto nearer
            // geometry: compare with the distance implied by its box height.
            let real_h = if d.cls == 2 { 1.5 } else { 3.0 }; // car vs bus/truck
            let box_h = (d.y1 - d.y0).max(1e-3);
            let z_size = sf * real_h / box_h;
            let touches_edge = d.y0 <= 0.5 || d.y1 >= fh as f32 - 0.5;
            if !touches_edge && z < 0.6 * z_size {
                z = z_size;
            }
            if dump_vehicles {
                println!(
                    "VEH id={} score={:.2} box=({:.0},{:.0},{:.0},{:.0}) z={:.1} z_size={:.1}",
                    td.id, d.score, d.x0, d.y0, d.x1, d.y1, depth_z, z_size
                );
            }
        }
        let mut x = ((b.x0 + b.x1) * 0.5 - fw as f32 * 0.5) * z / sf;
        if let Some(&(_, px, pz)) = mem.objs.iter().find(|o| o.0 == td.id) {
            x = px + 0.4 * (x - px);
            z = pz + 0.4 * (z - pz);
        }
        seen.push((td.id, x, z));
        let foot_x = ((d.x0 + d.x1) * 0.5).max(0.0) as usize;
        let flow = scene.box_flow.get(idx).copied()
            .filter(|f| *f != Flow::Unknown)
            .or_else(|| lane_side(&scene.lane, fw, fh, foot_x, d.y1.max(0.0) as usize)
                .and_then(|s| scene.side_flow[side_index(s)]))
            .unwrap_or(Flow::Unknown);
        let sideways = (d.x1 - d.x0) > 1.1 * (d.y1 - d.y0);
        // Mono3D yaw gives the true ground-plane heading. KITTI/MonoFlex
        // `theta` is a rotation around the camera y axis: the car's forward
        // vector in (x right, z forward) is (cos theta, -sin theta).
        let yaw = scene.box_yaw.get(idx).copied().flatten();
        let heading = match yaw {
            Some(t) if t.is_finite() => (t.cos(), -t.sin()),
            _ => match flow {
                Flow::Oncoming => (0.0, -1.0),
                _ => (0.0, 1.0),
            },
        };
        objs.push((z, x, group, d.cls, flow, sideways, heading));
    }
    mem.objs = seen;
    objs.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (z, x, group, cls, flow, sideways, heading) in objs {
        match group {
            ObjClass::Vehicle => {
                let paint = match flow {
                    Flow::Same => [96.0, 144.0, 226.0],
                    Flow::Oncoming => [232.0, 148.0, 72.0],
                    Flow::Unknown => [160.0, 165.0, 173.0],
                };
                view.car(x, z, paint, cls == 5 || cls == 7, heading);
            }
            ObjClass::Person => view.person(x, z, [212.0, 72.0, 66.0]),
            ObjClass::Moto => view.moto(x, z, sideways),
            ObjClass::Other => {}
        }
    }
}
