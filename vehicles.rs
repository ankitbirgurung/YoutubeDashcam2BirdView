//! Vehicle models: cars and trucks on four round wheels, and a motorcycle with rider.

use super::*;

const HUB: [f32; 3] = [176.0, 180.0, 188.0];
const BIKE: [f32; 3] = [66.0, 82.0, 112.0];
const RIDER: [f32; 3] = [112.0, 118.0, 130.0];

struct Face {
    pts: Vec<[f32; 3]>,
    color: [f32; 3],
}

fn face_center(pts: &[[f32; 3]]) -> [f32; 3] {
    let n = pts.len().max(1) as f32;
    let mut c = [0.0f32; 3];
    for p in pts {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    [c[0] / n, c[1] / n, c[2] / n]
}

fn push_face(
    faces: &mut Vec<Face>,
    pts: Vec<[f32; 3]>,
    normal: [f32; 3],
    cam: [f32; 3],
    color: [f32; 3],
) {
    let c = face_center(&pts);
    let d = [cam[0] - c[0], cam[1] - c[1], cam[2] - c[2]];
    if normal[0] * d[0] + normal[1] * d[1] + normal[2] * d[2] > 0.0 {
        faces.push(Face { pts, color });
    }
}

impl View<'_> {
    /// Draw a car at `(x, z)` (where `z` is the near edge of the vehicle in
    /// the old axis-aligned model), rotated so its front points along
    /// `heading = (dx, dz)` on the ground plane.
    pub(super) fn car(
        &mut self,
        x: f32,
        z: f32,
        paint: [f32; 3],
        large: bool,
        heading: (f32, f32),
    ) {
        let (hw, len, belt, roof) = if large { (1.2, 7.5, 1.5, 3.0) } else { (0.92, 4.4, 1.0, 1.55) };
        let r = if large { 0.5 } else { 0.36 };
        let (mut fx, mut fz) = heading;
        let h = (fx * fx + fz * fz).sqrt();
        if !h.is_finite() || h < 1e-3 {
            fx = 0.0;
            fz = 1.0;
        } else {
            fx /= h;
            fz /= h;
        }
        // Local right vector on the ground plane.
        let (rx, rz) = (fz, -fx);
        let (cx, cz) = (x, z + len * 0.5);
        // Local (right, up, forward) -> world.
        let p = |w: f32, y: f32, s: f32| -> [f32; 3] {
            [cx + fx * s + rx * w, y, cz + fz * s + rz * w]
        };
        let cam = [0.0f32, CAM_H, -CAM_BACK];
        let l_half = len * 0.6;
        let w_half = hw * 1.25;
        let ex = (fx.abs() * l_half + rx.abs() * w_half).max(0.5);
        let ez = (fz.abs() * l_half + rz.abs() * w_half).max(0.5);
        self.shadow(cx, cz, ex, ez);

        let mut faces: Vec<Face> = Vec::new();

        // A box in local coordinates; only faces turned toward the viewer
        // are kept, and all faces are depth-sorted before drawing.
        let mut add_box = |w0: f32,
                           w1: f32,
                           y0: f32,
                           y1: f32,
                           s0: f32,
                           s1: f32,
                           side_col: [f32; 3],
                           end_col: [f32; 3],
                           top_col: [f32; 3]| {
            let rn = [rx, 0.0, rz];
            let fnv = [fx, 0.0, fz];
            let un = [0.0, 1.0, 0.0];
            // Left (-right) and right (+right).
            push_face(&mut faces, vec![p(w0, y0, s0), p(w0, y0, s1), p(w0, y1, s1), p(w0, y1, s0)], [-rn[0], 0.0, -rn[2]], cam, side_col);
            push_face(&mut faces, vec![p(w1, y0, s0), p(w1, y0, s1), p(w1, y1, s1), p(w1, y1, s0)], rn, cam, side_col);
            // Rear (-forward) and front (+forward).
            push_face(&mut faces, vec![p(w0, y0, s0), p(w1, y0, s0), p(w1, y1, s0), p(w0, y1, s0)], [-fnv[0], 0.0, -fnv[2]], cam, end_col);
            push_face(&mut faces, vec![p(w0, y0, s1), p(w1, y0, s1), p(w1, y1, s1), p(w0, y1, s1)], fnv, cam, end_col);
            // Top.
            push_face(&mut faces, vec![p(w0, y1, s0), p(w1, y1, s0), p(w1, y1, s1), p(w0, y1, s1)], un, cam, top_col);
        };

        // Body.
        add_box(
            -hw, hw, 0.34, belt, -len * 0.5, len * 0.5,
            shade(paint, 0.82), shade(paint, 0.92), shade(paint, 1.12),
        );

        // Cabin: rear gap / front bonnet gap and roof insets.
        let (rear_gap, front_gap, back, screen) = if large {
            (0.1, 0.2, 0.6, 0.45)
        } else {
            (0.5, 1.3, 0.45, 0.6)
        };
        let s_cab_rear = -len * 0.5 + rear_gap;
        let s_cab_front = len * 0.5 - front_gap;
        let cw = hw * 0.92;
        let tw = hw * 0.74;
        let cabin_end = if large { paint } else { GLASS };
        add_box(
            -cw, cw, belt, roof, s_cab_rear, s_cab_front,
            shade(GLASS, 0.82), cabin_end, shade(paint, 1.18),
        );
        // Narrower roof cap above the glasshouse.
        add_box(
            -tw, tw, roof, roof + 0.02, s_cab_rear + back, s_cab_front - screen,
            shade(paint, 1.18), shade(paint, 1.18), shade(paint, 1.24),
        );

        // Front details: grille + headlights on the +forward face.
        let s_front = len * 0.5 + 0.02;
        push_face(
            &mut faces,
            vec![p(-hw * 0.34, belt - 0.42, s_front), p(hw * 0.34, belt - 0.42, s_front),
                 p(hw * 0.34, belt - 0.14, s_front), p(-hw * 0.34, belt - 0.14, s_front)],
            [fx, 0.0, fz], cam, TYRE,
        );
        let s_rear = -len * 0.5 - 0.02;
        for (a, b) in [(-hw * 0.86, -hw * 0.46), (hw * 0.46, hw * 0.86)] {
            let y0 = belt - 0.26;
            let y1 = belt - 0.11;
            push_face(
                &mut faces,
                vec![p(a, y0, s_front), p(b, y0, s_front), p(b, y1, s_front), p(a, y1, s_front)],
                [fx, 0.0, fz], cam, [255.0, 252.0, 225.0],
            );
            push_face(
                &mut faces,
                vec![p(a, y0, s_rear), p(b, y0, s_rear), p(b, y1, s_rear), p(a, y1, s_rear)],
                [-fx, 0.0, -fz], cam, [214.0, 58.0, 52.0],
            );
        }

        // Wheels: short cylinders around the local lateral axis.
        let wheel_s = [-len * 0.5 + r + 0.35, len * 0.5 - r - 0.45];
        const SEGS: usize = 12;
        for sw in [-1.0f32, 1.0] {
            let w_out = sw * (hw + 0.05);
            let w_in = sw * (hw - 0.27);
            for &ws in &wheel_s {
                // Tread.
                for i in 0..SEGS {
                    let a0 = i as f32 * std::f32::consts::TAU / SEGS as f32;
                    let a1 = (i + 1) as f32 * std::f32::consts::TAU / SEGS as f32;
                    let (y0, s0) = (r + r * a0.sin(), ws + r * a0.cos());
                    let (y1, s1) = (r + r * a1.sin(), ws + r * a1.cos());
                    faces.push(Face {
                        pts: vec![p(w_out, y0, s0), p(w_in, y0, s0), p(w_in, y1, s1), p(w_out, y1, s1)],
                        color: TYRE,
                    });
                }
                // Outer disc and hub.
                let disc: Vec<[f32; 3]> = (0..SEGS)
                    .map(|i| {
                        let a = i as f32 * std::f32::consts::TAU / SEGS as f32;
                        p(w_out, r + r * a.sin(), ws + r * a.cos())
                    })
                    .collect();
                faces.push(Face { pts: disc, color: TYRE });
                let hub: Vec<[f32; 3]> = (0..SEGS)
                    .map(|i| {
                        let a = i as f32 * std::f32::consts::TAU / SEGS as f32;
                        let hw_out = w_out + sw * 0.02;
                        p(hw_out, r + r * 0.48 * a.sin(), ws + r * 0.48 * a.cos())
                    })
                    .collect();
                faces.push(Face { pts: hub, color: HUB });
            }
        }

        // Painter's algorithm: farthest face from the virtual camera first.
        faces.sort_by(|a, b| {
            let ca = face_center(&a.pts);
            let cb = face_center(&b.pts);
            let da = (ca[0] - cam[0]).powi(2) + (ca[1] - cam[1]).powi(2) + (ca[2] - cam[2]).powi(2);
            let db = (cb[0] - cam[0]).powi(2) + (cb[1] - cam[1]).powi(2) + (cb[2] - cam[2]).powi(2);
            db.total_cmp(&da)
        });
        for f in &faces {
            self.poly(&f.pts, f.color);
        }
    }

    /// `sideways`: the bike is crossing, so draw its profile.
    pub(super) fn moto(&mut self, x: f32, z: f32, sideways: bool) {
        if sideways {
            self.shadow(x, z, 1.1, 0.4);
            // (along the bike, height) -> world
            let p = |l: f32, y: f32| [x + l, y, z];
            for l in [-0.65, 0.65] {
                for (r, c) in [(0.36, TYRE), (0.2, HUB), (0.07, TYRE)] {
                    let pts: [[f32; 3]; 14] = std::array::from_fn(|i| {
                        let a = i as f32 * std::f32::consts::TAU / 14.0;
                        p(l + r * a.cos(), 0.36 + r * a.sin())
                    });
                    self.poly(&pts, c);
                }
            }
            self.poly(&[p(-0.8, 0.82), p(0.15, 0.75), p(0.45, 0.92), p(0.3, 0.4), p(-0.25, 0.4)], BIKE);
            self.poly(&[p(0.38, 0.95), p(0.46, 1.0), p(0.72, 0.36), p(0.62, 0.34)], TYRE);
            self.poly(&[p(0.28, 1.08), p(0.52, 1.1), p(0.5, 1.02), p(0.3, 1.0)], TYRE);
            self.poly(&[p(-0.4, 0.82), p(-0.05, 0.85), p(0.3, 0.55), p(0.15, 0.45), p(-0.05, 0.68)], shade(RIDER, 0.7));
            self.poly(&[p(-0.4, 0.82), p(-0.02, 0.85), p(0.22, 1.42), p(-0.1, 1.48)], RIDER);
            self.poly(&[p(0.05, 1.35), p(0.42, 1.08), p(0.34, 1.02), p(0.0, 1.2)], shade(RIDER, 0.85));
            let head: [[f32; 3]; 12] = std::array::from_fn(|i| {
                let a = i as f32 * std::f32::consts::TAU / 12.0;
                p(0.14 + 0.19 * a.cos(), 1.66 + 0.19 * a.sin())
            });
            self.poly(&head, BIKE);
        } else {
            self.shadow(x, z, 0.5, 0.7);
            // (across the bike, height) -> world
            let p = |a: f32, y: f32| [x + a, y, z];
            self.poly(&[p(-0.42, 1.06), p(0.42, 1.06), p(0.42, 1.13), p(-0.42, 1.13)], TYRE);
            self.poly(&[p(-0.05, 0.0), p(0.05, 0.0), p(0.11, 0.12), p(0.11, 0.55), p(0.05, 0.68),
                p(-0.05, 0.68), p(-0.11, 0.55), p(-0.11, 0.12)], TYRE);
            for s in [-1.0, 1.0] {
                self.poly(&[p(s * 0.1, 0.92), p(s * 0.27, 0.9), p(s * 0.3, 0.35), p(s * 0.19, 0.35)], shade(RIDER, 0.7));
            }
            self.poly(&[p(-0.2, 0.58), p(0.2, 0.58), p(0.17, 0.9), p(-0.17, 0.9)], BIKE);
            self.poly(&[p(-0.08, 0.72), p(0.08, 0.72), p(0.08, 0.8), p(-0.08, 0.8)], [214.0, 58.0, 52.0]);
            self.poly(&[p(-0.19, 0.9), p(0.19, 0.9), p(0.3, 1.47), p(-0.3, 1.47)], RIDER);
            let head: [[f32; 3]; 12] = std::array::from_fn(|i| {
                let a = i as f32 * std::f32::consts::TAU / 12.0;
                p(0.18 * a.cos(), 1.68 + 0.19 * a.sin())
            });
            self.poly(&head, BIKE);
        }
    }
}
