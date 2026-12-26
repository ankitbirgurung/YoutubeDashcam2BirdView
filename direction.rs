//! Estimates which way traffic moves on each side of the camera vehicle.
//! Assumes a forward-facing camera and depth already converted to metres.

use std::collections::{HashMap, VecDeque};

/// Seconds of history used to measure how a vehicle's distance changes.
const WINDOW_S: f32 = 1.5;
/// History needed before a vehicle gets a verdict.
const MIN_SPAN_S: f32 = 0.8;
const MIN_SAMPLES: usize = 6;
/// Ground speed (m/s) a vehicle must exceed to count as moving.
const MOVING_MPS: f32 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Left,
    Ego,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Unknown,
    Same,
    Oncoming,
}

/// Which side a vehicle is on, using the lane mask row under its wheels.
/// `None` when no lane line separates it from the centre but it is far off-centre.
pub fn side_of(lane_row: &[bool], foot_x: usize) -> Option<Side> {
    let w = lane_row.len();
    if w == 0 {
        return None;
    }
    let (c, x) = (w / 2, foot_x.min(w - 1));
    let (lo, hi) = (c.min(x), c.max(x));
    if lane_row[lo..=hi].iter().any(|&b| b) {
        Some(if x < c { Side::Left } else { Side::Right })
    } else if hi - lo < w / 6 {
        Some(Side::Ego)
    } else {
        None
    }
}

/// Direction of a vehicle from its Mono3D pose.
///
/// `x, z` are metres in camera coordinates (x right, z forward) and `theta`
/// is the KITTI/MonoFlex yaw around the camera y axis. The car's forward
/// vector is `(cos(theta), -sin(theta))`, so `-sin(theta)` is its component
/// along the camera's forward axis: positive means driving away (same
/// direction), negative means driving toward the camera (oncoming), and near
/// zero means crossing laterally.
pub fn flow_from_pose(x: f32, z: f32, theta: f32) -> Flow {
    if !x.is_finite() || !z.is_finite() || !theta.is_finite() {
        return Flow::Unknown;
    }
    let dist = (x * x + z * z).sqrt();
    if dist < 1e-3 {
        return Flow::Unknown;
    }
    let forward_z = -theta.sin();
    if forward_z > 0.5 {
        Flow::Same
    } else if forward_z < -0.5 {
        Flow::Oncoming
    } else {
        Flow::Unknown
    }
}

pub struct DirectionEstimator {
    /// Lowest and highest speed the camera vehicle could have, in m/s.
    ego_mps: (f32, f32),
    history: HashMap<u32, VecDeque<(f32, f32)>>,
}

impl DirectionEstimator {
    pub fn new(ego_min_mps: f32, ego_max_mps: f32) -> Self {
        Self {
            ego_mps: (ego_min_mps, ego_max_mps),
            history: HashMap::new(),
        }
    }

    /// Record a freshly detected (not coasted) vehicle: `t` seconds, `z` metres ahead.
    pub fn observe(&mut self, id: u32, t: f32, z: f32) -> Flow {
        if !t.is_finite() || !z.is_finite() {
            return Flow::Unknown;
        }
        let h = self.history.entry(id).or_default();
        h.push_back((t, z));
        while h.front().map_or(false, |&(t0, _)| t - t0 > WINDOW_S) {
            h.pop_front();
        }
        if h.len() < MIN_SAMPLES || t - h[0].0 < MIN_SPAN_S {
            return Flow::Unknown;
        }
        let rate = slope(h);
        // The vehicle's own forward speed is ego speed + rate of change of distance.
        if self.ego_mps.0 + rate > MOVING_MPS {
            Flow::Same
        } else if self.ego_mps.1 + rate < -MOVING_MPS {
            Flow::Oncoming
        } else {
            Flow::Unknown
        }
    }

    /// Drop vehicles the tracker no longer holds.
    pub fn retain(&mut self, live_ids: &[u32]) {
        self.history.retain(|id, _| live_ids.contains(id));
    }
}

/// Least-squares slope of z over t.
fn slope(h: &VecDeque<(f32, f32)>) -> f32 {
    let n = h.len() as f32;
    let mt = h.iter().map(|p| p.0).sum::<f32>() / n;
    let mz = h.iter().map(|p| p.1).sum::<f32>() / n;
    let num: f32 = h.iter().map(|p| (p.0 - mt) * (p.1 - mz)).sum();
    let den: f32 = h.iter().map(|p| (p.0 - mt).powi(2)).sum();
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(est: &mut DirectionEstimator, z0: f32, rate: f32) -> Flow {
        let mut out = Flow::Unknown;
        for i in 0..15 {
            let t = i as f32 * 0.1;
            out = est.observe(1, t, z0 + rate * t);
        }
        out
    }

    #[test]
    fn pulling_away_is_same_direction() {
        assert_eq!(run(&mut DirectionEstimator::new(0.0, 14.0), 20.0, 4.0), Flow::Same);
    }

    #[test]
    fn closing_faster_than_ego_can_explain_is_oncoming() {
        assert_eq!(run(&mut DirectionEstimator::new(0.0, 14.0), 60.0, -22.0), Flow::Oncoming);
    }

    #[test]
    fn ambiguous_closing_stays_unknown() {
        assert_eq!(run(&mut DirectionEstimator::new(0.0, 14.0), 40.0, -8.0), Flow::Unknown);
    }

    #[test]
    fn steady_gap_while_moving_is_same_direction() {
        assert_eq!(run(&mut DirectionEstimator::new(5.0, 14.0), 20.0, 0.0), Flow::Same);
    }

    #[test]
    fn short_history_is_unknown() {
        let mut est = DirectionEstimator::new(0.0, 14.0);
        assert_eq!(est.observe(1, 0.0, 20.0), Flow::Unknown);
    }

    #[test]
    fn mono3d_pose_gives_direction() {
        use std::f32::consts::FRAC_PI_2;
        // KITTI/MonoFlex convention: theta=-pi/2 faces away, +pi/2 faces camera.
        assert_eq!(flow_from_pose(0.0, 30.0, -FRAC_PI_2), Flow::Same);
        assert_eq!(flow_from_pose(-4.0, 30.0, FRAC_PI_2), Flow::Oncoming);
        assert_eq!(flow_from_pose(0.0, 30.0, 0.0), Flow::Unknown);
        // Crossing left-to-right is neither oncoming nor same-direction.
        assert_eq!(flow_from_pose(6.0, 30.0, 0.0), Flow::Unknown);
        assert_eq!(flow_from_pose(f32::NAN, 30.0, 0.0), Flow::Unknown);
    }

    #[test]
    fn lane_line_decides_the_side() {
        let mut row = vec![false; 100];
        row[30] = true;
        row[70] = true;
        assert_eq!(side_of(&row, 10), Some(Side::Left));
        assert_eq!(side_of(&row, 55), Some(Side::Ego));
        assert_eq!(side_of(&row, 90), Some(Side::Right));
        assert_eq!(side_of(&[false; 100], 95), None);
    }
}
