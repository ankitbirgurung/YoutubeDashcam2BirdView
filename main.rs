use anyhow::{Context, Result};
use eframe::egui;
use egui::{
    Color32, Pos2, Rect, Rounding, Stroke, ViewportBuilder, Align2, FontId, Vec2,
    RichText, ComboBox, LayerId, Order, Id,
    Ui,
};
use image::{ImageBuffer, Rgba};
use ndarray::Array4;
use ort::{init, environment::Environment};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::ep::cuda::CUDA;
use ort::value::Tensor;
use parking_lot::Mutex;

mod direction;
mod scene3d;
use direction::{flow_from_pose, side_of, DirectionEstimator, Flow, Side};

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::thread;
use std::time::{Duration, Instant};
use windows::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetCursorPos, GetWindowRect, GetWindowThreadProcessId, IsWindowVisible,
};
use windows::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM, POINT, RECT};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::core::PWSTR;

// ─── Constants ──────────────────────────────────────────────────────────────
// Depth Anything 3 (metric) — large model, fixed input resolution.
const MODEL_PATH: &str = "model/DA3METRIC-LARGE.onnx";
// YOLOv5s (COCO, fp16) — person / bicycle / car / motorcycle boxes for the
// FSD view. YOLOPv2's own detection head is unusable: every published ONNX
// export of it has a degenerate class head (constant scores).
const DET_MODEL_PATH: &str = "model/yolov5s.onnx";
// YOLOPv2 — used only for its drivable-area (road) mask.
const YOLO_MODEL_PATH: &str = "model/YOLOPv2.onnx";
// Mono3D (YoloX-m MonoFlex) — gives per-vehicle 3D pose/yaw so we can tell
// same-direction from oncoming traffic.
const MONO3D_MODEL_PATH: &str = "model/mono3d_yolox_576_768.onnx";
const MONO3D_W: usize = 768;
const MONO3D_H: usize = 576;
const MONO3D_CONF: f32 = 0.20;
const MONO3D_MATCH_IOU: f32 = 0.20;

/// Locate a file relative to the current directory *or* the executable, so
/// the app works when double-clicked or launched from any working directory.
fn resolve_model_file(rel: &str) -> std::path::PathBuf {
    let mut candidates = vec![std::path::PathBuf::from(rel)];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(rel));               // <exe dir>/…
            candidates.push(dir.join("..").join(rel));    // target/… → repo root
            candidates.push(dir.join("../..").join(rel)); // target/release → repo root
        }
    }
    for c in &candidates {
        if c.exists() {
            return c.clone();
        }
    }
    candidates.into_iter().next().unwrap()
}

fn resolve_model_path() -> std::path::PathBuf {
    resolve_model_file(MODEL_PATH)
}
const INPUT_WIDTH: usize = 504;
const INPUT_HEIGHT: usize = 280;
/// Horizontal field of view of the capture camera, in degrees.
const HFOV_DEG: f32 = 70.0;
const YOLO_SIZE: usize = 640;
const YOLO_CONF: f32 = 0.30;
const YOLO_NMS_IOU: f32 = 0.45;
// The ONNX graph contains no normalization ops, so the DINOv2-style ImageNet
// normalization is applied here in Rust. If the depth preview looks wrong,
// the model was exported for raw 0..1 RGB instead — set these to 0.0 / 1.0.
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
// Pixels where the model predicts sky are treated as "no depth".
const SKY_THRESHOLD: f32 = 0.5;
const DEFAULT_FPS: u32 = 10;
const MIN_FPS: u32 = 5;
const MAX_FPS: u32 = 30;

/// How a frame is fitted into the model's fixed input (aspect-preserving
/// resize + centered padding). Shared by preprocessing and depth mapping.
#[derive(Clone, Copy, Debug)]
struct Letterbox {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    new_w: u32,
    new_h: u32,
}

impl Letterbox {
    fn for_target(frame_w: u32, frame_h: u32, target_w: usize, target_h: usize) -> Self {
        let scale = (target_w as f32 / frame_w.max(1) as f32)
            .min(target_h as f32 / frame_h.max(1) as f32);
        let new_w = (frame_w as f32 * scale) as u32;
        let new_h = (frame_h as f32 * scale) as u32;
        Self {
            scale,
            pad_x: ((target_w as u32 - new_w) / 2) as f32,
            pad_y: ((target_h as u32 - new_h) / 2) as f32,
            new_w,
            new_h,
        }
    }

    fn for_frame(frame_w: u32, frame_h: u32) -> Self {
        Self::for_target(frame_w, frame_h, INPUT_WIDTH, INPUT_HEIGHT)
    }

    fn for_yolo(frame_w: u32, frame_h: u32) -> Self {
        Self::for_target(frame_w, frame_h, YOLO_SIZE, YOLO_SIZE)
    }
}

// ─── Types ─────────────────────────────────────────────────────────────────
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AppState {
    Idle,
    BoxDrawn,
    Detecting,
    Selecting,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CaptureRegion {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct CaptureTarget {
    title: String,
    label: String,
    is_fullscreen: bool,
    id: Option<u32>,
}

impl CaptureTarget {
    fn fullscreen() -> Self {
        Self {
            title: "Full Screen".to_string(),
            label: "Full Screen".to_string(),
            is_fullscreen: true,
            id: None,
        }
    }
}

#[derive(Clone, Debug)]
struct FrameData {
    /// Colorized depth map for the captured region.
    image: ImageBuffer<Rgba<u8>, Vec<u8>>,
    /// Metric depth range of valid (non-sky) pixels, in meters.
    depth_min: f32,
    depth_max: f32,
    inference_ms: f32,
    capture_ms: f32,
}

// ─── Depth Model ────────────────────────────────────────────────────────────
/// Raw model outputs: metric depth and sky probability, both
/// `[1, 1, INPUT_HEIGHT, INPUT_WIDTH]` in model-input space.
struct DepthMaps {
    depth: Vec<f32>,
    sky: Vec<f32>,
}

struct DepthModel {
    session: Session,
    input_name: String,
}

impl DepthModel {
    fn new(env: &Environment, model_path: &str) -> Result<Self> {
        // Try GPU providers first (DirectML needs no cuDNN), then fall back to CPU.
        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];

        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("Trying provider: {}...", name);
            let session = match Self::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("  {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };

            let input_name = session.inputs()[0].name().to_string();
            let mut model = Self { session, input_name };

            // Validate the provider with a dummy inference before trusting it
            let dummy = Array4::<f32>::zeros((1, 3, INPUT_HEIGHT, INPUT_WIDTH));
            match model.infer(dummy) {
                Ok(_) => {
                    println!("Model loaded successfully on {}!", name);
                    println!("  Input: {}", model.input_name);
                    return Ok(model);
                }
                Err(e) => {
                    println!("  {} failed validation inference: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }

        anyhow::bail!("All execution providers failed. Last error: {}", last_err)
    }

    fn try_load_with_provider<F>(env: &Environment, model_path: &str, provider_fn: F) -> Result<Session>
    where
        F: FnOnce() -> Vec<ort::ep::ExecutionProviderDispatch>,
    {
        let mut builder = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Failed to create session builder: {:?}", e))?;

        builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {:?}", e))?;

        let providers = provider_fn();
        builder = builder.with_execution_providers(providers)
            .map_err(|e| anyhow::anyhow!("Failed to set execution providers: {:?}", e))?;

        let session = builder.commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load model: {:?}", e))?;

        Ok(session)
    }

    fn infer(&mut self, input_tensor: Array4<f32>) -> Result<DepthMaps> {
        let shape = input_tensor.shape().to_vec();
        let data = input_tensor.into_raw_vec_and_offset().0;
        let input_value = Tensor::from_array((shape, data))?;

        let inputs = ort::inputs![self.input_name.as_str() => &input_value];
        let outputs = self.session.run(inputs)
            .map_err(|e| anyhow::anyhow!("Inference failed: {:?}", e))?;

        // Extract every output tensor ("depth" and "sky")
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (name, value) in &outputs {
            let (s, d) = value.try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("Failed to extract output tensor: {:?}", e))?;
            tensors.push((name.to_string(), s.iter().map(|&x| x as usize).collect(), d.to_vec()));
        }
        drop(outputs);

        // Debug: print every output once
        static DEBUG_PRINTED: AtomicBool = AtomicBool::new(false);
        if !DEBUG_PRINTED.swap(true, Ordering::SeqCst) {
            for (name, s, d) in &tensors {
                println!("Depth output '{}': shape={:?}, data_len={}, first 12 values: {:?}",
                    name, s, d.len(), &d[..12.min(d.len())]);
            }
        }

        let expected = INPUT_WIDTH * INPUT_HEIGHT;
        let mut depth: Option<Vec<f32>> = None;
        let mut sky: Option<Vec<f32>> = None;
        for (name, _s, d) in &tensors {
            if d.len() != expected { continue; }
            if name.contains("sky") {
                if sky.is_none() { sky = Some(d.clone()); }
            } else if depth.is_none() {
                depth = Some(d.clone());
            }
        }

        let Some(depth) = depth else {
            let shapes: Vec<&Vec<usize>> = tensors.iter().map(|(_, s, _)| s).collect();
            anyhow::bail!("No {}x{} depth map in model outputs: {:?}", INPUT_WIDTH, INPUT_HEIGHT, shapes);
        };
        let sky = sky.unwrap_or_else(|| vec![0.0; expected]);
        Ok(DepthMaps { depth, sky })
    }
}

// ─── Object Detection (YOLOv5s) + Road Mask (YOLOPv2 DA head) ──────────────
/// Semantic group of a detection for the FSD view.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ObjClass {
    Other,
    Vehicle,
    Moto,
    Person,
}

/// Map a COCO-80 class id (YOLOv5s head) to its FSD group.
fn yolo_group(cls: u8) -> ObjClass {
    match cls {
        0 => ObjClass::Person,          // person
        2 | 5 | 7 => ObjClass::Vehicle, // car, bus, truck
        1 | 3 => ObjClass::Moto,        // bicycle, motorcycle
        _ => ObjClass::Other,
    }
}

/// A detection in frame coordinates (post-NMS, letterbox already removed).
#[derive(Clone, Copy, Debug)]
struct Det {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    score: f32,
    cls: u8,
}

/// A tracked detection with its stable track id, whether it was matched
/// to a detection this frame (rather than coasting), and how many frames
/// since the last match.
#[derive(Clone, Copy, Debug)]
struct TrackedDet {
    det: Det,
    id: u32,
    matched: bool,
    age: u32,
}

/// What the FSD view needs for one frame: stabilized boxes, the
/// drivable-area road mask and lane mask, both in frame space (`fw * fh` bits).
struct FsdScene {
    boxes: Vec<TrackedDet>,
    /// Per-box flow, aligned with `boxes`. `Unknown` when the pose model did
    /// not have a confident match (callers fall back to `side_flow`).
    box_flow: Vec<Flow>,
    /// Per-box Mono3D yaw (radians, KITTI/MonoFlex convention), aligned with
    /// `boxes`. `None` when no 3D pose matched the detection.
    box_yaw: Vec<Option<f32>>,
    road: Vec<bool>,
    lane: Vec<bool>,
    /// Latest observed flow per side that is still fresh at capture time.
    side_flow: [Option<Flow>; 3],
}

fn side_index(side: Side) -> usize {
    match side {
        Side::Left => 0,
        Side::Ego => 1,
        Side::Right => 2,
    }
}

/// Find the lane row for a box bottom, searching a few nearby rows when the
/// exact row has no lane pixels.
fn lane_side(
    lane: &[bool],
    fw: u32,
    fh: u32,
    foot_x: usize,
    foot_y: usize,
) -> Option<Side> {
    if fw == 0 || fh == 0 || lane.len() < (fw * fh) as usize {
        return None;
    }
    let fw_us = fw as usize;
    let y = foot_y.min(fh as usize - 1);
    let row = |ry: usize| -> &[bool] {
        let start = ry * fw_us;
        &lane[start..start + fw_us]
    };
    let has_lane = |ry: usize| row(ry).iter().any(|&b| b);
    if has_lane(y) {
        return side_of(row(y), foot_x);
    }
    const SEARCH_ROWS: usize = 6;
    for d in 1..=SEARCH_ROWS {
        if let Some(ry) = y.checked_sub(d) {
            if has_lane(ry) {
                return side_of(row(ry), foot_x);
            }
        }
        let down = y + d;
        if down < fh as usize && has_lane(down) {
            return side_of(row(down), foot_x);
        }
    }
    None
}

/// Which classes the FSD view shows, plus the metric depth cut.
#[derive(Clone, Copy, Debug)]
struct ClassFilter {
    /// When false the preview is a plain depth view (no class selection).
    enabled: bool,
    road: bool,
    vehicles: bool,
    motos: bool,
    persons: bool,
    /// Depth cut in meters (applies in both views).
    depth_near: f32,
    depth_far: f32,
}

impl Default for ClassFilter {
    fn default() -> Self {
        Self {
            enabled: true,
            road: true,
            vehicles: true,
            motos: true,
            persons: true,
            depth_near: 0.0,
            depth_far: 200.0,
        }
    }
}

/// YOLOv5s COCO detector: `images [1,3,640,640]` → `[1,25200,85]`, rows
/// already decoded (cx, cy, w, h, objectness, 80 class scores, all sigmoided).
/// Supplies the person / bicycle / car / motorcycle boxes for the FSD view.
struct DetModel {
    session: Session,
    input_name: String,
    out_name: String,
    is_f16: bool,
}

/// YOLOPv2, drivable-area + lane heads only: `input_image [1,3,640,640]` →
/// six outputs, of which the DA mask `[1,2,H,W]` (4th output) and lane mask
/// `[1,1,H,W]` (6th output) are consumed. Its detection head is deliberately
/// unused: every published ONNX export of YOLOPv2 has a degenerate class head
/// (constant scores regardless of input), which is why boxes come from the
/// YOLOv5s model above.
struct RoadModel {
    session: Session,
    input_name: String,
    out_da: String,
    out_lane: String,
}

fn iou_xyxy(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let ix0 = a.0.max(b.0);
    let iy0 = a.1.max(b.1);
    let ix1 = a.2.min(b.2);
    let iy1 = a.3.min(b.3);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let area_a = (a.2 - a.0).max(0.0) * (a.3 - a.1).max(0.0);
    let area_b = (b.2 - b.0).max(0.0) * (b.3 - b.1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

impl DetModel {
    fn new(env: &Environment, model_path: &str) -> Result<Self> {
        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];
        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("Trying provider for object detection: {}...", name);
            let session = match DepthModel::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("  {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };
            let input_name = session.inputs()[0].name().to_string();
            let out_name = session.outputs()[0].name().to_string();
            let is_f16 = matches!(
                session.inputs()[0].dtype(),
                ort::value::ValueType::Tensor { ty, .. } if *ty == ort::value::TensorElementType::Float16
            );
            let mut model = Self { session, input_name, out_name, is_f16 };
            let dummy = Array4::<f32>::zeros((1, 3, YOLO_SIZE, YOLO_SIZE));
            match model.infer(dummy, Letterbox::for_yolo(640, 640), 640, 640) {
                Ok(_) => {
                    println!("Object detector loaded on {}!", name);
                    return Ok(model);
                }
                Err(e) => {
                    println!("  {} failed validation inference: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }

        anyhow::bail!("All execution providers failed for object detection. Last error: {}", last_err)
    }

    /// Run the detector: confidence-filtered, NMS'd boxes in frame space.
    fn infer(&mut self, input: Array4<f32>, lb: Letterbox, fw: u32, fh: u32) -> Result<Vec<Det>> {
        let shape = input.shape().to_vec();
        let outputs = if self.is_f16 {
            let data = input.mapv(half::f16::from_f32).into_raw_vec_and_offset().0;
            let input_value = Tensor::from_array((shape, data))?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => &input_value])
                .map_err(|e| anyhow::anyhow!("Detection inference failed: {:?}", e))?
        } else {
            let data = input.into_raw_vec_and_offset().0;
            let input_value = Tensor::from_array((shape, data))?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => &input_value])
                .map_err(|e| anyhow::anyhow!("Detection inference failed: {:?}", e))?
        };

        let out = outputs.get(&self.out_name).context("detector produced no output")?;
        let (dims, odata): (Vec<usize>, Vec<f32>) = if self.is_f16 {
            let (s, d) = out
                .try_extract_tensor::<half::f16>()
                .map_err(|e| anyhow::anyhow!("Failed to extract detector output: {:?}", e))?;
            (s.iter().map(|&x| x as usize).collect(), d.iter().map(|v| v.to_f32()).collect())
        } else {
            let (s, d) = out
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("Failed to extract detector output: {:?}", e))?;
            (s.iter().map(|&x| x as usize).collect(), d.to_vec())
        };
        if dims.len() != 3 || dims[2] < 6 {
            anyhow::bail!("Unexpected detector output shape {:?}", dims);
        }
        let (rows, cols) = (dims[1], dims[2]);
        let nc = cols - 5;

        // Rows: cx, cy, w, h, objectness, class scores (all pre-sigmoided).
        let mut cands: Vec<Det> = Vec::with_capacity(256);
        for r in 0..rows {
            let base = r * cols;
            let obj = odata[base + 4];
            if obj < YOLO_CONF {
                continue;
            }
            let mut best_v = 0.0f32;
            let mut best_c = 0usize;
            for c in 0..nc {
                let v = odata[base + 5 + c];
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            let conf = obj * best_v;
            let threshold = if best_c == 0 { 0.50 } else { YOLO_CONF };
            if conf < threshold {
                continue;
            }
            let cx = odata[base];
            let cy = odata[base + 1];
            let w = odata[base + 2];
            let h = odata[base + 3];
            cands.push(Det {
                x0: cx - w * 0.5,
                y0: cy - h * 0.5,
                x1: cx + w * 0.5,
                y1: cy + h * 0.5,
                score: conf,
                cls: best_c as u8,
            });
        }

        // Greedy class-agnostic NMS.
        cands.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let mut kept: Vec<Det> = Vec::new();
        for c in cands {
            if kept.len() >= 300 {
                break;
            }
            let dup = kept.iter().any(|k| {
                iou_xyxy((k.x0, k.y0, k.x1, k.y1), (c.x0, c.y0, c.x1, c.y1)) > YOLO_NMS_IOU
            });
            if !dup {
                kept.push(c);
            }
        }

        // Un-letterbox into frame space and keep only FSD-relevant classes.
        let gain_x = lb.new_w.max(1) as f32 / fw.max(1) as f32;
        let gain_y = lb.new_h.max(1) as f32 / fh.max(1) as f32;
        let mut dets = Vec::with_capacity(kept.len());
        for mut d in kept {
            d.x0 = ((d.x0 - lb.pad_x) / gain_x).clamp(0.0, fw as f32);
            d.x1 = ((d.x1 - lb.pad_x) / gain_x).clamp(0.0, fw as f32);
            d.y0 = ((d.y0 - lb.pad_y) / gain_y).clamp(0.0, fh as f32);
            d.y1 = ((d.y1 - lb.pad_y) / gain_y).clamp(0.0, fh as f32);
            if d.x1 - d.x0 < 2.0 || d.y1 - d.y0 < 2.0 {
                continue;
            }
            if yolo_group(d.cls) == ObjClass::Other {
                continue;
            }
            dets.push(d);
        }
        Ok(dets)
    }
}

/// One Mono3D detection, with the 2D box mapped back to frame pixels and the
/// 3D pose in camera metres (x right, y down, z forward).
#[derive(Clone, Copy, Debug)]
struct MonoDet {
    cls: usize,
    score: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x: f32,
    z: f32,
    theta: f32,
}

struct Mono3dModel {
    session: Session,
    image_name: String,
    p_name: String,
    scores_name: String,
    bboxes_name: String,
    cls_name: String,
}

/// Mono3D's 10 classes, in the order the ONNX model uses for `cls_indexes`.
fn mono3d_group(cls: usize) -> ObjClass {
    match cls {
        0..=4 => ObjClass::Vehicle, // car, truck, bus, trailer, construction_vehicle
        5 => ObjClass::Person,      // pedestrian
        6 | 7 => ObjClass::Moto,    // motorcycle, bicycle
        _ => ObjClass::Other,
    }
}

/// Preprocess one frame the way the author's ROS2 node does:
/// aspect-preserving bilinear resize placed at the top-left of a zero canvas,
/// RGB / 255 then ImageNet mean/std normalization, and a 70-degree-HFOV P2
/// scaled by the same factor. Returns the tensor, flat [3,4] P2 and scale.
fn preprocess_mono3d(img: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> (Array4<f32>, Vec<f32>, f32) {
    let (fw, fh) = img.dimensions();
    let (fw, fh) = (fw.max(1), fh.max(1));
    let scale = (MONO3D_W as f32 / fw as f32).min(MONO3D_H as f32 / fh as f32);
    let new_w = ((fw as f32 * scale) as u32).max(1);
    let new_h = ((fh as f32 * scale) as u32).max(1);

    let mut input = Array4::<f32>::from_elem((1, 3, MONO3D_H, MONO3D_W), 0.0);
    for c in 0..3 {
        let pad_val = -IMAGENET_MEAN[c] / IMAGENET_STD[c];
        for v in input.slice_mut(ndarray::s![0, c, .., ..]).iter_mut() {
            *v = pad_val;
        }
    }

    // OpenCV INTER_LINEAR-compatible bilinear sampling. This matches the
    // author's cv2.resize path closely enough that the model's internal
    // score threshold behaves the same.
    let sx = fw as f32 / new_w as f32;
    let sy = fh as f32 / new_h as f32;
    let sample = |x: i32, y: i32, c: usize| -> f32 {
        let x = x.clamp(0, fw as i32 - 1) as u32;
        let y = y.clamp(0, fh as i32 - 1) as u32;
        img.get_pixel(x, y)[c] as f32
    };
    for y in 0..new_h {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as i32;
        let wy = fy - y0 as f32;
        for x in 0..new_w {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let x0 = fx.floor() as i32;
            let wx = fx - x0 as f32;
            for c in 0..3 {
                let p00 = sample(x0, y0, c);
                let p10 = sample(x0 + 1, y0, c);
                let p01 = sample(x0, y0 + 1, c);
                let p11 = sample(x0 + 1, y0 + 1, c);
                let v = (p00 * (1.0 - wx) + p10 * wx) * (1.0 - wy)
                    + (p01 * (1.0 - wx) + p11 * wx) * wy;
                let v = v / 255.0;
                input[[0, c, y as usize, x as usize]] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }

    let hfov = HFOV_DEG.to_radians();
    let fx0 = (fw as f32 * 0.5) / (hfov * 0.5).tan();
    let fy0 = fx0;
    let cx0 = fw as f32 * 0.5;
    let cy0 = fh as f32 * 0.5;
    let p2 = vec![
        fx0 * scale, 0.0, cx0 * scale, 0.0,
        0.0, fy0 * scale, cy0 * scale, 0.0,
        0.0, 0.0, 1.0, 0.0,
    ];
    (input, p2, scale)
}

impl Mono3dModel {
    fn new(env: &Environment, model_path: &str) -> Result<Self> {
        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];
        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("Trying provider for Mono3D: {}...", name);
            let session = match DepthModel::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("  {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };
            let inputs: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
            let outputs: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
            let image_name = inputs.iter().find(|n| n.contains("image"))
                .cloned().unwrap_or_else(|| inputs.first().cloned().unwrap_or_default());
            let p_name = inputs.iter().find(|n| *n != &image_name)
                .cloned().context("Mono3D model has no camera matrix input")?;
            let scores_name = outputs.iter().find(|n| n.contains("scores"))
                .cloned().unwrap_or_else(|| "scores".to_string());
            let bboxes_name = outputs.iter().find(|n| n.contains("bboxes"))
                .cloned().unwrap_or_else(|| "bboxes".to_string());
            let cls_name = outputs.iter().find(|n| n.contains("cls"))
                .cloned().unwrap_or_else(|| "cls_indexes".to_string());
            let mut model = Self {
                session,
                image_name,
                p_name,
                scores_name,
                bboxes_name,
                cls_name,
            };
            let dummy = ImageBuffer::from_pixel(MONO3D_W as u32, MONO3D_H as u32, Rgba([0, 0, 0, 255]));
            match model.infer(&dummy) {
                Ok(_) => {
                    println!("Mono3D model loaded on {}!", name);
                    return Ok(model);
                }
                Err(e) => {
                    println!("  {} failed validation inference: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }
        anyhow::bail!("All execution providers failed for Mono3D. Last error: {}", last_err)
    }

    fn infer(&mut self, img: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> Result<Vec<MonoDet>> {
        let (input, p2, scale) = preprocess_mono3d(img);
        let shape = input.shape().to_vec();
        let data = input.into_raw_vec_and_offset().0;
        let image_val = Tensor::from_array((shape, data))?;
        let p2_val = Tensor::from_array((vec![1usize, 3, 4], p2))?;
        let outputs = self.session.run(ort::inputs![
            self.image_name.as_str() => &image_val,
            self.p_name.as_str() => &p2_val
        ]).map_err(|e| anyhow::anyhow!("Mono3D inference failed: {:?}", e))?;

        let scores_val = outputs.get(&self.scores_name).context("Mono3D produced no scores")?;
        let (_ss, scores_raw) = scores_val.try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract Mono3D scores: {:?}", e))?;
        let scores = scores_raw.to_vec();

        let bboxes_val = outputs.get(&self.bboxes_name).context("Mono3D produced no bboxes")?;
        let (bs, bboxes_raw) = bboxes_val.try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract Mono3D bboxes: {:?}", e))?;
        let bdims: Vec<usize> = bs.iter().map(|&x| x as usize).collect();
        if bdims.len() != 2 || bdims[1] != 12 {
            anyhow::bail!("Unexpected Mono3D bboxes shape {:?}", bdims);
        }
        let n = bdims[0];
        let bboxes = bboxes_raw.to_vec();

        let cls_val = outputs.get(&self.cls_name).context("Mono3D produced no cls_indexes")?;
        let (_cs, cls_raw) = cls_val.try_extract_tensor::<i64>()
            .map_err(|e| anyhow::anyhow!("Failed to extract Mono3D cls_indexes: {:?}", e))?;
        let clses = cls_raw.to_vec();

        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 1.0 };
        let (fw, fh) = img.dimensions();
        let mut dets = Vec::with_capacity(n);
        for i in 0..n.min(scores.len()).min(clses.len()) {
            let score = scores[i];
            if score < MONO3D_CONF {
                continue;
            }
            let cls_i = clses[i];
            if cls_i < 0 {
                continue;
            }
            let cls = cls_i as usize;
            if mono3d_group(cls) == ObjClass::Other {
                continue;
            }
            let b = &bboxes[i * 12..(i + 1) * 12];
            dets.push(MonoDet {
                cls,
                score,
                x0: (b[0] * inv_scale).clamp(0.0, fw as f32),
                y0: (b[1] * inv_scale).clamp(0.0, fh as f32),
                x1: (b[2] * inv_scale).clamp(0.0, fw as f32),
                y1: (b[3] * inv_scale).clamp(0.0, fh as f32),
                x: b[4],
                z: b[6],
                theta: b[11],
            });
        }
        Ok(dets)
    }
}

/// Match a YOLO detection to the best same-group Mono3D detection by 2D IoU.
fn best_mono_match<'a>(d: &Det, monos: &'a [MonoDet]) -> Option<&'a MonoDet> {
    let group = yolo_group(d.cls);
    let mut best: Option<(&MonoDet, f32)> = None;
    for m in monos {
        if mono3d_group(m.cls) != group {
            continue;
        }
        let iou = iou_xyxy((d.x0, d.y0, d.x1, d.y1), (m.x0, m.y0, m.x1, m.y1));
        if iou >= MONO3D_MATCH_IOU && best.map_or(true, |(_, b)| iou > b) {
            best = Some((m, iou));
        }
    }
    best.map(|(m, _)| m)
}

impl RoadModel {
    fn new(env: &Environment, model_path: &str) -> Result<Self> {
        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];
        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("Trying provider for road mask: {}...", name);
            let session = match DepthModel::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("  {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };
            let input_name = session.inputs()[0].name().to_string();
            // Output order in the file: sequence det, 3 anchor grids, DA, lane.
            let names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
            if names.len() != 6 {
                anyhow::bail!("YOLOPv2 road model expects 6 outputs, found {:?}", names);
            }
            let mut model = Self {
                session,
                input_name,
                out_da: names[4].clone(),
                out_lane: names[5].clone(),
            };
            let dummy = Array4::<f32>::zeros((1, 3, YOLO_SIZE, YOLO_SIZE));
            match model.infer(dummy, Letterbox::for_yolo(640, 640), 640, 640) {
                Ok(_) => {
                    println!("Road model loaded on {}!", name);
                    return Ok(model);
                }
                Err(e) => {
                    println!("  {} failed validation inference: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }

        anyhow::bail!("All execution providers failed for road model. Last error: {}", last_err)
    }

    /// Drivable-area and lane masks mapped into frame space (`fw * fh` bits).
    fn infer(&mut self, input: Array4<f32>, lb: Letterbox, fw: u32, fh: u32) -> Result<(Vec<bool>, Vec<bool>)> {
        let shape = input.shape().to_vec();
        let data = input.into_raw_vec_and_offset().0;
        let input_value = Tensor::from_array((shape, data))?;
        let inputs = ort::inputs![self.input_name.as_str() => &input_value];
        let outputs = self.session.run(inputs)
            .map_err(|e| anyhow::anyhow!("Road inference failed: {:?}", e))?;

        // Drivable-area mask → frame-space road bits.
        let da_val = outputs.get(&self.out_da)
            .context("YOLOPv2 produced no drivable-area mask")?;
        let (dsh, dd) = da_val.try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract DA mask: {:?}", e))?;
        let dims: Vec<usize> = dsh.iter().map(|&x| x as usize).collect();
        if dims.len() != 4 || dims[1] < 1 {
            anyhow::bail!("Bad drivable-area shape {:?}", dims);
        }
        let (da_h, da_w) = (dims[2], dims[3]);

        // Lane mask → frame-space lane bits, mapped the same way.
        let lane_val = outputs.get(&self.out_lane)
            .context("YOLOPv2 produced no lane mask")?;
        let (lsh, ld) = lane_val.try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract lane mask: {:?}", e))?;
        let ldims: Vec<usize> = lsh.iter().map(|&x| x as usize).collect();
        if ldims.len() != 4 || ldims[1] < 1 {
            anyhow::bail!("Bad lane mask shape {:?}", ldims);
        }
        let (lane_h, lane_w) = (ldims[2], ldims[3]);

        let gain_x = lb.new_w.max(1) as f32 / fw.max(1) as f32;
        let gain_y = lb.new_h.max(1) as f32 / fh.max(1) as f32;
        let n = (fw * fh) as usize;
        let mut road = vec![false; n];
        let mut lane = vec![false; n];
        for fy in 0..fh {
            let iy = fy as f32 * gain_y + lb.pad_y;
            let dy = ((iy * da_h as f32 / YOLO_SIZE as f32) as usize).min(da_h - 1);
            let ly = ((iy * lane_h as f32 / YOLO_SIZE as f32) as usize).min(lane_h - 1);
            let row_in = dy * da_w;
            let lane_row_in = ly * lane_w;
            let row_out = (fy * fw) as usize;
            for fx in 0..fw {
                let ix = fx as f32 * gain_x + lb.pad_x;
                let dx = ((ix * da_w as f32 / YOLO_SIZE as f32) as usize).min(da_w - 1);
                let lx = ((ix * lane_w as f32 / YOLO_SIZE as f32) as usize).min(lane_w - 1);
                // Reference implementation: road = (1 − channel0) > 0.5.
                road[row_out + fx as usize] = dd[row_in + dx] < 0.5;
                lane[row_out + fx as usize] = ld[lane_row_in + lx] > 0.5;
            }
        }
        Ok((road, lane))
    }
}

// ─── Screen Capture ────────────────────────────────────────────────────────
fn capture_screen_region(region: CaptureRegion) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>> {
    let monitors = xcap::Monitor::all()?;
    let mut best: Option<(i64, xcap::Monitor, i32, i32, u32, u32)> = None;
    for m in monitors {
        let (Ok(mx), Ok(my), Ok(mw), Ok(mh)) = (m.x(), m.y(), m.width(), m.height()) else { continue };
        let ix1 = region.x.max(mx);
        let iy1 = region.y.max(my);
        let ix2 = (region.x + region.width as i32).min(mx + mw as i32);
        let iy2 = (region.y + region.height as i32).min(my + mh as i32);
        if ix2 <= ix1 || iy2 <= iy1 { continue; }
        let area = (ix2 - ix1) as i64 * (iy2 - iy1) as i64;
        if best.as_ref().map_or(true, |b| area > b.0) {
            best = Some((area, m, mx, my, mw, mh));
        }
    }
    let (_, monitor, mx, my, mw, mh) = best.context("No monitor found covering the capture region")?;

    let x1 = region.x.max(mx);
    let y1 = region.y.max(my);
    let x2 = (region.x + region.width as i32).min(mx + mw as i32);
    let y2 = (region.y + region.height as i32).min(my + mh as i32);
    let cw = (x2 - x1) as u32;
    let ch = (y2 - y1) as u32;
    let t_cap = Instant::now();
    let image = monitor.capture_region((x1 - mx) as u32, (y1 - my) as u32, cw, ch)?;
    let _ = t_cap;
    let buffer: Vec<u8> = image.to_vec();
    let mut img = ImageBuffer::<Rgba<u8>, _>::from_raw(cw, ch, buffer)
        .context("Failed to create image buffer from capture")?;

    // Black out our own window: in fullscreen mode the capture includes
    // the app itself, so last frame's FSD shapes would be re-detected as
    // cars/persons (feedback loop) and the depth view would measure the
    // UI instead of the scene.
    if let Some((wx, wy, ww, wh)) = own_window_rect() {
        let fx0 = (wx - x1).max(0) as u32;
        let fy0 = (wy - y1).max(0) as u32;
        let fx1 = ((wx + ww as i32) - x1).min(cw as i32).max(0) as u32;
        let fy1 = ((wy + wh as i32) - y1).min(ch as i32).max(0) as u32;
        if fx1 > fx0 && fy1 > fy0 {
            for y in fy0..fy1 {
                let row = (y * cw) as usize;
                let px = (row + fx0 as usize) * 4..(row + fx1 as usize) * 4;
                for px in img.as_mut()[px].chunks_exact_mut(4) {
                    px[..3].fill(0);
                }
            }
        }
    }
    Ok(img)
}

/// Screen rect (x, y, w, h) of this app's own window. The HWND is found
/// once with Win32 `EnumWindows` (xcap's `Window::all()` does not report
/// our own eframe window) and then queried with a cheap `GetWindowRect`
/// each frame, so the blackout follows the window if it moves.
fn own_window_rect() -> Option<(i32, i32, i32, i32)> {
    static HWND_CACHE: Mutex<Option<isize>> = Mutex::new(None);

    let mut hwnd = *HWND_CACHE.lock();
    if hwnd.is_none() {
        struct Ctx {
            pid: u32,
            hwnd: Option<isize>,
        }
        unsafe extern "system" fn cb(window: HWND, lparam: LPARAM) -> BOOL {
            let ctx = &mut *(lparam.0 as *mut Ctx);
            let mut pid = 0u32;
            GetWindowThreadProcessId(window, Some(&mut pid));
            if pid == ctx.pid && IsWindowVisible(window).0 != 0 {
                let mut r = RECT::default();
                if GetWindowRect(window, &mut r).is_ok() {
                    let (w, h) = (r.right - r.left, r.bottom - r.top);
                    // The main window is by far the largest one we own.
                    if w > 100 && h > 100 {
                        ctx.hwnd = Some(window.0 as isize);
                        return BOOL(0); // stop enumeration
                    }
                }
            }
            BOOL(1)
        }
        let mut ctx = Ctx { pid: std::process::id(), hwnd: None };
        let _ = unsafe { EnumWindows(Some(cb), LPARAM(&mut ctx as *mut Ctx as isize)) };
        hwnd = ctx.hwnd;
        *HWND_CACHE.lock() = hwnd;
    }

    let mut r = RECT::default();
    let ok = unsafe { GetWindowRect(HWND(hwnd? as *mut _), &mut r) }.is_ok();
    if !ok {
        // Window went away (e.g. closed) — forget it and retry next frame.
        *HWND_CACHE.lock() = None;
        return None;
    }
    Some((r.left, r.top, r.right - r.left, r.bottom - r.top))
}

fn capture_window_region(target: &CaptureTarget, region: CaptureRegion) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>> {
    if target.is_fullscreen {
        return capture_screen_region(region);
    }
    let windows = xcap::Window::all()?;
    let window = windows.into_iter()
        .find(|w| match (target.id, w.id().ok()) {
            (Some(a), Some(b)) => a == b,
            _ => w.title().ok().map_or(false, |t| t == target.title),
        })
        .context("Target window not found (click 🔄 Refresh if the window was recreated)")?;
    let image = window.capture_image().context("Failed to capture window")?;
    let (img_w, img_h) = image.dimensions();
    let wx = window.x().unwrap_or(0);
    let wy = window.y().unwrap_or(0);

    let x1 = region.x.max(wx);
    let y1 = region.y.max(wy);
    let x2 = (region.x + region.width as i32).min(wx + img_w as i32);
    let y2 = (region.y + region.height as i32).min(wy + img_h as i32);
    if x2 <= x1 || y2 <= y1 {
        return Ok(image);
    }
    let rel_x = (x1 - wx) as u32;
    let rel_y = (y1 - wy) as u32;
    Ok(image::imageops::crop_imm(&image, rel_x, rel_y, (x2 - x1) as u32, (y2 - y1) as u32).to_image())
}

fn capture_selection_screenshot() -> Result<(ImageBuffer<Rgba<u8>, Vec<u8>>, (i32, i32))> {
    let monitors = xcap::Monitor::all().context("Failed to enumerate monitors")?;
    if monitors.is_empty() { anyhow::bail!("No monitors found"); }

    let mut cursor = POINT { x: 0, y: 0 };
    unsafe { let _ = GetCursorPos(&mut cursor); };

    let under_cursor = monitors.iter().find(|m| {
        matches!(
            (m.x(), m.y(), m.width(), m.height()),
            (Ok(mx), Ok(my), Ok(mw), Ok(mh))
                if cursor.x >= mx && cursor.x < mx + mw as i32
                    && cursor.y >= my && cursor.y < my + mh as i32
        )
    });
    let monitor = under_cursor
        .or_else(|| monitors.iter().find(|m| m.is_primary().unwrap_or(false)))
        .unwrap_or(&monitors[0]);

    let image = monitor.capture_image().context("Failed to capture monitor")?;
    let origin = (monitor.x().unwrap_or(0), monitor.y().unwrap_or(0));
    Ok((image, origin))
}

fn preprocess_image(img: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> Array4<f32> {
    preprocess_letterboxed(img, INPUT_WIDTH, INPUT_HEIGHT)
}

/// Letterbox `img` into a `tw x th` model input with ImageNet normalization.
fn preprocess_letterboxed(
    img: &ImageBuffer<Rgba<u8>, Vec<u8>>,
    tw: usize,
    th: usize,
) -> Array4<f32> {
    let (w, h) = img.dimensions();
    let lb = Letterbox::for_target(w, h, tw, th);
    let mut input = Array4::zeros((1, 3, th, tw));
    let resized = image::imageops::resize(img, lb.new_w, lb.new_h, image::imageops::FilterType::Triangle);
    let pad_x = lb.pad_x as usize;
    let pad_y = lb.pad_y as usize;
    for y in 0..lb.new_h {
        for x in 0..lb.new_w {
            let pixel = resized.get_pixel(x, y);
            let dst_x = x as usize + pad_x;
            let dst_y = y as usize + pad_y;
            if dst_x < tw && dst_y < th {
                for c in 0..3 {
                    let v = pixel[c] as f32 / 255.0;
                    input[[0, c, dst_y, dst_x]] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                }
            }
        }
    }
    // Padding is filled with the ImageNet mean color → exactly 0 after
    // normalization, so padded borders carry no spurious signal.
    for c in 0..3 {
        for y in 0..th {
            for x in 0..tw {
                if x < pad_x || x >= pad_x + lb.new_w as usize
                    || y < pad_y || y >= pad_y + lb.new_h as usize {
                    input[[0, c, y, x]] = 0.0;
                }
            }
        }
    }
    input
}

/// Letterbox + /255 RGB preprocess shared by the YOLO models: no ImageNet
/// normalization — they expect raw 0..1 RGB on a 114-gray pad.
fn preprocess_yolo(
    img: &ImageBuffer<Rgba<u8>, Vec<u8>>,
    lb: Letterbox,
) -> Array4<f32> {
    let mut input = Array4::from_elem((1, 3, YOLO_SIZE, YOLO_SIZE), 114.0 / 255.0);
    let resized =
        image::imageops::resize(img, lb.new_w, lb.new_h, image::imageops::FilterType::Triangle);
    let (pad_x, pad_y) = (lb.pad_x as usize, lb.pad_y as usize);
    for y in 0..lb.new_h {
        for x in 0..lb.new_w {
            let p = resized.get_pixel(x, y);
            let (dx, dy) = (x as usize + pad_x, y as usize + pad_y);
            if dx < YOLO_SIZE && dy < YOLO_SIZE {
                input[[0, 0, dy, dx]] = p[0] as f32 / 255.0;
                input[[0, 1, dy, dx]] = p[1] as f32 / 255.0;
                input[[0, 2, dy, dx]] = p[2] as f32 / 255.0;
            }
        }
    }
    input
}

/// Smooth rainbow ("jet") ramp, with `t = 0` at the warm end.
fn jet(t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    let ch = |center: f32| ((0.5 - (t - center).abs()) * 4.0).clamp(0.0, 1.0);
    let r = ch(0.75);
    let g = ch(0.5);
    let b = ch(0.25);
    ((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

/// How depth is rendered in the preview.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Colormap {
    Gray,
    Color,
}

impl Colormap {
    fn label(self) -> &'static str {
        match self {
            Colormap::Gray => "Grayscale",
            Colormap::Color => "Color",
        }
    }

    /// Short legend suffix describing the ramp.
    fn legend(self) -> &'static str {
        match self {
            Colormap::Gray => "near = light, sky = dark",
            Colormap::Color => "near = warm, sky = dark",
        }
    }
}

/// Map the model's depth/sky maps back onto the captured frame, in metres.
fn frame_depth_map(
    maps: &DepthMaps,
    frame_w: u32,
    frame_h: u32,
    lb: Letterbox,
) -> Vec<f32> {
    let n = (frame_w * frame_h) as usize;
    let mut depth = vec![f32::NAN; n];
    for fy in 0..frame_h {
        for fx in 0..frame_w {
            let ix = ((fx as f32 * lb.scale + lb.pad_x) as usize).min(INPUT_WIDTH - 1);
            let iy = ((fy as f32 * lb.scale + lb.pad_y) as usize).min(INPUT_HEIGHT - 1);
            let idx = iy * INPUT_WIDTH + ix;
            if maps.sky[idx] < SKY_THRESHOLD {
                depth[fy as usize * frame_w as usize + fx as usize] = maps.depth[idx];
            }
        }
    }
    depth
}

/// Map frame-space metric depth onto the preview.
///
/// - Plain view: grayscale or jet depth colorization.
/// - FSD view (`filter.enabled`, needs the seg class map): a pure abstract
///   Tesla-FSD-style render — black canvas where only the selected classes
///   (road / vehicles / persons / …) are drawn, shaded by distance so near
///   is bright and far fades to black. No camera imagery is shown.
///
/// Returns the image plus the 2nd/98th percentile depth range in meters.
#[allow(clippy::too_many_arguments)]
fn colorize_depth(
    depth: &[f32],
    fsd: Option<&FsdScene>,
    frame_w: u32,
    frame_h: u32,
    colormap: Colormap,
    filter: ClassFilter,
) -> (ImageBuffer<Rgba<u8>, Vec<u8>>, f32, f32) {
    let n = (frame_w * frame_h) as usize;

    // Robust range from a strided sample so huge frames stay cheap.
    let mut sample: Vec<f32> = depth.iter().copied().filter(|d| d.is_finite() && *d >= 0.0).step_by(16).collect();
    sample.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (d_min, d_max) = if sample.is_empty() {
        (0.0f32, 0.0f32)
    } else {
        let lo = sample[(sample.len() as f32 * 0.02) as usize];
        let hi = sample[((sample.len() as f32 * 0.98) as usize).min(sample.len() - 1)];
        (lo, hi)
    };
    let span = (d_max - d_min).max(1e-6);

    let mut out = vec![0u8; n * 4];

    // FSD vector view: black canvas + flat road plane + gray car/moto
    // shapes + red person figures, driven by YOLOPv2 boxes. (Falls
    // through to the plain depth view while the model is still loading.)
    if filter.enabled {
        if let Some(scene) = fsd {
            scene3d::render(&mut out, depth, scene, frame_w, frame_h, filter);
            return (ImageBuffer::from_raw(frame_w, frame_h, out).expect("depth buffer size"), d_min, d_max);
        }
    }

    for (i, d) in depth.iter().enumerate() {
        let px = i * 4;
        if !d.is_finite() {
            // Sky (or otherwise invalid) → pure black.
            out[px + 3] = 255;
            continue;
        }
        // Metric depth cut (applies in both views).
        if *d < filter.depth_near || *d > filter.depth_far {
            out[px + 3] = 255;
            continue;
        }
        let t = ((*d - d_min) / span).clamp(0.0, 1.0);

        match colormap {
            Colormap::Gray => {
                // Near = light gray, far = dark gray (never as dark as sky).
                let v = (245.0 - t * 200.0) as u8;
                out[px] = v; out[px + 1] = v; out[px + 2] = v;
            }
            Colormap::Color => {
                // Invert so near = warm/bright, far = cool/dark.
                let (r, g, b) = jet(1.0 - t);
                out[px] = r; out[px + 1] = g; out[px + 2] = b;
            }
        }
        out[px + 3] = 255;
    }
    (ImageBuffer::from_raw(frame_w, frame_h, out).expect("depth buffer size"), d_min, d_max)
}

// ─── FSD vector view ────────────────────────────────────────────────────────

/// A segmentation blob in frame coordinates with its median metric depth.
struct Blob {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    z: f32,
}

/// Depth for a detection: median of a 5×5 interior sample that falls inside
/// the metric depth cut. `None` → out of range, no sprite for this box.
fn blob_from_det(
    d: &Det,
    depth: &[f32],
    fw: u32,
    fh: u32,
    filter: ClassFilter,
) -> Option<Blob> {
    let mut zs = Vec::with_capacity(25);
    for sy in 0..5 {
        for sx in 0..5 {
            let x = d.x0 + (d.x1 - d.x0) * (sx as f32 + 0.5) / 5.0;
            let y = d.y0 + (d.y1 - d.y0) * (sy as f32 + 0.5) / 5.0;
            if x < 0.0 || y < 0.0 || x >= fw as f32 || y >= fh as f32 {
                continue;
            }
            let i = y as usize * fw as usize + x as usize;
            if let Some(&v) = depth.get(i) {
                if v.is_finite() && v >= filter.depth_near && v <= filter.depth_far {
                    zs.push(v);
                }
            }
        }
    }
    if zs.is_empty() {
        return None;
    }
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(Blob {
        x0: d.x0.max(0.0),
        y0: d.y0.max(0.0),
        x1: d.x1.min(fw as f32),
        y1: d.y1.min(fh as f32),
        z: zs[zs.len() / 2],
    })
}

fn put_px(out: &mut [u8], fw: u32, fh: u32, x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= fw as i32 || y >= fh as i32 {
        return;
    }
    let idx = ((y as u32 * fw + x as u32) as usize) * 4;
    out[idx] = rgb[0];
    out[idx + 1] = rgb[1];
    out[idx + 2] = rgb[2];
    out[idx + 3] = 255;
}

/// Fill an axis-aligned rounded rectangle.
fn fill_round_rect(
    out: &mut [u8],
    fw: u32,
    fh: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    r: f32,
    rgb: [u8; 3],
) {
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let r = r.max(0.0).min((x1 - x0) * 0.5).min((y1 - y0) * 0.5);
    let (a, b) = (x0 + r, x1 - r);
    let (ix0, ix1) = (a.min(b), a.max(b));
    let (a, b) = (y0 + r, y1 - r);
    let (iy0, iy1) = (a.min(b), a.max(b));
    let px0 = (x0.floor() as i32).max(0);
    let px1 = (x1.ceil() as i32).min(fw as i32);
    let py0 = (y0.floor() as i32).max(0);
    let py1 = (y1.ceil() as i32).min(fh as i32);
    for y in py0..py1 {
        for x in px0..px1 {
            let fx = (x as f32 + 0.5).max(ix0).min(ix1);
            let fy = (y as f32 + 0.5).max(iy0).min(iy1);
            let dx = x as f32 + 0.5 - fx;
            let dy = y as f32 + 0.5 - fy;
            if dx * dx + dy * dy <= r * r {
                put_px(out, fw, fh, x, y, rgb);
            }
        }
    }
}

/// Fill a circle.
fn fill_circle(out: &mut [u8], fw: u32, fh: u32, cx: f32, cy: f32, r: f32, rgb: [u8; 3]) {
    let px0 = ((cx - r).floor() as i32).max(0);
    let px1 = ((cx + r).ceil() as i32).min(fw as i32);
    let py0 = ((cy - r).floor() as i32).max(0);
    let py1 = ((cy + r).ceil() as i32).min(fh as i32);
    for y in py0..py1 {
        for x in px0..px1 {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            if dx * dx + dy * dy <= r * r {
                put_px(out, fw, fh, x, y, rgb);
            }
        }
    }
}

/// Cut a rounded-rect hole that reveals the background canvas (road
/// plane or black sky) instead of painting over it.
fn punch_round_rect(
    out: &mut [u8],
    bg: &[u8],
    fw: u32,
    fh: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    r: f32,
) {
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let r = r.max(0.0).min((x1 - x0) * 0.5).min((y1 - y0) * 0.5);
    let (a, b) = (x0 + r, x1 - r);
    let (ix0, ix1) = (a.min(b), a.max(b));
    let (a, b) = (y0 + r, y1 - r);
    let (iy0, iy1) = (a.min(b), a.max(b));
    let px0 = (x0.floor() as i32).max(0);
    let px1 = (x1.ceil() as i32).min(fw as i32);
    let py0 = (y0.floor() as i32).max(0);
    let py1 = (y1.ceil() as i32).min(fh as i32);
    for y in py0..py1 {
        for x in px0..px1 {
            let fx = (x as f32 + 0.5).max(ix0).min(ix1);
            let fy = (y as f32 + 0.5).max(iy0).min(iy1);
            let dx = x as f32 + 0.5 - fx;
            let dy = y as f32 + 0.5 - fy;
            if dx * dx + dy * dy <= r * r {
                let idx = ((y as u32 * fw + x as u32) as usize) * 4;
                out[idx..idx + 4].copy_from_slice(&bg[idx..idx + 4]);
            }
        }
    }
}

const CAR_SPRITE_ASPECT: f32 = 1.3;   // width / height
const MOTO_SPRITE_ASPECT: f32 = 0.8;  // width / height
const PERSON_SPRITE_ASPECT: f32 = 0.42; // width / height

/// Fit a sprite rectangle of the given aspect ratio inside a detection box,
/// centred horizontally and bottom-aligned, so sprites are never stretched.
fn fit_sprite_rect(x0: f32, y0: f32, x1: f32, y1: f32, aspect: f32) -> (f32, f32, f32, f32) {
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0.0 || h <= 0.0 || !aspect.is_finite() || aspect <= 0.0 {
        return (x0, y0, x1, y1);
    }
    let (nw, nh) = if w / h > aspect {
        (h * aspect, h)
    } else {
        (w, w / aspect)
    };
    let cx = (x0 + x1) * 0.5;
    (cx - nw * 0.5, y1 - nh, cx + nw * 0.5, y1)
}

/// Abstract mannequin figure (big round head, torso, arms, legs —
/// the reference "3D guy") fitted to the person blob, in red.
fn draw_person_figure(out: &mut [u8], fw: u32, fh: u32, b: &Blob) {
    let (x0, y0, x1, y1) = fit_sprite_rect(b.x0, b.y0, b.x1, b.y1, PERSON_SPRITE_ASPECT);
    let w = x1 - x0;
    let h = y1 - y0;
    if w < 6.0 || h < 10.0 {
        return;
    }
    let cx = (x0 + x1) * 0.5;
    let body = [210u8, 40, 40];
    let limb = [180u8, 30, 30];

    // Head: large round ball sitting just above the shoulders.
    let r = (0.15 * h).min(0.30 * w);
    fill_circle(out, fw, fh, cx, y0 + r, r, body);

    // Torso: rounded shoulders down to the hips.
    fill_round_rect(
        out, fw, fh,
        cx - 0.30 * w, y0 + 0.22 * h,
        cx + 0.30 * w, y0 + 0.64 * h,
        0.13 * w, body,
    );

    // Arms: capsules hanging beside the torso with a thin gap.
    let (a_top, a_bot) = (y0 + 0.26 * h, y0 + 0.62 * h);
    fill_round_rect(out, fw, fh, x0 + 0.02 * w, a_top, x0 + 0.17 * w, a_bot, 0.075 * w, limb);
    fill_round_rect(out, fw, fh, x1 - 0.17 * w, a_top, x1 - 0.02 * w, a_bot, 0.075 * w, limb);

    // Legs: two capsules with a notch between them.
    let l_top = y0 + 0.62 * h;
    fill_round_rect(out, fw, fh, cx - 0.28 * w, l_top, cx - 0.04 * w, y1, 0.11 * w, limb);
    fill_round_rect(out, fw, fh, cx + 0.04 * w, l_top, cx + 0.28 * w, y1, 0.11 * w, limb);
}

/// Abstract rounded car (front view: cabin + window + body + wheels)
/// fitted to the vehicle blob, in grayish tones. `bg` is the canvas
/// snapshot taken before any shapes were drawn, used to punch the
/// window hole through to whatever lies behind the car.
fn draw_car_shape(out: &mut [u8], bg: &[u8], fw: u32, fh: u32, b: &Blob, flow: Flow) {
    let (x0, y0, x1, y1) = fit_sprite_rect(b.x0, b.y0, b.x1, b.y1, CAR_SPRITE_ASPECT);
    let w = x1 - x0;
    let h = y1 - y0;
    if w < 8.0 || h < 6.0 {
        return;
    }
    let cx = (x0 + x1) * 0.5;
    let (body, dark) = match flow {
        Flow::Same => ([70u8, 130, 255], [40u8, 80, 160]),      // blue
        Flow::Oncoming => ([255u8, 140, 40], [160u8, 80, 20]), // orange
        Flow::Unknown => ([168u8, 172, 178], [96u8, 100, 106]), // gray
    };

    // Cabin.
    fill_round_rect(
        out, fw, fh,
        cx - 0.32 * w, y0 + 0.04 * h,
        cx + 0.32 * w, y0 + 0.46 * h,
        0.14 * w, body,
    );
    // Window: punch through to the background.
    punch_round_rect(
        out, bg, fw, fh,
        cx - 0.22 * w, y0 + 0.12 * h,
        cx + 0.22 * w, y0 + 0.36 * h,
        0.07 * w,
    );

    // Main body.
    fill_round_rect(
        out, fw, fh,
        x0 + 0.03 * w, y0 + 0.40 * h,
        x1 - 0.03 * w, y0 + 0.86 * h,
        0.16 * w, body,
    );

    // Wheels peeking out at the bottom corners.
    fill_round_rect(out, fw, fh, x0 + 0.06 * w, y0 + 0.78 * h, x0 + 0.26 * w, y1, 0.06 * w, dark);
    fill_round_rect(out, fw, fh, x1 - 0.26 * w, y0 + 0.78 * h, x1 - 0.06 * w, y1, 0.06 * w, dark);
}

/// Abstract scooter/motorcycle (front view: handlebar with grips,
/// head block, framed body with cut-out, front wheel) fitted to the
/// bike blob, in grayish tones. `bg` punches the frame cut-out.
fn draw_moto_shape(out: &mut [u8], bg: &[u8], fw: u32, fh: u32, b: &Blob) {
    let (x0, y0, x1, y1) = fit_sprite_rect(b.x0, b.y0, b.x1, b.y1, MOTO_SPRITE_ASPECT);
    let w = x1 - x0;
    let h = y1 - y0;
    if w < 6.0 || h < 8.0 {
        return;
    }
    let cx = (x0 + x1) * 0.5;
    let body = [168u8, 172, 178]; // light silver
    let dark = [96u8, 100, 106];  // darker gray wheel

    // Handlebar with round grips at both ends.
    fill_circle(out, fw, fh, x0 + 0.08 * w, y0 + 0.10 * h, 0.07 * w, body);
    fill_circle(out, fw, fh, x1 - 0.08 * w, y0 + 0.10 * h, 0.07 * w, body);
    fill_round_rect(out, fw, fh, x0 + 0.10 * w, y0 + 0.06 * h, x1 - 0.10 * w, y0 + 0.14 * h, 0.04 * w, body);

    // Stem down to the head block.
    fill_round_rect(out, fw, fh, cx - 0.05 * w, y0 + 0.12 * h, cx + 0.05 * w, y0 + 0.26 * h, 0.02 * w, body);

    // Head block (headlight/seat mass).
    fill_round_rect(
        out, fw, fh,
        cx - 0.24 * w, y0 + 0.22 * h,
        cx + 0.24 * w, y0 + 0.46 * h,
        0.12 * w, body,
    );

    // Frame with a rectangular cut-out punched to the background.
    fill_round_rect(
        out, fw, fh,
        cx - 0.30 * w, y0 + 0.44 * h,
        cx + 0.30 * w, y0 + 0.80 * h,
        0.10 * w, body,
    );
    punch_round_rect(
        out, bg, fw, fh,
        cx - 0.14 * w, y0 + 0.52 * h,
        cx + 0.14 * w, y0 + 0.68 * h,
        0.05 * w,
    );

    // Front wheel: vertical capsule over the lower frame.
    fill_round_rect(out, fw, fh, cx - 0.11 * w, y0 + 0.72 * h, cx + 0.11 * w, y1, 0.055 * w, dark);
}

/// Compose the FSD view: black canvas, flat road plane, gray car/moto
/// shapes, red mannequin figures.
// ─── SORT tracker ───────────────────────────────────────────────────────────
/// Constant-velocity track. IoU association + coasting through missed
/// frames so sprites don't flicker when a detector skips a frame.
struct Track {
    id: u32,
    b: [f32; 4], // x0, y0, x1, y1
    vel: [f32; 4],
    score: f32,
    cls: u8,
    hits: u32,
    age: u32, // frames since the last matched detection
}

struct SortTracker {
    tracks: Vec<Track>,
    next_id: u32,
    max_age: u32,
}

impl SortTracker {
    fn new() -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            max_age: 5,
        }
    }

    /// Feed this frame's detections; returns stabilized boxes (coasting
    /// tracks keep reporting their predicted position), with stable ids
    /// and whether each was matched this frame.
    fn update(&mut self, dets: &[Det]) -> Vec<TrackedDet> {
        // 1. Predict with the constant-velocity model.
        for t in &mut self.tracks {
            for k in 0..4 {
                t.b[k] += t.vel[k];
            }
        }

        // 2. Associate detections ↔ tracks.
        //    Pass 1: Hungarian on cost = 1 − IoU for overlapping boxes.
        //    Pass 2: fallback for fast-moving boxes with zero overlap.
        let n_t = self.tracks.len();
        let n_d = dets.len();
        let mut matched_t = vec![false; n_t];
        let mut matched_d = vec![false; n_d];
        if n_t > 0 && n_d > 0 {
            let n = n_t.max(n_d);
            let mut cost = vec![vec![1.0f32; n]; n];
            for (ti, t) in self.tracks.iter().enumerate() {
                for (di, d) in dets.iter().enumerate() {
                    cost[ti][di] = 1.0 - iou_xyxy(
                        (t.b[0], t.b[1], t.b[2], t.b[3]),
                        (d.x0, d.y0, d.x1, d.y1),
                    );
                }
            }
            let assign = hungarian(&cost);
            for (ti, &di) in assign.iter().enumerate() {
                if ti >= n_t || di >= n_d {
                    continue;
                }
                if 1.0 - cost[ti][di] < 0.3 {
                    continue; // too little overlap to be the same object
                }
                matched_t[ti] = true;
                matched_d[di] = true;
                apply_track_match(&mut self.tracks[ti], dets[di]);
            }
        }

        // Pass 2: only consider tracks/detections not already well matched.
        let rem_t: Vec<usize> = (0..n_t).filter(|&i| !matched_t[i]).collect();
        let rem_d: Vec<usize> = (0..n_d).filter(|&i| !matched_d[i]).collect();
        if !rem_t.is_empty() && !rem_d.is_empty() {
            let (nt, nd) = (rem_t.len(), rem_d.len());
            let n = nt.max(nd);
            let mut cost = vec![vec![2.0f32; n]; n];
            for (ri, &ti) in rem_t.iter().enumerate() {
                for (ci, &di) in rem_d.iter().enumerate() {
                    if let Some(c) = fallback_cost(&self.tracks[ti], &dets[di]) {
                        cost[ri][ci] = c;
                    }
                }
            }
            let assign = hungarian(&cost);
            for (ri, &ci) in assign.iter().enumerate() {
                if ri >= nt || ci >= nd || cost[ri][ci] >= 2.0 {
                    continue;
                }
                let ti = rem_t[ri];
                let di = rem_d[ci];
                matched_t[ti] = true;
                matched_d[di] = true;
                apply_track_match(&mut self.tracks[ti], dets[di]);
            }
        }

        // 3. Unmatched detections start new tracks.
        for (di, &m) in matched_d.iter().enumerate() {
            if m {
                continue;
            }
            let d = dets[di];
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            self.tracks.push(Track {
                id,
                b: [d.x0, d.y0, d.x1, d.y1],
                vel: [0.0; 4],
                score: d.score,
                cls: d.cls,
                hits: 1,
                age: 0,
            });
        }

        // 4. Unmatched tracks coast on prediction, then die.
        let max_age = self.max_age;
        let mut kept = Vec::with_capacity(self.tracks.len());
        for (ti, mut t) in std::mem::take(&mut self.tracks).into_iter().enumerate() {
            if ti >= n_t || !matched_t[ti] {
                t.age += 1;
            }
            if t.age <= max_age {
                kept.push(t);
            }
        }
        self.tracks = kept;
        if self.tracks.len() > 128 {
            self.tracks.truncate(128);
        }

        self.tracks
            .iter()
            .map(|t| TrackedDet {
                det: Det {
                    x0: t.b[0],
                    y0: t.b[1],
                    x1: t.b[2],
                    y1: t.b[3],
                    score: t.score,
                    cls: t.cls,
                },
                id: t.id,
                matched: t.age == 0,
                age: t.age,
            })
            .collect()
    }
}

/// Update a track from an associated detection.
fn apply_track_match(t: &mut Track, det: Det) {
    let target = [det.x0, det.y0, det.x1, det.y1];
    for k in 0..4 {
        let delta = target[k] - t.b[k];
        t.vel[k] = t.vel[k] * 0.5 + delta * 0.5;
        t.b[k] = target[k];
    }
    t.score = det.score;
    t.cls = det.cls;
    t.hits += 1;
    t.age = 0;
}

/// Fallback association cost (0..1) for boxes with low IoU: same semantic
/// group, similar area (<2x), and close centres. `None` if not eligible.
fn fallback_cost(t: &Track, d: &Det) -> Option<f32> {
    let group = yolo_group(d.cls);
    if group == ObjClass::Other || yolo_group(t.cls) != group {
        return None;
    }
    let tw = (t.b[2] - t.b[0]).max(0.0);
    let th = (t.b[3] - t.b[1]).max(0.0);
    let dw = (d.x1 - d.x0).max(0.0);
    let dh = (d.y1 - d.y0).max(0.0);
    let ta = tw * th;
    let da = dw * dh;
    if ta <= 0.0 || da <= 0.0 {
        return None;
    }
    if ta.max(da) / ta.min(da) >= 2.0 {
        return None;
    }
    let tcx = (t.b[0] + t.b[2]) * 0.5;
    let tcy = (t.b[1] + t.b[3]) * 0.5;
    let dcx = (d.x0 + d.x1) * 0.5;
    let dcy = (d.y0 + d.y1) * 0.5;
    let dist = ((tcx - dcx).powi(2) + (tcy - dcy).powi(2)).sqrt();
    let limit = match group {
        ObjClass::Person => 0.8 * th.max(dh),
        ObjClass::Vehicle | ObjClass::Moto => 0.6 * tw.max(dw),
        ObjClass::Other => return None,
    };
    if limit <= 0.0 || dist > limit {
        return None;
    }
    Some((dist / limit).clamp(0.0, 1.0))
}

/// Hungarian assignment (Kuhn–Munkres / Jonker-Volgenant) minimizing the
/// total cost of a rectangular matrix. Returns the chosen column for each
/// row (`usize::MAX` = unassigned).
fn hungarian(cost: &[Vec<f32>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    let m = cost[0].len();
    if m == 0 {
        return vec![usize::MAX; n];
    }
    let mut u = vec![0.0f32; n + 1];
    let mut v = vec![0.0f32; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f32::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f32::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut ans = vec![usize::MAX; n];
    for j in 1..=m {
        if p[j] != 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    ans
}

fn fsd_vector_render(
    out: &mut [u8],
    depth: &[f32],
    scene: &FsdScene,
    fw: u32,
    fh: u32,
    filter: ClassFilter,
) {
    // 1. Base: black everywhere, flat dark gray on the road plane.
    //    Per-column horizon = topmost road pixel. Columns occluded by an
    //    object borrow their neighbours' horizon via a ±96 px sliding-window
    //    min, so objects standing on the road don't leave black holes;
    //    above the horizon (sky, buildings) stays black.
    let mut horizon = vec![fh; fw as usize];
    if filter.road {
        for fx in 0..fw as usize {
            for fy in 0..fh as usize {
                let i = fy * fw as usize + fx;
                if !depth[i].is_finite() {
                    continue;
                }
                if scene.road[i] {
                    horizon[fx] = fy as u32;
                    break;
                }
            }
        }
        let w = 96usize;
        horizon = (0..fw as usize)
            .map(|x| {
                let lo = x.saturating_sub(w);
                let hi = (x + w + 1).min(fw as usize);
                horizon[lo..hi].iter().copied().min().unwrap_or(fh)
            })
            .collect();
    }
    for (i, d) in depth.iter().enumerate() {
        let px = i * 4;
        out[px + 3] = 255;
        if !d.is_finite() || *d < filter.depth_near || *d > filter.depth_far {
            continue;
        }
        if filter.road {
            let fx = i as u32 % fw;
            let fy = i as u32 / fw;
            if scene.lane[i] {
                out[px] = 235;
                out[px + 1] = 205;
                out[px + 2] = 70;
            } else if scene.road[i] || fy >= horizon[fx as usize] {
                out[px] = 44;
                out[px + 1] = 44;
                out[px + 2] = 44;
            }
        }
    }

    // 2. Snapshot the base canvas so sprite windows punch through it.
    let bg = out.to_vec();

    let mut cars = Vec::new();
    let mut bikes = Vec::new();
    let mut people = Vec::new();
    for (idx, td) in scene.boxes.iter().enumerate() {
        let d = &td.det;
        let Some(b) = blob_from_det(d, depth, fw, fh, filter) else {
            continue;
        };
        match yolo_group(d.cls) {
            ObjClass::Vehicle if filter.vehicles => {
                let foot_x = ((d.x0 + d.x1) * 0.5).max(0.0) as usize;
                let foot_y = d.y1.max(0.0) as usize;
                let side = lane_side(&scene.lane, fw, fh, foot_x, foot_y);
                let flow = scene.box_flow.get(idx).copied()
                    .filter(|f| *f != Flow::Unknown)
                    .or_else(|| side.and_then(|s| scene.side_flow[side_index(s)]))
                    .unwrap_or(Flow::Unknown);
                cars.push((b, flow));
            }
            ObjClass::Moto if filter.motos => bikes.push(b),
            ObjClass::Person if filter.persons => people.push(b),
            _ => {}
        }
    }

    // Far → near so nearer shapes overlap the ones behind them.
    cars.sort_by(|a, b| b.0.z.partial_cmp(&a.0.z).unwrap());
    bikes.sort_by(|a, b| b.z.partial_cmp(&a.z).unwrap());
    people.sort_by(|a, b| b.z.partial_cmp(&a.z).unwrap());

    for (b, flow) in &cars {
        draw_car_shape(out, &bg, fw, fh, b, *flow);
    }
    for b in &bikes {
        draw_moto_shape(out, &bg, fw, fh, b);
    }
    // Persons last so riders sit on top of their bikes.
    for b in &people {
        draw_person_figure(out, fw, fh, b);
    }
}

fn enumerate_windows() -> Vec<CaptureTarget> {
    let mut targets = vec![CaptureTarget::fullscreen()];
    if let Ok(windows) = xcap::Window::all() {
        for w in windows {
            if let Ok(title) = w.title() {
                if !title.is_empty() {
                    let label = window_label(w.pid().unwrap_or(0), &title);
                    targets.push(CaptureTarget { title, label, is_fullscreen: false, id: w.id().ok() });
                }
            }
        }
    }
    let labels: Vec<String> = targets.iter().map(|t| t.label.clone()).collect();
    for t in targets.iter_mut() {
        if labels.iter().filter(|l| **l == t.label).count() > 1 {
            let hint: String = t.title.chars().take(24).collect();
            t.label = format!("{} — {}", t.label, hint);
        }
    }
    targets
}

fn window_label(pid: u32, title: &str) -> String {
    if let Some(name) = process_name(pid) {
        if let Some(friendly) = friendly_app_name(&name) {
            return friendly;
        }
        let mut c = name.chars();
        return match c.next() {
            Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
            None => title.to_string(),
        };
    }
    if let Some((_, app)) = title.rsplit_once(" - ").or_else(|| title.rsplit_once(" — ")) {
        let app = app.trim();
        if !app.is_empty() { return app.to_string(); }
    }
    title.to_string()
}

fn process_name(pid: u32) -> Option<String> {
    if pid == 0 { return None; }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 1024];
        let mut size = buf.len() as u32;
        let result = QueryFullProcessImageNameW(handle, PROCESS_NAME_FORMAT(0), PWSTR(buf.as_mut_ptr()), &mut size);
        let _ = CloseHandle(handle);
        result.ok()?;
        let path = String::from_utf16_lossy(&buf[..size as usize]);
        std::path::Path::new(&path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
    }
}

fn friendly_app_name(exe: &str) -> Option<String> {
    let name = match exe.to_ascii_lowercase().as_str() {
        "brave" => "Brave Browser",
        "chrome" => "Google Chrome",
        "msedge" => "Microsoft Edge",
        "firefox" => "Mozilla Firefox",
        "opera" => "Opera",
        "vivaldi" => "Vivaldi",
        "chromium" => "Chromium",
        "code" => "Visual Studio Code",
        "spotify" => "Spotify",
        "discord" => "Discord",
        "steam" => "Steam",
        "telegram" => "Telegram",
        "whatsapp" => "WhatsApp",
        "explorer" => "File Explorer",
        "searchhost" | "searchapp" => "Windows Search",
        "urbanomnidetect-gui" => "UrbanOmniDetect GUI",
        _ => return None,
    };
    Some(name.to_string())
}

// ─── Region Selector ───────────────────────────────────────────────────────
struct RegionSelector {
    start_pos: Option<Pos2>,
    current_pos: Option<Pos2>,
    selecting: bool,
}

impl RegionSelector {
    fn new() -> Self { Self { start_pos: None, current_pos: None, selecting: false } }
    fn start(&mut self, pos: Pos2) { self.start_pos = Some(pos); self.current_pos = Some(pos); self.selecting = true; }
    fn update(&mut self, pos: Pos2) { if self.selecting { self.current_pos = Some(pos); } }
    fn reset(&mut self) { self.selecting = false; self.start_pos = None; self.current_pos = None; }
    fn cancel(&mut self) { self.reset(); }
    fn is_selecting(&self) -> bool { self.selecting }
    fn rect(&self) -> Option<Rect> {
        if let (Some(s), Some(e)) = (self.start_pos, self.current_pos) {
            Some(Rect::from_min_max(Pos2::new(s.x.min(e.x), s.y.min(e.y)), Pos2::new(s.x.max(e.x), s.y.max(e.y))))
        } else { None }
    }
}

// ─── Shared State ──────────────────────────────────────────────────────────
struct SharedState {
    model: Arc<Mutex<Option<DepthModel>>>,
    capture_region: Arc<Mutex<Option<CaptureRegion>>>,
    capture_target: Arc<Mutex<CaptureTarget>>,
    available_targets: Arc<Mutex<Vec<CaptureTarget>>>,
    last_frame: Arc<Mutex<Option<FrameData>>>,
    running: Arc<AtomicBool>,
    selector: Arc<Mutex<RegionSelector>>,
    app_state: Arc<Mutex<AppState>>,
    fps: Arc<AtomicU32>,
    target_fps: Arc<AtomicU32>,
    last_error: Arc<Mutex<Option<String>>>,
    selection_screenshot: Arc<Mutex<Option<ImageBuffer<Rgba<u8>, Vec<u8>>>>>,
    selection_origin: Arc<Mutex<(i32, i32)>>,
    screenshot_version: Arc<AtomicU64>,
    model_loaded: Arc<AtomicBool>,
    det_model: Arc<Mutex<Option<DetModel>>>,
    road_model: Arc<Mutex<Option<RoadModel>>>,
    mono3d_model: Arc<Mutex<Option<Mono3dModel>>>,
    det_loaded: Arc<AtomicBool>,
    frame_version: Arc<AtomicU64>,
    colormap: Arc<Mutex<Colormap>>,
    class_filter: Arc<Mutex<ClassFilter>>,
}

impl SharedState {
    fn new(env: Environment) -> Self {
        let model = Arc::new(Mutex::new(None));
        let model_clone = model.clone();
        let env_clone = env.clone();
        let model_loaded = Arc::new(AtomicBool::new(false));
        let model_loaded_clone = model_loaded.clone();

        thread::spawn(move || {
            let model_path = resolve_model_path();
            println!("Model path: {}", model_path.display());
            let model_path = model_path.to_string_lossy().into_owned();
            match DepthModel::new(&env_clone, &model_path) {
                Ok(m) => { *model_clone.lock() = Some(m); model_loaded_clone.store(true, Ordering::SeqCst); }
                Err(e) => { eprintln!("Failed to load model: {}", e); }
            }
        });

        // Object detector + road model load in parallel with depth — they
        // make the FSD view (boxes from YOLOv5s, road from YOLOPv2's DA head).
        let det_model = Arc::new(Mutex::new(None));
        let det_model_clone = det_model.clone();
        let road_model = Arc::new(Mutex::new(None));
        let road_model_clone = road_model.clone();
        let det_loaded = Arc::new(AtomicBool::new(false));
        let det_loaded_clone = det_loaded.clone();
        let det_env = env.clone();
        thread::spawn(move || {
            let det_path = resolve_model_file(DET_MODEL_PATH);
            println!("Detector path: {}", det_path.display());
            let det_path = det_path.to_string_lossy().into_owned();
            match DetModel::new(&det_env, &det_path) {
                Ok(m) => { *det_model_clone.lock() = Some(m); det_loaded_clone.store(true, Ordering::SeqCst); }
                Err(e) => { eprintln!("Failed to load object detector: {}", e); }
            }
            let road_path = resolve_model_file(YOLO_MODEL_PATH);
            println!("Road model path: {}", road_path.display());
            let road_path = road_path.to_string_lossy().into_owned();
            match RoadModel::new(&det_env, &road_path) {
                Ok(m) => { *road_model_clone.lock() = Some(m); }
                Err(e) => { eprintln!("Failed to load road model: {}", e); }
            }
        });

        // Mono3D loads in its own thread so its 34 MB session never delays the
        // detector/road/depth preview.
        let mono3d_model = Arc::new(Mutex::new(None));
        let mono3d_clone = mono3d_model.clone();
        let mono3d_env = env.clone();
        thread::spawn(move || {
            let path = resolve_model_file(MONO3D_MODEL_PATH);
            println!("Mono3D model path: {}", path.display());
            let path = path.to_string_lossy().into_owned();
            match Mono3dModel::new(&mono3d_env, &path) {
                Ok(m) => { *mono3d_clone.lock() = Some(m); }
                Err(e) => { eprintln!("Failed to load Mono3D model: {}", e); }
            }
        });

        let available_targets = enumerate_windows();

        Self {
            model,
            capture_region: Arc::new(Mutex::new(None)),
            capture_target: Arc::new(Mutex::new(CaptureTarget::fullscreen())),
            available_targets: Arc::new(Mutex::new(available_targets)),
            last_frame: Arc::new(Mutex::new(None)),
            running: Arc::new(AtomicBool::new(false)),
            selector: Arc::new(Mutex::new(RegionSelector::new())),
            app_state: Arc::new(Mutex::new(AppState::Idle)),
            fps: Arc::new(AtomicU32::new(0)),
            target_fps: Arc::new(AtomicU32::new(DEFAULT_FPS)),
            last_error: Arc::new(Mutex::new(None)),
            selection_screenshot: Arc::new(Mutex::new(None)),
            selection_origin: Arc::new(Mutex::new((0, 0))),
            screenshot_version: Arc::new(AtomicU64::new(0)),
            model_loaded,
            det_model,
            road_model,
            mono3d_model,
            det_loaded,
            frame_version: Arc::new(AtomicU64::new(0)),
            colormap: Arc::new(Mutex::new(Colormap::Gray)),
            class_filter: Arc::new(Mutex::new(ClassFilter::default())),
        }
    }

    fn start_detection(&self) {
        if self.capture_region.lock().is_some() && !self.running.load(Ordering::SeqCst) {
            self.running.store(true, Ordering::SeqCst);
            *self.app_state.lock() = AppState::Detecting;
            self.clear_error();
            self.spawn_worker();
        }
    }

    fn start_fullscreen_test(&self) {
        if !self.running.load(Ordering::SeqCst) {
            if let Ok(monitors) = xcap::Monitor::all() {
                let monitor = monitors.iter()
                    .find(|m| m.is_primary().unwrap_or(false))
                    .or_else(|| monitors.first());
                if let Some(monitor) = monitor {
                    if let (Ok(x), Ok(y), Ok(w), Ok(h)) = (monitor.x(), monitor.y(), monitor.width(), monitor.height()) {
                        let fullscreen_region = CaptureRegion { x, y, width: w, height: h };
                        *self.capture_region.lock() = Some(fullscreen_region);
                    }
                }
            }
            self.running.store(true, Ordering::SeqCst);
            *self.app_state.lock() = AppState::Detecting;
            self.clear_error();
            self.spawn_worker();
        }
    }

    fn stop_detection(&self) {
        self.running.store(false, Ordering::SeqCst);
        let state = *self.app_state.lock();
        if state != AppState::Selecting {
            *self.app_state.lock() = if self.capture_region.lock().is_some() { AppState::BoxDrawn } else { AppState::Idle };
        }
    }

    fn start_selection(&self) {
        self.stop_detection();
        self.selector.lock().reset();
        match capture_selection_screenshot() {
            Ok((image, origin)) => {
                *self.selection_screenshot.lock() = Some(image);
                *self.selection_origin.lock() = origin;
                self.screenshot_version.fetch_add(1, Ordering::SeqCst);
                self.clear_error();
                *self.app_state.lock() = AppState::Selecting;
            }
            Err(e) => {
                *self.last_error.lock() = Some(format!("Screenshot failed: {}", e));
            }
        }
    }

    fn apply_selection(&self, region: CaptureRegion) {
        self.selector.lock().reset();
        *self.capture_region.lock() = Some(region);
        *self.app_state.lock() = AppState::BoxDrawn;
    }

    fn retry_selection(&self) {
        self.selector.lock().reset();
    }

    fn cancel_selection(&self) {
        self.selector.lock().cancel();
        let state = *self.app_state.lock();
        if state == AppState::Selecting {
            *self.app_state.lock() = if self.capture_region.lock().is_some() { AppState::BoxDrawn } else { AppState::Idle };
        }
    }

    fn update_selection(&self, pos: Pos2) { self.selector.lock().update(pos); }

    fn refresh_targets(&self) { *self.available_targets.lock() = enumerate_windows(); }

    fn clear_error(&self) { *self.last_error.lock() = None; }
    fn get_error(&self) -> Option<String> { self.last_error.lock().clone() }

    fn set_target_fps(&self, fps: u32) {
        let fps = fps.clamp(MIN_FPS, MAX_FPS);
        self.target_fps.store(fps, Ordering::SeqCst);
    }

    fn get_target_fps(&self) -> u32 { self.target_fps.load(Ordering::SeqCst) }

    fn get_app_state(&self) -> AppState { *self.app_state.lock() }
    fn get_selection_rect(&self) -> Option<Rect> { self.selector.lock().rect() }

    fn spawn_worker(&self) {
        let capture_region = self.capture_region.clone();
        let capture_target = self.capture_target.clone();
        let model = self.model.clone();
        let last_frame = self.last_frame.clone();
        let running = self.running.clone();
        let fps_counter = self.fps.clone();
        let target_fps = self.target_fps.clone();
        let last_error = self.last_error.clone();
        let frame_version = self.frame_version.clone();
        let app_state = self.app_state.clone();
        let colormap = self.colormap.clone();
        let det_model = self.det_model.clone();
        let road_model = self.road_model.clone();
        let mono3d_model = self.mono3d_model.clone();
        let class_filter = self.class_filter.clone();

        thread::spawn(move || {
            let mut frame_count = 0;
            let mut last_fps_time = Instant::now();
            let mut tracker = SortTracker::new();
            let worker_start = Instant::now();
            let mut estimator = DirectionEstimator::new(0.0, 14.0);
            let mut side_flows: [Option<(Flow, f32)>; 3] = [None; 3];

            while running.load(Ordering::SeqCst) {
                let frame_start = Instant::now();

                let frame_result = catch_unwind(AssertUnwindSafe(|| {
                    let region_opt = *capture_region.lock();
                    let Some(region) = region_opt else { return; };
                    let target = capture_target.lock().clone();
                    let capture_start = Instant::now();
                    let capture_t = worker_start.elapsed().as_secs_f32();
                    // V2T_TEST_IMAGE=<path>: feed a still image instead of the
                    // screen (deterministic end-to-end testing).
                    let result = if let Ok(test_path) = std::env::var("V2T_TEST_IMAGE") {
                        image::open(&test_path)
                            .map(|i| i.to_rgba8())
                            .map_err(|e| anyhow::anyhow!("Failed to load test image: {}", e))
                    } else if target.is_fullscreen {
                        capture_screen_region(region)
                    } else {
                        capture_window_region(&target, region)
                    };
                    let capture_ms = capture_start.elapsed().as_secs_f32() * 1000.0;

                    match result {
                        Ok(frame) => {
                            let (fw, fh) = frame.dimensions();
                            let input = preprocess_image(&frame);
                            let infer_start = Instant::now();
                            let mut maps = {
                                let mut model_guard = model.lock();
                                if let Some(model) = model_guard.as_mut() {
                                    // Retry inference up to 3 times on transient errors
                                    let mut last_err = None;
                                    let mut maps = None;
                                    for _ in 0..3 {
                                        match model.infer(input.clone()) {
                                            Ok(m) => { maps = Some(m); last_err = None; break; }
                                            Err(e) => {
                                                last_err = Some(e);
                                                thread::sleep(Duration::from_millis(5));
                                            }
                                        }
                                    }
                                    if let Some(e) = last_err {
                                        let err = format!("Inference error after retries: {}", e);
                                        *last_error.lock() = Some(err.clone());
                                        eprintln!("{}", err);
                                        None
                                    } else {
                                        maps
                                    }
                                } else { None }
                            };
                            // Convert raw model depth to metres before any other use.
                            if let Some(m) = maps.as_mut() {
                                let lb = Letterbox::for_frame(fw, fh);
                                let focal = 0.5 * lb.new_w as f32
                                    / (HFOV_DEG.to_radians() * 0.5).tan();
                                let depth_scale = focal / 300.0;
                                for d in &mut m.depth {
                                    *d *= depth_scale;
                                }
                            }
                            let lb_frame = Letterbox::for_frame(fw, fh);
                            let frame_depth = maps
                                .as_ref()
                                .map(|m| frame_depth_map(m, fw, fh, lb_frame));
                            let inference_ms = infer_start.elapsed().as_secs_f32() * 1000.0;

                            // Detection (YOLOv5s) + road/lane masks (YOLOPv2):
                            // boxes feed the sprites, the drivable area feeds
                            // the road plane, and lanes give vehicle side.
                            // Both share the 640x640 letterbox.
                            let filter = *class_filter.lock();
                            let yolo_start = Instant::now();
                            let fsd_scene = {
                                let lb_y = Letterbox::for_yolo(fw, fh);
                                let input_y = preprocess_yolo(&frame, lb_y);
                                let boxes = det_model.lock().as_mut().and_then(|m| {
                                    m.infer(input_y.clone(), lb_y, fw, fh)
                                        .map_err(|e| eprintln!("Detection error: {}", e))
                                        .ok()
                                });
                                let tracked = boxes.map(|b| tracker.update(&b));
                                let live_ids: Vec<u32> = tracked
                                    .as_ref()
                                    .map(|t| t.iter().map(|d| d.id).collect())
                                    .unwrap_or_default();
                                estimator.retain(&live_ids);
                                tracked.map(|tracked| {
                                    let n = (fw * fh) as usize;
                                    let (road, lane) = road_model.lock().as_mut()
                                        .and_then(|m| {
                                            m.infer(input_y.clone(), lb_y, fw, fh)
                                                .map_err(|e| eprintln!("Road error: {}", e))
                                                .ok()
                                        })
                                        .unwrap_or_else(|| (vec![false; n], vec![false; n]));

                                    // Mono3D gives each vehicle's yaw directly. Run it
                                    // only when there is at least one matched vehicle.
                                    let need_mono = filter.vehicles
                                        && tracked.iter().any(|td| {
                                            td.matched && yolo_group(td.det.cls) == ObjClass::Vehicle
                                        });
                                    let monos = if need_mono {
                                        mono3d_model.lock().as_mut().and_then(|m| {
                                            m.infer(&frame)
                                                .map_err(|e| eprintln!("Mono3D error: {}", e))
                                                .ok()
                                        }).unwrap_or_default()
                                    } else {
                                        Vec::new()
                                    };

                                    let mut box_flow = vec![Flow::Unknown; tracked.len()];
                                    let mut box_yaw = vec![None; tracked.len()];
                                    for (idx, td) in tracked.iter().enumerate() {
                                        if yolo_group(td.det.cls) != ObjClass::Vehicle {
                                            continue;
                                        }
                                        let matched = best_mono_match(&td.det, &monos);
                                        let model_flow = matched
                                            .map(|m| flow_from_pose(m.x, m.z, m.theta))
                                            .unwrap_or(Flow::Unknown);
                                        if let Some(m) = matched {
                                            if m.theta.is_finite() {
                                                box_yaw[idx] = Some(m.theta);
                                            }
                                        }
                                        // Keep the old distance-trend estimator warm
                                        // as a fallback when Mono3D has no match.
                                        let mut temporal_flow = Flow::Unknown;
                                        if td.matched {
                                            if let Some(depth) = frame_depth.as_ref() {
                                                if let Some(blob) = blob_from_det(&td.det, depth, fw, fh, filter) {
                                                    temporal_flow = estimator.observe(td.id, capture_t, blob.z);
                                                }
                                            }
                                        }
                                        let flow = if model_flow != Flow::Unknown {
                                            model_flow
                                        } else {
                                            temporal_flow
                                        };
                                        box_flow[idx] = flow;
                                        if flow == Flow::Unknown {
                                            continue;
                                        }
                                        let foot_x = ((td.det.x0 + td.det.x1) * 0.5).max(0.0) as usize;
                                        let foot_y = td.det.y1.max(0.0) as usize;
                                        if let Some(side) = lane_side(&lane, fw, fh, foot_x, foot_y) {
                                            side_flows[side_index(side)] = Some((flow, capture_t));
                                        }
                                    }
                                    let mut side_flow = [None; 3];
                                    for i in 0..3 {
                                        if let Some((flow, ts)) = side_flows[i] {
                                            if capture_t - ts <= 3.0 {
                                                side_flow[i] = Some(flow);
                                            } else {
                                                side_flows[i] = None;
                                            }
                                        }
                                    }
                                    FsdScene { boxes: tracked, box_flow, box_yaw, road, lane, side_flow }
                                })
                            };
                            let yolo_ms = yolo_start.elapsed().as_secs_f32() * 1000.0;
                            // V2T_DUMP: save the raw captured frame before rendering.
                            if std::env::var("V2T_DUMP").is_ok() && frame_count % 30 == 0 {
                                let _ = frame.save("C:\\Users\\Ankit\\AppData\\Local\\Temp\\opencode\\raw_frame.png");
                            }
                            // Before the models finish loading, show the raw frame.
                            let (image, depth_min, depth_max) = match frame_depth.as_ref() {
                                Some(depth) => {
                                    let cm = *colormap.lock();
                                    let (img, lo, hi) =
                                        colorize_depth(depth, fsd_scene.as_ref(), fw, fh, cm, filter);
                                    (img, lo, hi)
                                }
                                None => (frame, 0.0, 0.0),
                            };

                            *last_frame.lock() = Some(FrameData { image, depth_min, depth_max, inference_ms, capture_ms });
                            frame_version.fetch_add(1, Ordering::SeqCst);

                            // V2T_DUMP=1: save the FSD render + seg class map every 30 frames.
                            if std::env::var("V2T_DUMP").is_ok() && frame_count % 30 == 0 {
                                let dump = "C:\\Users\\Ankit\\AppData\\Local\\Temp\\opencode";
                                if let Some(maps) = maps.as_ref() {
                                    // Sky-mask stats.
                                    let n = maps.sky.len();
                                    let sky_over = maps.sky.iter().filter(|&&s| s >= SKY_THRESHOLD).count();
                                    let smin = maps.sky.iter().cloned().fold(f32::INFINITY, f32::min);
                                    let smax = maps.sky.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                    let dvals: Vec<f32> = maps.depth.iter().copied().filter(|d| d.is_finite()).collect();
                                    let dmin = dvals.iter().cloned().fold(f32::INFINITY, f32::min);
                                    let dmax = dvals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                    println!("DUMP sky>=thr: {}/{} ({:.0}%), sky range {:.3}..{:.3}, depth range {:.2}..{:.2}",
                                        sky_over, n, sky_over as f32 * 100.0 / n as f32, smin, smax, dmin, dmax);
                                    // Plain depth render (no filter) for comparison.
                                    let cf = ClassFilter { enabled: false, depth_far: 1e9, ..Default::default() };
                                    let depth_plain = frame_depth.as_ref().unwrap();
                                    let (plain, _, _) = colorize_depth(depth_plain, None, fw, fh, Colormap::Gray, cf);
                                    let _ = plain.save(format!("{}\\depth_plain.png", dump));
                                }
                                let fd = last_frame.lock();
                                if let Some(fd) = fd.as_ref() {
                                    let _ = fd.image.save(format!("{}\\fsd_out.png", dump));
                                    println!("Dumped fsd_out.png ({}x{})", fd.image.width(), fd.image.height());
                                }
                                drop(fd);
                                if let Some(scene) = fsd_scene.as_ref() {
                                    let road_px = scene.road.iter().filter(|&&b| b).count();
                                    let lane_px = scene.lane.iter().filter(|&&b| b).count();
                                    println!(
                                        "DUMP: {} tracked dets, road {}/{} px, lane {}/{} px",
                                        scene.boxes.len(),
                                        road_px,
                                        scene.road.len(),
                                        lane_px,
                                        scene.lane.len()
                                    );
                                    for td in &scene.boxes {
                                        let d = &td.det;
                                        println!(
                                            "  DET id={} matched={} cls={} score={:.2} group={:?} box=({:.0},{:.0},{:.0},{:.0})",
                                            td.id, td.matched, d.cls, d.score, yolo_group(d.cls),
                                            d.x0, d.y0, d.x1, d.y1
                                        );
                                    }
                                    let mut vis = image::RgbaImage::new(fw, fh);
                                    for (i, &r) in scene.road.iter().enumerate() {
                                        let v = if r { 255 } else { 0 };
                                        vis.put_pixel(
                                            i as u32 % fw,
                                            i as u32 / fw,
                                            image::Rgba([v, v, v, 255]),
                                        );
                                    }
                                    let _ = vis.save(format!("{}\\road_live.png", dump));
                                }
                            }
                            
                            // Print timing every 30 frames
                            static FRAME_COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                            let fc = FRAME_COUNTER.fetch_add(1, Ordering::Relaxed);
                            if fc % 30 == 0 {
                                eprintln!("Timing: capture={:.1}ms depth={:.1}ms detect={:.1}ms total={:.1}ms fps={:.1}", 
                                    capture_ms, inference_ms, yolo_ms,
                                    capture_ms + inference_ms + yolo_ms,
                                    1000.0 / (capture_ms + inference_ms + yolo_ms).max(1.0));
                            }
                        }
                        Err(e) => {
                            let err = format!("Capture error: {}", e);
                            *last_error.lock() = Some(err.clone());
                            eprintln!("{}", err);
                            thread::sleep(Duration::from_millis(100));
                        }
                    }
                }));

                if let Err(payload) = frame_result {
                    let msg = payload.downcast_ref::<String>().cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string());
                    let err = format!("Capture worker crashed: {}", msg);
                    eprintln!("{}", err);
                    *last_error.lock() = Some(err);
                    running.store(false, Ordering::SeqCst);
                    *app_state.lock() = if capture_region.lock().is_some() {
                        AppState::BoxDrawn
                    } else {
                        AppState::Idle
                    };
                    break;
                }

                frame_count += 1;
                if last_fps_time.elapsed() >= Duration::from_secs(1) {
                    fps_counter.store(frame_count, Ordering::SeqCst);
                    last_fps_time = Instant::now();
                    frame_count = 0;
                }

                let target_ms = 1000 / target_fps.load(Ordering::SeqCst).max(1) as u64;
                let elapsed_ms = frame_start.elapsed().as_millis() as u64;
                if elapsed_ms < target_ms {
                    thread::sleep(Duration::from_millis(target_ms - elapsed_ms));
                }
            }
        });
    }
}

// ─── Control Panel / UI ────────────────────────────────────────────────────
struct ControlPanel {
    shared: Arc<SharedState>,
    preview_texture: Option<egui::TextureHandle>,
    preview_size: (u32, u32),
    last_frame_version: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum UiZone { Controls, Preview, Info }

impl ControlPanel {
    fn new(shared: Arc<SharedState>) -> Self {
        Self { shared, preview_texture: None, preview_size: (0, 0), last_frame_version: 0 }
    }

    fn show(&mut self, ctx: &egui::Context) {
        let state = self.shared.get_app_state();
        let model_loaded = self.shared.model_loaded.load(Ordering::SeqCst);
        let targets = self.shared.available_targets.lock().clone();
        let current_target = self.shared.capture_target.lock().clone();
        let error_msg = self.shared.get_error();
        let current_fps = self.shared.fps.load(Ordering::SeqCst);
        let target_fps = self.shared.get_target_fps();

        let frame_version = self.shared.frame_version.load(Ordering::SeqCst);
        if frame_version != self.last_frame_version {
            self.last_frame_version = frame_version;
            let frame_data = self.shared.last_frame.lock().clone();
            if let Some(frame_data) = frame_data {
                let (w, h) = frame_data.image.dimensions();
                if w > 0 && h > 0 {
                    let color_image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], frame_data.image.as_raw());
                    self.preview_texture = Some(ctx.load_texture("preview", color_image, Default::default()));
                    self.preview_size = (w, h);
                }
            }
        }

        egui::TopBottomPanel::top("control_bar").show(ctx, |ui| {
            self.render_ui(ui, UiZone::Controls, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
        egui::TopBottomPanel::bottom("info_bar").exact_height(40.0).show(ctx, |ui| {
            self.render_ui(ui, UiZone::Info, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            self.render_ui(ui, UiZone::Preview, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
    }

    fn render_ui(&mut self, ui: &mut Ui, zone: UiZone, state: AppState, model_loaded: bool, targets: &Vec<CaptureTarget>, current_target: &CaptureTarget, error_msg: &Option<String>, current_fps: u32, target_fps: u32) {
        match zone {
        UiZone::Controls => {
            ui.horizontal(|ui| {
                ui.add_space(8.0);

                // Source picker
                ComboBox::from_id_salt("source_picker")
                    .selected_text(&current_target.label)
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        for t in targets {
                            ui.selectable_value(&mut *self.shared.capture_target.lock(), t.clone(), &t.label);
                        }
                    });

                ui.add_space(12.0);

                // Action buttons
                match state {
                    AppState::Idle => {
                        if ui.button("🖥 Full Screen").clicked() {
                            self.shared.start_fullscreen_test();
                        }
                        if ui.button("🎯 Select Region").clicked() {
                            self.shared.start_selection();
                        }
                    }
                    AppState::BoxDrawn => {
                        if ui.button("▶ Start Depth").clicked() {
                            self.shared.start_detection();
                        }
                        if ui.button("🔄 Re-select").clicked() {
                            self.shared.start_selection();
                        }
                    }
                    AppState::Detecting => {
                        if ui.button("⏹ Stop").clicked() {
                            self.shared.stop_detection();
                        }
                    }
                    AppState::Selecting => {
                        ui.label(RichText::new("Drag to select region…").color(Color32::YELLOW));
                        if ui.button("✕ Cancel").clicked() {
                            self.shared.cancel_selection();
                        }
                    }
                }

                ui.add_space(12.0);

                if ui.button("🔄 Refresh").clicked() {
                    self.shared.refresh_targets();
                }

                ui.add_space(12.0);

                // FPS slider
                ui.label("Target FPS:");
                let mut fps = target_fps as f32;
                if ui.add(egui::Slider::new(&mut fps, MIN_FPS as f32..=MAX_FPS as f32).integer()).changed() {
                    self.shared.set_target_fps(fps as u32);
                }

                ui.add_space(12.0);

                // Depth rendering style
                ui.label("Depth view:");
                {
                    let mut cm = self.shared.colormap.lock();
                    ComboBox::from_id_salt("colormap_picker")
                        .selected_text(cm.label())
                        .width(110.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut *cm, Colormap::Gray, Colormap::Gray.label());
                            ui.selectable_value(&mut *cm, Colormap::Color, Colormap::Color.label());
                        });
                }

                ui.add_space(12.0);

                // FSD-style class view + depth cut
                {
                    let mut f = self.shared.class_filter.lock();
                    ui.checkbox(&mut f.enabled, "FSD view");
                    if f.enabled {
                        ui.separator();
                        ui.checkbox(&mut f.road, "Road");
                        ui.checkbox(&mut f.vehicles, "Cars");
                        ui.checkbox(&mut f.motos, "Motos");
                        ui.checkbox(&mut f.persons, "Persons");
                        ui.separator();
                    }

                    ui.add_space(6.0);
                    ui.label(format!("Depth cut: {:.0} – {:.0} m", f.depth_near, f.depth_far));
                    ui.add(
                        egui::Slider::new(&mut f.depth_near, 0.0..=50.0)
                            .fixed_decimals(0)
                            .suffix(" m near"),
                    );
                    ui.add(
                        egui::Slider::new(&mut f.depth_far, 10.0..=300.0)
                            .fixed_decimals(0)
                            .suffix(" m far"),
                    );
                    if f.depth_near > f.depth_far - 1.0 {
                        f.depth_near = f.depth_far - 1.0;
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(8.0);
                    let depth_ok = model_loaded;
                    let det_ok = self.shared.det_loaded.load(Ordering::SeqCst);
                    if depth_ok && det_ok {
                        ui.label(RichText::new("🟢 Models Ready").color(Color32::GREEN));
                    } else if depth_ok {
                        ui.label(RichText::new("🟡 Loading Detection…").color(Color32::YELLOW));
                    } else {
                        ui.label(RichText::new("🟡 Loading Model…").color(Color32::YELLOW));
                    }
                });
            });
        }

        UiZone::Preview => {
            // Draw selection rectangle overlay if selecting
            if state == AppState::Selecting {
                if let Some(screenshot) = self.shared.selection_screenshot.lock().as_ref() {
                    let (sw, sh) = screenshot.dimensions();
                    if sw > 0 && sh > 0 {
                        let color_image = egui::ColorImage::from_rgba_unmultiplied([sw as usize, sh as usize], screenshot.as_raw());
                        let tex = ui.ctx().load_texture("selection_bg", color_image, Default::default());
                        let rect = ui.max_rect();
                        let img_size = egui::Vec2::new(sw as f32, sh as f32);
                        let scale = (rect.width() / img_size.x).min(rect.height() / img_size.y);
                        let scaled_size = img_size * scale;
                        let pos = rect.min + (rect.size() - scaled_size) * 0.5;
                        let img_rect = Rect::from_min_size(pos, scaled_size);
                        ui.painter().image(tex.id(), img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

                        // Draw selection rectangle
                        if let Some(sel_rect) = self.shared.get_selection_rect() {
                            let sel_rect = Rect::from_min_max(
                                pos + sel_rect.min.to_vec2() * scale,
                                pos + sel_rect.max.to_vec2() * scale,
                            );
                            ui.painter().rect_stroke(sel_rect, Rounding::ZERO, Stroke::new(2.0_f32, Color32::GREEN));
                        }
                    }
                }
            } else if let Some(texture) = &self.preview_texture {
                let (pw, ph) = self.preview_size;
                let rect = ui.max_rect();
                let img_size = egui::Vec2::new(pw as f32, ph as f32);
                let scale = (rect.width() / img_size.x).min(rect.height() / img_size.y);
                let scaled_size = img_size * scale;
                let pos = rect.min + (rect.size() - scaled_size) * 0.5;
                let img_rect = Rect::from_min_size(pos, scaled_size);
                ui.painter().image(texture.id(), img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

                // Depth range legend
                if let Some(fd) = self.shared.last_frame.lock().as_ref() {
                    if fd.depth_max > fd.depth_min {
                        let cm = *self.shared.colormap.lock();
                        let filter = *self.shared.class_filter.lock();
                        let text = if filter.enabled {
                            format!(
                                "FSD view   {:.1} – {:.1} m   red = persons, gray = cars / motos",
                                filter.depth_near, filter.depth_far
                            )
                        } else {
                            format!("Depth {:.1} – {:.1} m   ({})", fd.depth_min, fd.depth_max, cm.legend())
                        };
                        ui.painter().text(
                            img_rect.min + egui::Vec2::new(10.0, 10.0),
                            Align2::LEFT_TOP,
                            text,
                            FontId::proportional(14.0),
                            if filter.enabled { Color32::DARK_GRAY } else { Color32::WHITE },
                        );
                    }
                }
            } else {
                ui.centered_and_justified(|ui| {
                    match state {
                        AppState::Idle => ui.label("Select a source and click \"Full Screen\" or \"Select Region\" to begin"),
                        AppState::BoxDrawn => ui.label("Region set. Click \"Start Depth\" to begin."),
                        AppState::Selecting => ui.label("Drag on the screenshot to select a region"),
                        AppState::Detecting => ui.label("Estimating depth…"),
                    }
                });
            }
        }

        UiZone::Info => {
            ui.horizontal(|ui| {
                ui.add_space(8.0);
                if let Some(err) = error_msg {
                    ui.label(RichText::new(err).color(Color32::RED));
                } else {
                    let (infer_ms, cap_ms, d_lo, d_hi) = self.shared.last_frame.lock().as_ref()
                        .map(|f| (f.inference_ms, f.capture_ms, f.depth_min, f.depth_max))
                        .unwrap_or((0.0, 0.0, 0.0, 0.0));
                    let mut line = format!("FPS: {} | Target: {} | Inference: {:.1}ms | Capture: {:.1}ms | Total: {:.1}ms ({:.1} FPS)", 
                        current_fps, target_fps, infer_ms, cap_ms, infer_ms + cap_ms, 1000.0 / (infer_ms + cap_ms).max(1.0));
                    if d_hi > d_lo {
                        line += &format!(" | Depth: {:.1} – {:.1} m", d_lo, d_hi);
                    }
                    ui.label(line);
                }
            });
        }
        }
    }
}

// ─── Selection Overlay (frozen screenshot, full-window) ──────────────────────
struct SelectionOverlay {
    shared: Arc<SharedState>,
    texture: Option<egui::TextureHandle>,
    texture_version: u64,
    img_size: (u32, u32),
}

impl SelectionOverlay {
    fn new(shared: Arc<SharedState>) -> Self {
        Self { shared, texture: None, texture_version: 0, img_size: (0, 0) }
    }

    fn show(&mut self, ctx: &egui::Context) {
        let screen = ctx.screen_rect();
        let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::new("selector_overlay")));

        // (Re)load the screenshot texture whenever a new selection starts
        let version = self.shared.screenshot_version.load(Ordering::SeqCst);
        if version != self.texture_version {
            self.texture_version = version;
            self.texture = None;
            if let Some(img) = self.shared.selection_screenshot.lock().as_ref() {
                let (w, h) = img.dimensions();
                if w > 0 && h > 0 {
                    let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], img.as_raw());
                    self.texture = Some(ctx.load_texture("selection_screenshot", color, Default::default()));
                    self.img_size = (w, h);
                }
            }
        }

        let Some(tex) = &self.texture else {
            overlay_label(&painter, screen.center(), "Capturing screen…", 18.0, Color32::WHITE);
            return;
        };

        // The frozen screenshot fills our window — the live video behind the
        // window keeps playing untouched.
        painter.image(tex.id(), screen, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

        if let Some(rect) = self.shared.get_selection_rect() {
            // Dim everything, then redraw the selected part at full brightness
            painter.rect_filled(screen, Rounding::ZERO, Color32::from_black_alpha(110));
            let uv = Rect::from_min_max(
                Pos2::new((rect.min.x - screen.min.x) / screen.width().max(1.0),
                          (rect.min.y - screen.min.y) / screen.height().max(1.0)),
                Pos2::new((rect.max.x - screen.min.x) / screen.width().max(1.0),
                          (rect.max.y - screen.min.y) / screen.height().max(1.0)),
            );
            painter.image(tex.id(), rect, uv, Color32::WHITE);
            painter.rect_stroke(rect, Rounding::ZERO, Stroke::new(3.0_f32, Color32::GREEN));

            // Size in real screen pixels (what will actually be captured)
            let kx = self.img_size.0 as f32 / screen.width().max(1.0);
            let ky = self.img_size.1 as f32 / screen.height().max(1.0);
            let dim = format!("{} × {} px",
                (rect.width() * kx).round() as u32,
                (rect.height() * ky).round() as u32);
            overlay_label(&painter, rect.center(), &dim, 16.0, Color32::WHITE);
        } else {
            overlay_label(&painter, screen.center(), "Click and drag to draw the capture box", 18.0, Color32::WHITE);
        }

        overlay_label(&painter,
            screen.center() + Vec2::new(0.0, screen.height() * 0.5 - 30.0),
            "Release to confirm  •  ESC to cancel", 13.0, Color32::from_gray(210));
    }
}

/// Centered label with a dark backing so it stays readable over any content.
fn overlay_label(painter: &egui::Painter, center: Pos2, text: &str, size: f32, color: Color32) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(size), color);
    let r = Rect::from_center_size(center, galley.size()).expand(5.0);
    painter.rect_filled(r, Rounding::same(3.0), Color32::from_black_alpha(150));
    painter.galley(center - galley.size() * 0.5, galley, color);
}

// ─── Main App ──────────────────────────────────────────────────────────────
struct UrbanOmniApp {
    shared: Arc<SharedState>,
    panel: ControlPanel,
    selection_overlay: SelectionOverlay,
}

impl UrbanOmniApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        // Set up DPI awareness
        unsafe { let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2); }
        // Exclude our own window from capture (web_view_handle not available in this eframe version)
        // if let Some(hwnd) = cc.integration_info.web_view_handle {
        //     exclude_window_from_capture(HWND(hwnd as *mut _));
        // }

        let env = init().with_name("DepthAnything3").build().expect("Failed to initialize ONNX Runtime environment");
        let shared = Arc::new(SharedState::new(env));
        // Headless test hook: V2T_AUTOSTART=1 starts a fullscreen capture
        // immediately so the pipeline can be verified without clicking.
        if std::env::var("V2T_AUTOSTART").is_ok() {
            shared.start_fullscreen_test();
        }
        let panel = ControlPanel::new(shared.clone());
        let selection_overlay = SelectionOverlay::new(shared.clone());
        Self { shared, panel, selection_overlay }
    }
}

impl eframe::App for UrbanOmniApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let state = self.shared.get_app_state();

        // Hotkeys
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Escape) && state == AppState::Selecting {
                self.shared.cancel_selection();
            }
        });

        if state == AppState::Selecting {
            // Mouse handling for selection - use window coordinates directly
            let screen = ctx.screen_rect();
            ctx.input(|i| {
                if i.pointer.button_pressed(egui::PointerButton::Primary) {
                    if let Some(pos) = i.pointer.latest_pos() {
                        self.shared.selector.lock().start(pos);
                    }
                } else if i.pointer.button_down(egui::PointerButton::Primary) {
                    if let Some(pos) = i.pointer.latest_pos() {
                        self.shared.update_selection(pos);
                    }
                }

                if i.pointer.button_released(egui::PointerButton::Primary) && self.shared.selector.lock().is_selecting() {
                    if let Some(rect) = self.shared.get_selection_rect() {
                        // Map window (point) coordinates to physical screen pixels
                        let (iw, ih) = self.selection_overlay.img_size;
                        let origin = *self.shared.selection_origin.lock();
                        let kx = iw as f32 / screen.width().max(1.0);
                        let ky = ih as f32 / screen.height().max(1.0);
                        let x = origin.0 as f32 + (rect.min.x - screen.min.x) * kx;
                        let y = origin.1 as f32 + (rect.min.y - screen.min.y) * ky;
                        let w = rect.width() * kx;
                        let h = rect.height() * ky;
                        if w >= 10.0 && h >= 10.0 {
                            self.shared.apply_selection(CaptureRegion {
                                x: x.round() as i32,
                                y: y.round() as i32,
                                width: w.round() as u32,
                                height: h.round() as u32,
                            });
                        } else {
                            self.shared.retry_selection();
                        }
                    }
                }
            });

            // Show selection overlay
            self.selection_overlay.show(ctx);
        } else {
            // Render control panel
            self.panel.show(ctx);
        }

        ctx.request_repaint();
    }
}

fn main() -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("Depth Anything 3 — Metric Depth")
            .with_visible(true),
        ..Default::default()
    };
    eframe::run_native("UrbanOmniDetect-2", options, Box::new(|cc| Ok(Box::new(UrbanOmniApp::new(cc)))))
        .map_err(|e| anyhow::anyhow!("eframe error: {:?}", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn person(x0: f32, y0: f32, x1: f32, y1: f32) -> Det {
        Det { x0, y0, x1, y1, score: 0.9, cls: 0 }
    }

    #[test]
    fn small_box_jumping_more_than_its_width_keeps_id() {
        let mut tracker = SortTracker::new();
        // 10 px wide, 40 px tall person box.
        let first = tracker.update(&[person(100.0, 100.0, 110.0, 140.0)]);
        assert_eq!(first.len(), 1);
        let id = first[0].id;

        // Jump 15 px sideways: no overlap, and more than its own width.
        let second = tracker.update(&[person(115.0, 100.0, 125.0, 140.0)]);
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].id, id);
        assert!(second[0].matched);
    }
}
