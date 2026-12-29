//! CLIDD keypoints + descriptors: GPU stretch to the engine's size → one TensorRT run →
//! top-K pixels, scores and L2-normed descriptors.
//!
//! The export (`scripts/export_clidd.py`) keeps the whole model in the graph: backbone,
//! non-maximum suppression, top-K and the deformable descriptor sampling. There are no
//! kernels here, and TensorRT writes straight into the caller-owned [`CliddResult`].
//!
//! An engine has a fixed batch: 1, or 2 for a stereo pair in one run.
//!
//! ```no_run
//! # fn f(clidd: &mut vrt_clidd::Clidd, stream: &vrt::CudaStream,
//! #      left: &kornia_image::Image<u8, 3>, right: &kornia_image::Image<u8, 3>) -> Result<(), vrt::BoxError> {
//! let mut out = clidd.alloc_result()?;          // once, reused
//! clidd.submit(&[left, right], &mut out)?;      // enqueue, no sync
//! stream.synchronize()?;                        // the caller owns the one sync
//! let left_features = out.to_host(0, -5.0)?;    // pixels of the original image
//! # Ok(()) }
//! ```
//!
//! CLIDD: Yao et al., arXiv:2601.09230, <https://github.com/HITCSC/CLIDD> (MIT).

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtrMut};
use kornia_image::Image;
use kornia_imgproc::preprocess::{PreprocessError, Preprocessor};
use kornia_tensor::{zeros_cuda, Tensor};
use vrt::{BoxError, Engine, ModelSession};

/// The score below which the authors drop a corner. The graph always returns K
/// corners; those past the last real one score far below this.
pub const DETECTION_THRESHOLD: f32 = -5.0;

/// Errors from CLIDD extraction.
#[derive(Debug, thiserror::Error)]
pub enum CliddError {
    #[error(transparent)]
    Trt(#[from] vrt::TrtError),
    #[error("CUDA driver: {0}")]
    Driver(#[from] cudarc::driver::DriverError),
    #[error(transparent)]
    Preproc(#[from] PreprocessError),
    #[error("the engine takes {want} images per run, got {got}")]
    Batch { got: usize, want: usize },
    #[error("the images of one run differ in size")]
    SizeMismatch,
    #[error("the result was allocated for another engine")]
    WrongResult,
    #[error("no view {view} in a result of {batch}")]
    NoSuchView { view: usize, batch: usize },
}

/// Engine tensors resolved by shape; pure, so it is tested without a GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
struct EngineIo {
    batch: usize,
    height: usize,
    width: usize,
    top_k: usize,
    dim: usize,
    kpts: String,
    scores: String,
    descs: String,
}

/// `[B,K,2]` is the pixels, `[B,K]` the scores, `[B,K,D]` with `D > 2` the descriptors.
fn resolve_io(input: &[i64], outputs: &[(String, Vec<i64>)]) -> Result<EngineIo, String> {
    let &[batch, 3, height, width] = input else {
        return Err(format!("clidd: input must be [B,3,H,W], got {input:?}"));
    };
    if batch <= 0 || height <= 0 || width <= 0 || height % 32 != 0 || width % 32 != 0 {
        return Err(format!(
            "clidd: input must be static, with sides that are multiples of 32, got {input:?}"
        ));
    }
    let (mut kpts, mut scores, mut descs) = (None, None, None);
    for (name, dims) in outputs {
        let (slot, k, d) = match dims.as_slice() {
            [b, k, 2] if *b == batch && *k > 0 => (&mut kpts, *k, 2),
            [b, k] if *b == batch && *k > 0 => (&mut scores, *k, 1),
            [b, k, d] if *b == batch && *k > 0 && *d > 2 => (&mut descs, *k, *d),
            _ => return Err(format!("clidd: unexpected output '{name}' {dims:?}")),
        };
        if slot
            .replace((name.clone(), k as usize, d as usize))
            .is_some()
        {
            return Err(format!("clidd: two outputs shaped like '{name}' {dims:?}"));
        }
    }
    let (Some((kpts, k, _)), Some((scores, k1, _)), Some((descs, k2, dim))) = (kpts, scores, descs)
    else {
        return Err(format!(
            "clidd: need pixels, scores and descriptors, got {outputs:?}"
        ));
    };
    if k != k1 || k != k2 {
        return Err(format!("clidd: the outputs disagree on K: {k}, {k1}, {k2}"));
    }
    Ok(EngineIo {
        batch: batch as usize,
        height: height as usize,
        width: width as usize,
        top_k: k,
        dim,
        kpts,
        scores,
        descs,
    })
}

/// A pixel of the stretched image, by centres, in the original one.
fn unstretch(at: f32, scale: f32) -> f32 {
    (at + 0.5) * scale - 0.5
}

/// Features of one image on the host, best score first.
#[derive(Debug, Clone, Default)]
pub struct Features {
    /// Pixels of the original image, `[x, y]`.
    pub kpts: Vec<[f32; 2]>,
    /// Raw logits.
    pub scores: Vec<f32>,
    /// `dim` numbers per corner, L2-normed, one corner after the other.
    pub descs: Vec<f32>,
}

/// Caller-owned output of [`Clidd::submit`], on the GPU. Valid after the caller's sync.
pub struct CliddResult {
    kpts: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    descs: CudaSlice<f32>,
    stream: Arc<CudaStream>,
    batch: usize,
    top_k: usize,
    dim: usize,
    scale: (f32, f32),
}

impl CliddResult {
    /// Corners per image, padding included.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Numbers per descriptor.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// `[B,K,2]` pixels of the **stretched** image; [`scale`](Self::scale) takes them back.
    pub fn kpts_slice(&self) -> &CudaSlice<f32> {
        &self.kpts
    }

    /// `[B,K]` logits, descending per image.
    pub fn scores_slice(&self) -> &CudaSlice<f32> {
        &self.scores
    }

    /// `[B,K,D]` L2-normed descriptors.
    pub fn descs_slice(&self) -> &CudaSlice<f32> {
        &self.descs
    }

    /// Original over stretched size: `x = (kpt + 0.5) * scale - 0.5`.
    pub fn scale(&self) -> (f32, f32) {
        self.scale
    }

    /// Copies the corners of image `view` that score above `threshold`
    /// ([`DETECTION_THRESHOLD`] for the authors'). Call after the stream sync.
    pub fn to_host(&self, view: usize, threshold: f32) -> Result<Features, CliddError> {
        if view >= self.batch {
            return Err(CliddError::NoSuchView {
                view,
                batch: self.batch,
            });
        }
        let (k, d) = (self.top_k, self.dim);
        let mut scores = self
            .stream
            .clone_dtoh(&self.scores.slice(view * k..(view + 1) * k))?;
        scores.truncate(scores.partition_point(|score| *score > threshold));
        let n = scores.len();
        if n == 0 {
            return Ok(Features::default());
        }
        let kpts = self
            .stream
            .clone_dtoh(&self.kpts.slice(2 * view * k..2 * (view * k + n)))?;
        let descs = self
            .stream
            .clone_dtoh(&self.descs.slice(view * k * d..(view * k + n) * d))?;
        Ok(Features {
            kpts: kpts
                .chunks_exact(2)
                .map(|xy| {
                    [
                        unstretch(xy[0], self.scale.0),
                        unstretch(xy[1], self.scale.1),
                    ]
                })
                .collect(),
            scores,
            descs,
        })
    }
}

/// CLIDD extractor: stretch preprocessor + engine on one shared CUDA stream.
pub struct Clidd {
    model: ModelSession,
    preproc: Preprocessor,
    stream: Arc<CudaStream>,
    input: Tensor<f32, 4>,
    io: EngineIo,
}

impl Clidd {
    /// Batch, size and K are read from the engine.
    pub fn new(engine: Arc<Engine>, stream: Arc<CudaStream>) -> Result<Self, BoxError> {
        let input = engine
            .inputs()
            .next()
            .ok_or("clidd: engine has no input")?
            .dims
            .clone();
        let outputs: Vec<_> = engine
            .outputs()
            .map(|s| (s.name.clone(), s.dims.clone()))
            .collect();
        let io = resolve_io(&input, &outputs)?;
        Ok(Self {
            model: ModelSession::new(engine, stream.clone())?,
            preproc: Preprocessor::stretch(stream.clone())?,
            input: zeros_cuda::<f32, 4>([io.batch, 3, io.height, io.width], &stream)?,
            stream,
            io,
        })
    }

    /// Construct from a prebuilt `.engine` file.
    pub fn from_engine_file(
        path: impl AsRef<std::path::Path>,
        stream: Arc<CudaStream>,
    ) -> Result<Self, BoxError> {
        Self::new(Engine::load(path)?, stream)
    }

    /// Build (and cache) the engine from the ONNX of `scripts/export_clidd.py`.
    #[cfg(any(feature = "hub", feature = "builder"))]
    pub fn from_onnx(
        path: impl AsRef<std::path::Path>,
        stream: Arc<CudaStream>,
    ) -> Result<Self, BoxError> {
        let path = path
            .as_ref()
            .to_str()
            .ok_or("onnx path is not valid UTF-8")?;
        // The export says where fp16 is safe; letting TensorRT choose breaks the
        // descriptors, whose sampling positions need fp32.
        let profile = vrt_hub::EngineProfile {
            inputs: vec![],
            fp16: false,
            bf16: false,
            workspace_mb: 2048,
        };
        Self::from_engine_file(
            vrt_hub::EngineCache::default().resolve("clidd", path, &profile)?,
            stream,
        )
    }

    /// Images per run: 1, or 2 for a stereo engine.
    pub fn batch(&self) -> usize {
        self.io.batch
    }

    /// An output buffer to reuse from run to run.
    pub fn alloc_result(&self) -> Result<CliddResult, CliddError> {
        let EngineIo {
            batch, top_k, dim, ..
        } = self.io;
        Ok(CliddResult {
            kpts: self.stream.alloc_zeros(batch * top_k * 2)?,
            scores: self.stream.alloc_zeros(batch * top_k)?,
            descs: self.stream.alloc_zeros(batch * top_k * dim)?,
            stream: self.stream.clone(),
            batch,
            top_k,
            dim,
            scale: (1.0, 1.0),
        })
    }

    /// Enqueues one run over `images`, exactly [`batch`](Self::batch) of them and all of
    /// one size, into `out`. No sync: sync the stream, then read `out`. Keep `images` and
    /// `out` alive until then.
    pub fn submit(
        &mut self,
        images: &[&Image<u8, 3>],
        out: &mut CliddResult,
    ) -> Result<(), CliddError> {
        let io = &self.io;
        if images.len() != io.batch {
            return Err(CliddError::Batch {
                got: images.len(),
                want: io.batch,
            });
        }
        if (out.batch, out.top_k, out.dim) != (io.batch, io.top_k, io.dim) {
            return Err(CliddError::WrongResult);
        }
        let (w, h) = (images[0].width(), images[0].height());
        if images.iter().any(|i| (i.width(), i.height()) != (w, h)) {
            return Err(CliddError::SizeMismatch);
        }
        let frames = images
            .iter()
            .map(|i| i.as_cudaslice().ok_or(PreprocessError::NotDeviceImage))
            .collect::<Result<Vec<_>, _>>()?;
        self.preproc.run_raw_batch(&frames, w, h, &mut self.input)?;
        for (name, buffer) in [
            (&io.kpts, &mut out.kpts),
            (&io.scores, &mut out.scores),
            (&io.descs, &mut out.descs),
        ] {
            let bytes = buffer.len() * size_of::<f32>();
            let (ptr, _guard) = buffer.device_ptr_mut(&self.stream);
            // SAFETY: a live device buffer of `bytes`, each output its own; the caller
            // keeps `out` until the sync, as documented.
            unsafe { self.model.bind_output(name, ptr, bytes)? };
        }
        self.model.run(&self.input)?;
        out.scale = (w as f32 / io.width as f32, h as f32 / io.height as f32);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outputs(shapes: &[&[i64]]) -> Vec<(String, Vec<i64>)> {
        shapes
            .iter()
            .enumerate()
            .map(|(i, s)| (format!("t{i}"), s.to_vec()))
            .collect()
    }

    #[test]
    fn tensors_are_told_apart_by_shape() {
        let io = resolve_io(
            &[2, 3, 384, 640],
            &outputs(&[&[2, 800, 64], &[2, 800], &[2, 800, 2]]),
        )
        .unwrap();
        assert_eq!(
            (io.batch, io.height, io.width, io.top_k, io.dim),
            (2, 384, 640, 800, 64)
        );
        assert_eq!(
            (io.kpts.as_str(), io.scores.as_str(), io.descs.as_str()),
            ("t2", "t1", "t0")
        );
    }

    #[test]
    fn wrong_engines_are_refused() {
        let good: &[&[i64]] = &[&[1, 800, 2], &[1, 800], &[1, 800, 64]];
        assert!(resolve_io(&[1, 3, 384, 640], &outputs(good)).is_ok());
        assert!(
            resolve_io(&[-1, 3, 384, 640], &outputs(good)).is_err(),
            "dynamic batch"
        );
        assert!(
            resolve_io(&[1, 3, 400, 640], &outputs(good)).is_err(),
            "not a multiple of 32"
        );
        assert!(
            resolve_io(&[1, 1, 384, 640], &outputs(good)).is_err(),
            "gray input"
        );
        assert!(
            resolve_io(&[2, 3, 384, 640], &outputs(good)).is_err(),
            "batch differs"
        );
        assert!(
            resolve_io(&[1, 3, 384, 640], &outputs(&good[..2])).is_err(),
            "no descriptors"
        );
        assert!(resolve_io(
            &[1, 3, 384, 640],
            &outputs(&[&[1, 800, 2], &[1, 500], &[1, 800, 64]])
        )
        .is_err());
    }

    #[test]
    fn pixels_go_back_by_their_centres() {
        assert_eq!(unstretch(7.0, 1.0), 7.0);
        // 400 rows stretched to 384: the image's outer edges stay its edges.
        let scale = 400.0 / 384.0;
        assert!((unstretch(-0.5, scale) + 0.5).abs() < 1e-5);
        assert!((unstretch(383.5, scale) - 399.5).abs() < 1e-3);
    }
}
