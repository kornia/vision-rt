//! The engine must return what PyTorch returns. Needs a GPU and an export with `--ref`:
//!
//! ```bash
//! CLIDD_ENGINE=/abs/clidd.engine CLIDD_REF=/abs/ref \
//!     cargo test -p vrt-clidd --release --test gpu -- --ignored --nocapture
//! ```
//!
//! This is not a formality: TensorRT 11.4 miscompiles the plain GridSample export with no error.

use std::path::Path;

use kornia_image::{Image, ImageSize};
use vrt_clidd::{Clidd, DETECTION_THRESHOLD};

const SIZE: ImageSize = ImageSize {
    width: 640,
    height: 384,
};

fn floats(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[test]
#[ignore = "needs a GPU, CLIDD_ENGINE and CLIDD_REF"]
fn engine_matches_pytorch() {
    let engine = std::env::var("CLIDD_ENGINE").expect("set CLIDD_ENGINE");
    let reference = std::env::var("CLIDD_REF").expect("set CLIDD_REF");
    let reference = Path::new(&reference);
    let stream = vrt::Stream::new_standalone().unwrap().cuda_stream().clone();
    let mut clidd = Clidd::from_engine_file(engine, stream.clone()).unwrap();
    let raw = std::fs::read(reference.join("image.u8")).unwrap();
    let images: Vec<Image<u8, 3>> = raw
        .chunks_exact(SIZE.width * SIZE.height * 3)
        .map(|rgb| {
            Image::new(SIZE, rgb.to_vec())
                .unwrap()
                .to_cuda(&stream)
                .unwrap()
        })
        .collect();
    assert_eq!(images.len(), clidd.batch());
    let mut out = clidd.alloc_result().unwrap();
    let mut times = Vec::new();
    for _ in 0..200 {
        let begin = std::time::Instant::now();
        clidd
            .submit(&images.iter().collect::<Vec<_>>(), &mut out)
            .unwrap();
        stream.synchronize().unwrap();
        times.push(begin.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "submit + sync, batch {}: p50 {:.2} ms, p99 {:.2} ms",
        images.len(),
        times[100],
        times[198]
    );

    let d = out.dim();
    for view in 0..images.len() {
        let got = out.to_host(view, DETECTION_THRESHOLD).unwrap();
        let kpts = floats(&reference.join(format!("kpts{view}.f32")));
        let descs = floats(&reference.join(format!("descs{view}.f32")));
        let mut cosines: Vec<f32> = kpts
            .chunks_exact(2)
            .zip(descs.chunks_exact(d))
            .filter_map(|(at, desc)| {
                let i = got
                    .kpts
                    .iter()
                    .position(|k| (k[0] - at[0]).abs() < 0.1 && (k[1] - at[1]).abs() < 0.1)?;
                Some(
                    desc.iter()
                        .zip(&got.descs[i * d..])
                        .map(|(a, b)| a * b)
                        .sum(),
                )
            })
            .collect();
        cosines.sort_by(f32::total_cmp);
        let shared = cosines.len() as f64 / (kpts.len() / 2) as f64;
        println!(
            "view {view}: {} corners, {:.1}% shared, least cosine {:.5}",
            got.kpts.len(),
            100.0 * shared,
            cosines[0]
        );
        assert!(shared > 0.97, "corners differ");
        assert!(cosines[0] > 0.995, "descriptors differ");
    }
}
