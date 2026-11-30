//! The guest: a Wasm component that classifies a picture with MobileNetV2 through WebNN.
//!
//! This is the application layer: it reads the picture, asks the `webnn-model` library
//! (`../webnn-model`) to build and run the model, and prints the five most likely classes.
//! All WebNN calls live in `webnn-model`. The model itself runs on the host (Wasmtime + rustnn).
//!
//! Usage:
//!   guest <model.webnn> <weights.safetensors> <image.jpg> <labels.txt>
//!   guest <model.webnn> <weights.safetensors> - <labels.txt>   (serve mode for the web demo, demo/: paths on stdin)
//!
//! this file:
//!   `main`        parse arguments, load the model, classify one picture (or serve many)
//!   `serve`       serve mode: one image path in, one JSON line out
//!   `classify`    picture -> `Model::run` -> 1000 class scores
//!   `load_image`  decode and normalise the picture into 3 x 224 x 224 floats

use std::time::Instant;

use image::{ImageReader, imageops::FilterType};
use serde_json::json;
use webnn_model::Model;

type Error = Box<dyn std::error::Error>;

const IMAGE_SIZE: u32 = 224;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, weights, image, labels] = args.as_slice() else {
        return Err(
            "usage: guest <model.webnn> <weights.safetensors> <image.jpg | -> <labels.txt>".into(),
        );
    };

    let labels: Vec<String> = std::fs::read_to_string(labels)?
        .lines()
        .map(String::from)
        .collect();

    let start = Instant::now();
    let model = Model::load(model, weights)?;

    if image == "-" {
        return serve(&model, &labels, elapsed_ms(start));
    }

    let (scores, _) = classify(&model, image)?;
    for (class, score) in top5(&scores) {
        println!("{score:6.2}  {}", labels[class]);
    }
    Ok(())
}

/// Serve mode (used by `demo/`): the graph is already built; each line on stdin is an image path
/// and each response is one JSON line on stdout.
fn serve(model: &Model, labels: &[String], build_ms: f64) -> Result<(), Error> {
    println!("{}", json!({ "ready": true, "build_ms": build_ms }));

    for path in std::io::stdin().lines() {
        let start = Instant::now();
        let answer = match classify(model, &path?) {
            Ok((scores, inference_ms)) => {
                let probabilities = softmax(&scores);
                let top: Vec<_> = top5(&scores)
                    .into_iter()
                    .map(|(class, score)| {
                        // A label line looks like "n02099601 golden retriever": WordNet id + name.
                        let (wnid, name) = labels[class]
                            .split_once(' ')
                            .unwrap_or(("", &labels[class]));
                        json!({
                            "label": name,
                            "wnid": wnid,
                            "score": score,
                            "probability": probabilities[class],
                        })
                    })
                    .collect();
                json!({ "top": top, "guest_ms": elapsed_ms(start), "inference_ms": inference_ms })
            }
            Err(err) => json!({ "error": err.to_string() }),
        };
        println!("{answer}");
    }
    Ok(())
}

/// Runs the model on one picture. Returns the 1000 class scores and the time spent (ms).
fn classify(model: &Model, image: &str) -> Result<(Vec<f32>, f64), Error> {
    let pixels = load_image(image)?;
    let start = Instant::now();
    let scores = model.run(&pixels);
    Ok((scores, elapsed_ms(start)))
}

/// Loads an image as ImageNet models expect: 224x224 RGB, scaled to 0..1, normalised with the
/// ImageNet mean and standard deviation, in planar NCHW order (all R, then all G, then all B).
fn load_image(path: &str) -> Result<Vec<f32>, Error> {
    let rgb = ImageReader::open(path)?
        .decode()?
        .resize_exact(IMAGE_SIZE, IMAGE_SIZE, FilterType::Triangle)
        .to_rgb8();

    let mut pixels = Vec::with_capacity((3 * IMAGE_SIZE * IMAGE_SIZE) as usize);
    for channel in 0..3 {
        for pixel in rgb.pixels() {
            let value = pixel[channel] as f32 / 255.0;
            pixels.push((value - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]);
        }
    }
    Ok(pixels)
}

/// Returns up to five `(class_index, score)` pairs, highest score first.
fn top5(scores: &[f32]) -> Vec<(usize, f32)> {
    let mut classes: Vec<usize> = (0..scores.len()).collect();
    classes.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    classes[..5.min(scores.len())]
        .iter()
        .map(|&class| (class, scores[class]))
        .collect()
}

/// Converts raw class scores (logits) into probabilities that sum to 1.
fn softmax(scores: &[f32]) -> Vec<f32> {
    // Subtracting the maximum logit prevents exp() overflow without changing the probabilities.
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|exp| exp / sum).collect()
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
