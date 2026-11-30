//! `webnn-model`: guest library for running a `.webnn` model over the generated `wasi:nn/webnn`
//! WIT interface (`../wit/webnn.wit`).
//!
//! This crate owns the `wit-bindgen` bindings and replays a `.webnn` graph file as WebNN builder
//! calls, so applications only call `Model::load` and `Model::run`. There is no ML implementation
//! here: every operation runs on the host (Wasmtime + rustnn).
//!
//! this file:
//!   `Model::load`  build the graph on the host: context, inputs, weights, nodes, output tensors
//!   `Model::run`   execute one inference: `write_tensor`, `dispatch`, `read_tensor`
//!   `add_node`     translate one `.webnn` node into a WebNN builder call (MobileNetV2's 6 ops)
//!   helpers        small JSON option readers and data-type conversion
//!
//! Symbols from `wasi::nn::webnn` (`create_context`, `MlGraphBuilder`, `MlTensor`, ...) are
//! generated from the WIT file. WebIDL `Promise`s became `async func`, so we run them with
//! `wit_bindgen::block_on`.

wit_bindgen::generate!({ path: "../wit", world: "app" });

use std::collections::HashMap;

use serde_json::{Map, Value};
use wasi::nn::webnn::*;
use webnn_graph::ast::{ConstInit, DataType, Node, get_static_or_max_size};
use wit_bindgen::block_on;

pub type Error = Box<dyn std::error::Error>;

/// A compiled WebNN graph together with its reusable input and output tensors.
pub struct Model {
    context: MlContext,
    graph: MlGraph,
    input_name: String,
    input: MlTensor,
    output_name: String,
    output: MlTensor,
}

impl Model {
    /// Parses the `.webnn` graph and `.safetensors` weights written by `onnx2webnn`, replays the
    /// graph through `MLGraphBuilder`, and compiles it on the host.
    pub fn load(model: &str, weights: &str) -> Result<Model, Error> {
        let graph = webnn_graph::parser::parse_wg_text(&std::fs::read_to_string(model)?)?;
        let weight_bytes = std::fs::read(weights)?;
        let weights = safetensors::SafeTensors::deserialize(&weight_bytes)?;

        // 1. navigator.ml.createContext(): the host chooses the backend (CPU or GPU).
        let context = block_on(create_context(None));

        // 2. Rebuild the graph with MLGraphBuilder. Each call returns an operand handle, stored
        //    here by name so downstream nodes can reference it.
        let builder = MlGraphBuilder::new(&context);
        let mut operands: HashMap<String, MlOperand> = HashMap::new();

        // 2a. Graph inputs (for MobileNetV2: a single [1, 3, 224, 224] float32 image tensor).
        for (name, desc) in &graph.inputs {
            let shape = desc.shape.iter().map(get_static_or_max_size).collect();
            let desc = MlOperandDescriptor {
                data_type: data_type(&desc.data_type)?,
                shape,
            };
            operands.insert(name.clone(), builder.input(name, &desc));
        }

        // 2b. Weights (183 for MobileNetV2): copied to the host as constants (`list<u8>`).
        for (name, decl) in &graph.consts {
            let ConstInit::Weights { r#ref } = &decl.init else {
                return Err(format!("{name}: only weight constants are supported").into());
            };
            let bytes = weights.tensor(r#ref)?.data();
            let desc = MlOperandDescriptor {
                data_type: data_type(&decl.data_type)?,
                shape: decl.shape.clone(),
            };
            let params = MlGraphBuilderConstantParams::DescriptorBuffer((desc, bytes.to_vec()));
            operands.insert(name.clone(), builder.constant(&params));
        }

        // 2c. Graph nodes (100 for MobileNetV2), in file order.
        for node in &graph.nodes {
            let result = add_node(&builder, &operands, node)?;
            let name = match &node.outputs {
                Some(outputs) if !outputs.is_empty() => &outputs[0],
                _ => &node.id,
            };
            operands.insert(name.clone(), result);
        }

        // 2d. Register graph outputs and compile the graph on the host backend.
        let outputs = RecordMlOperand::new();
        for (name, operand_name) in &graph.outputs {
            let operand = operands.get(operand_name).ok_or_else(|| {
                format!("graph output {name} references unknown operand {operand_name}")
            })?;
            outputs.add(name, operand);
        }
        let graph_handle = block_on(builder.build(outputs));

        // 3. Allocate host-side input and output tensors once and reuse them across inferences.
        let (input_name, input_desc) = graph.inputs.iter().next().ok_or("graph has no input")?;
        let input = block_on(
            context.create_tensor(MlTensorDescriptor {
                readable: None,
                writable: Some(true),
                data_type: MlOperandDataType::Float32,
                shape: input_desc
                    .shape
                    .iter()
                    .map(get_static_or_max_size)
                    .collect(),
            }),
        );

        // MobileNetV2 outputs 1000 ImageNet class logits (shape [1, 1000]).
        let output_name = graph.outputs.keys().next().ok_or("graph has no output")?;
        let output = block_on(context.create_tensor(MlTensorDescriptor {
            readable: Some(true),
            writable: None,
            data_type: MlOperandDataType::Float32,
            shape: vec![1, 1000],
        }));

        Ok(Model {
            context,
            graph: graph_handle,
            input_name: input_name.clone(),
            input,
            output_name: output_name.clone(),
            output,
        })
    }

    /// Runs one inference: writes `input` into the host tensor, dispatches the compiled graph,
    /// and reads back the float32 output scores.
    pub fn run(&self, input: &[f32]) -> Vec<f32> {
        let bytes: Vec<u8> = input.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.context.write_tensor(&self.input, &bytes);

        let inputs = RecordMlTensor::new();
        inputs.add(&self.input_name, &self.input);
        let outputs = RecordMlTensor::new();
        outputs.add(&self.output_name, &self.output);
        self.context.dispatch(&self.graph, inputs, outputs);

        let bytes = block_on(self.context.read_tensor(&self.output));
        let (chunks, _) = bytes.as_chunks::<4>();
        chunks.iter().copied().map(f32::from_le_bytes).collect()
    }
}

/// Translates one node of the `.webnn` graph into a `MLGraphBuilder` call.
///
/// Only the six operators MobileNetV2 uses are wired up here (`conv2d`, `clamp`, `add`, `gemm`,
/// `reshape`, `averagePool2d`).
fn add_node(
    builder: &MlGraphBuilder,
    operands: &HashMap<String, MlOperand>,
    node: &Node,
) -> Result<MlOperand, Error> {
    let opts = &node.options;
    let input = |index: usize| -> Result<&MlOperand, Error> {
        let name = node
            .inputs
            .get(index)
            .ok_or_else(|| format!("{}: input {index} is missing", node.id))?;
        operands
            .get(name)
            .ok_or_else(|| format!("{}: input {name} is unknown", node.id).into())
    };
    let opt_operand = |key: &str| -> Result<Option<&MlOperand>, Error> {
        match opt_str(opts, key) {
            Some(name) => Ok(Some(operands.get(name).ok_or_else(|| {
                format!(
                    "{}: option {key} references unknown operand {name}",
                    node.id
                )
            })?)),
            None => Ok(None),
        }
    };
    let label = opt_str(opts, "label").map(String::from);

    Ok(match node.op.as_str() {
        "conv2d" => builder.conv2d(
            input(0)?,
            input(1)?,
            Some(&MlConv2dOptions {
                padding: opt_u32s(opts, "padding"),
                strides: opt_u32s(opts, "strides"),
                dilations: opt_u32s(opts, "dilations"),
                groups: opt_u32(opts, "groups"),
                input_layout: match opt_str(opts, "inputLayout") {
                    Some("nhwc") => Some(MlInputOperandLayout::Nhwc),
                    _ => Some(MlInputOperandLayout::Nchw),
                },
                filter_layout: match opt_str(opts, "filterLayout") {
                    None | Some("oihw") => Some(MlConv2dFilterOperandLayout::Oihw),
                    Some(layout) => {
                        return Err(
                            format!("{}: unsupported filter layout {layout}", node.id).into()
                        );
                    }
                },
                bias: opt_operand("bias")?,
                label,
            }),
        ),
        // clamp(0, 6) is ReLU6, MobileNetV2's activation function.
        "clamp" => builder.clamp(
            input(0)?,
            Some(&MlClampOptions {
                min_value: opt_f64(opts, "minValue"),
                max_value: opt_f64(opts, "maxValue"),
                label,
            }),
        ),
        "add" => builder.add(input(0)?, input(1)?, Some(&MlOperatorOptions { label })),
        "gemm" => builder.gemm(
            input(0)?,
            input(1)?,
            Some(&MlGemmOptions {
                c: opt_operand("c")?,
                alpha: opt_f64(opts, "alpha"),
                beta: opt_f64(opts, "beta"),
                a_transpose: opt_bool(opts, "aTranspose"),
                b_transpose: opt_bool(opts, "bTranspose"),
                label,
            }),
        ),
        "reshape" => builder.reshape(
            input(0)?,
            &opt_u32s(opts, "newShape").unwrap_or_default(),
            Some(&MlOperatorOptions { label }),
        ),
        "averagePool2d" | "globalAveragePool" => {
            let non_empty_u32s =
                |key: &str| opt_u32s(opts, key).filter(|values| !values.is_empty());
            builder.average_pool2d(
                input(0)?,
                Some(&MlPool2dOptions {
                    window_dimensions: non_empty_u32s("windowDimensions"),
                    padding: non_empty_u32s("padding"),
                    strides: non_empty_u32s("strides"),
                    dilations: non_empty_u32s("dilations"),
                    layout: match opt_str(opts, "layout") {
                        None | Some("") => None,
                        Some("nchw") => Some(MlInputOperandLayout::Nchw),
                        Some("nhwc") => Some(MlInputOperandLayout::Nhwc),
                        Some(layout) => {
                            return Err(format!("{}: unsupported layout {layout}", node.id).into());
                        }
                    },
                    output_shape_rounding: match opt_str(opts, "outputShapeRounding") {
                        None | Some("") => None,
                        Some("floor") => Some(MlRoundingType::Floor),
                        Some("ceil") => Some(MlRoundingType::Ceil),
                        Some(rounding) => {
                            return Err(
                                format!("{}: unsupported rounding {rounding}", node.id).into()
                            );
                        }
                    },
                    output_sizes: non_empty_u32s("outputSizes"),
                    label,
                }),
            )
        }
        op => {
            return Err(format!("{}: operator {op} is not supported by this demo", node.id).into());
        }
    })
}

fn opt_str<'a>(opts: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    opts.get(key)?.as_str()
}

fn opt_bool(opts: &Map<String, Value>, key: &str) -> Option<bool> {
    opts.get(key)?.as_bool()
}

fn opt_u32(opts: &Map<String, Value>, key: &str) -> Option<u32> {
    opts.get(key)?.as_u64().map(|value| value as u32)
}

fn opt_f64(opts: &Map<String, Value>, key: &str) -> Option<f64> {
    opts.get(key)?.as_f64()
}

fn opt_u32s(opts: &Map<String, Value>, key: &str) -> Option<Vec<u32>> {
    opts.get(key)?
        .as_array()?
        .iter()
        .map(|item| item.as_u64().map(|num| num as u32))
        .collect()
}

fn data_type(dtype: &DataType) -> Result<MlOperandDataType, Error> {
    Ok(match dtype {
        DataType::Float32 => MlOperandDataType::Float32,
        DataType::Float16 => MlOperandDataType::Float16,
        DataType::Int32 => MlOperandDataType::Int32,
        DataType::Uint32 => MlOperandDataType::Uint32,
        DataType::Int64 => MlOperandDataType::Int64,
        DataType::Uint64 => MlOperandDataType::Uint64,
        DataType::Int8 => MlOperandDataType::Int8,
        DataType::Uint8 => MlOperandDataType::Uint8,
        other => return Err(format!("data type {other:?} has no WebNN equivalent").into()),
    })
}
