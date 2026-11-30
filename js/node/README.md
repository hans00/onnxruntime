# ONNX Runtime Node.js Binding

ONNX Runtime Node.js binding enables Node.js applications to run ONNX model inference.

## Usage

Install the latest stable version:

```
npm install onnxruntime-node
```

Install the nightly version:

```
npm install onnxruntime-node@dev
```

Refer to [ONNX Runtime JavaScript examples](https://github.com/microsoft/onnxruntime-inference-examples/tree/main/js) for samples and tutorials.

## Requirements

ONNXRuntime works on Node.js v16.x+ (recommend v20.x+) or Electron v15.x+ (recommend v28.x+).

The following table lists the supported versions of ONNX Runtime Node.js binding provided with pre-built binaries.

| EPs/Platforms | Windows x64        | Windows arm64      | Linux x64          | Linux arm64        | MacOS x64          | MacOS arm64        |
| ------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| CPU           | ✔️                 | ✔️                 | ✔️                 | ✔️                 | ✔️                 | ✔️                 |
| WebGPU        | ✔️ <sup>\[1]</sup> | ✔️ <sup>\[1]</sup> | ✔️ <sup>\[1]</sup> | ❌ <sup>\[2]</sup> | ✔️ <sup>\[1]</sup> | ✔️ <sup>\[1]</sup> |
| DirectML      | ✔️                 | ✔️                 | ❌                 | ❌                 | ❌                 | ❌                 |
| CUDA          | ❌                 | ❌                 | ✔️<sup>\[3]</sup>  | ❌                 | ❌                 | ❌                 |
| CoreML        | ❌                 | ❌                 | ❌                 | ❌                 | ✔️                 | ✔️                 |

- \[1]: WebGPU support is currently experimental.
- \[2]: WebGPU support is not available on Linux arm64 yet in the pre-built binaries.
- \[3]: CUDA v12. See [CUDA EP Installation](#cuda-ep-installation) for details.

To use on platforms without pre-built binaries, you can build Node.js binding from source and consume it by `npm install <onnxruntime_repo_root>/js/node/`. See also [instructions](https://onnxruntime.ai/docs/build/inferencing.html#apis-and-language-bindings) for building ONNX Runtime Node.js binding locally.

## Session creation

`InferenceSession.create()` defers native initialization and model loading to the next event-loop turn.
Sessions with `epContextDataRead` load on a native worker thread so JavaScript can service read callbacks.
Other sessions retain the synchronous native fast path after that initial deferral.

# GPU Support

Right now, the Windows version supports WebGPU execution provider and DML execution provider. Linux x64 can use CUDA and TensorRT.

## CUDA EP Installation

To use CUDA EP, you need to install the CUDA EP binaries. By default, the CUDA EP binaries are installed automatically when you install the package. If you want to skip the installation, you can pass the `--onnxruntime-node-install=skip` flag to the installation command.

```
npm install onnxruntime-node --onnxruntime-node-install=skip
```

~~You can also use this flag to specify the version of the CUDA: (v11 or v12)~~ CUDA v11 is no longer supported since v1.22.

# Plugin Execution Providers

EPs shipped as their own library (e.g. [onnxruntime-qnn](https://github.com/onnxruntime/onnxruntime-qnn),
[onnxruntime-ep-neuropilot](https://github.com/onnxruntime/onnxruntime-ep-neuropilot)) are registered with
ONNX Runtime and then selected by name. `'qnn'` and `'neuropilot'` are aliases of `QNNExecutionProvider` and
`NeuroPilotExecutionProvider`, whose libraries are loaded by their default file name when not registered yet.

```js
const ort = require('onnxruntime-node');

// optional: register explicitly, or pass `libraryPath` in the EP options instead
ort.registerExecutionProviderLibrary('QNNExecutionProvider', '/opt/qnn/libonnxruntime_providers_qnn.so');
console.log(ort.getEpDevices());

const session = await ort.InferenceSession.create('model.onnx', {
  executionProviders: [{ name: 'qnn', backendType: 'htp', enableHtpSharedMemoryAllocator: true }],
  preferredOutputLocation: 'cpu-pinned',
});
```

Other EP options are passed to the EP with their names converted from camelCase to snake_case (booleans become
`'1'` / `'0'`). `deviceType` (`'npu'`, `'gpu'` or `'cpu'`) selects the EP device.

`preferredOutputLocation: 'cpu-pinned'` (for all outputs, or per output name) asks for outputs in memory of the EP
that the CPU can access directly, such as QNN HTP shared memory. Such outputs are Tensors with location
`'cpu-pinned'` whose `data` is that memory, without a copy. Like a buffer passed to `Tensor.fromPinnedBuffer()`, it
belongs to the Tensor's data and is released when the data is garbage collected; there is nothing to dispose.

Feeding a pinned output back as an input, e.g. a KV cache, passes the EP its own memory without a copy. Each run
allocates new pinned outputs, which costs more than it saves on QNN. To reuse memory, pass earlier pinned outputs as
preallocated outputs, e.g. alternating between two sets in a KV cache loop:

```js
let past = await session.run(feeds); // allocates
let next = await session.run({ ...feeds, ...asPastInputs(past) }); // allocates the second set
for (;;) {
  [past, next] = [next, await session.run({ ...feeds, ...asPastInputs(next) }, past)]; // writes into `past`
}
```

`'cpu-pinned'` is a preference. An output is returned as an ordinary `'cpu'` Tensor when no EP of the session offers
host-accessible memory (for QNN: `enableHtpSharedMemoryAllocator: true`), when its shape is not fully static (pinned
outputs are allocated before the run), or where the runtime refuses external ArrayBuffers (Electron).

## License

License information can be found [here](https://github.com/microsoft/onnxruntime/blob/main/README.md#license).
