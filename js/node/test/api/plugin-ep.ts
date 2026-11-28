// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import assert from 'assert';
import { InferenceSession, Tensor } from 'onnxruntime-common';
import * as path from 'path';

import { getEpDevices, registerExecutionProviderLibrary } from '../../lib/backend';
import { ORT_ROOT } from '../test-utils';

// Y = X * W, with W = [1, 2, 3, 4, 5, 6] and X, Y of shape [3, 2].
const MODEL = path.join(ORT_ROOT, 'onnxruntime/test/testdata/mul_1.onnx');
const PINNED_VALUE_KEY = Symbol.for('onnxruntime.pinnedValue');

// The example plugin EP (onnxruntime/test/autoep/library/example_plugin_ep), which offers host-accessible memory.
const EXAMPLE_EP_LIBRARY = process.env.ORT_NODE_TEST_EXAMPLE_PLUGIN_EP;
const EXAMPLE_EP = 'example_ep';

describe('API Tests - plugin execution providers', () => {
  it('getEpDevices() lists the built-in CPU EP', () => {
    const devices = getEpDevices();
    assert(devices.some((device) => device.epName === 'CPUExecutionProvider' && device.deviceType === 'cpu'));
  });

  it('rejects a library that cannot be loaded', () => {
    assert.throws(
      () => registerExecutionProviderLibrary('missing_ep', '/nonexistent/libmissing_ep.so'),
      /Failed to register execution provider library/,
    );
  });

  it("rejects 'cpu-pinned' outputs without an EP that has host-accessible memory", async () => {
    await assert.rejects(InferenceSession.create(MODEL, { preferredOutputLocation: 'cpu-pinned' }), /host-accessible/);
  });

  describe('example plugin EP', () => {
    let session: InferenceSession;
    const x = new Tensor('float32', Float32Array.from([1, 2, 3, 4, 5, 6]), [3, 2]);

    before(async function () {
      if (!EXAMPLE_EP_LIBRARY) {
        // eslint-disable-next-line no-invalid-this
        this.skip();
      }
      registerExecutionProviderLibrary(EXAMPLE_EP, EXAMPLE_EP_LIBRARY);
      session = await InferenceSession.create(MODEL, {
        executionProviders: [{ name: EXAMPLE_EP, deviceType: 'cpu' }],
        preferredOutputLocation: 'cpu-pinned',
      });
    });

    after(async () => {
      await session?.release();
    });

    it('registers a library once per name', () => {
      registerExecutionProviderLibrary(EXAMPLE_EP, EXAMPLE_EP_LIBRARY!);
      assert.throws(() => registerExecutionProviderLibrary(EXAMPLE_EP, '/other/lib.so'), /already registered/);
      const devices = getEpDevices().filter((device) => device.epName === EXAMPLE_EP);
      assert(devices.length > 0);
      assert(devices.some((device) => device.hostAccessibleMemory));
    });

    it("returns 'cpu-pinned' outputs over host-accessible memory", async () => {
      const y = (await session.run({ X: x })).Y;
      assert.strictEqual(y.location, 'cpu-pinned');
      assert.deepStrictEqual(y.dims, [3, 2]);
      assert.deepStrictEqual(Array.from(y.data as Float32Array), [1, 4, 9, 16, 25, 36]);
      assert.strictEqual(typeof (y as unknown as Record<symbol, unknown>)[PINNED_VALUE_KEY], 'object');
    });

    it("feeds 'cpu-pinned' outputs back as inputs", async () => {
      let y = (await session.run({ X: x })).Y;
      for (let i = 0; i < 3; i++) {
        y = (await session.run({ X: y })).Y;
      }
      assert.deepStrictEqual(Array.from(y.data as Float32Array), [1, 32, 243, 1024, 3125, 7776]);

      // found by its data as well, without the lease
      const rebuilt = Tensor.fromPinnedBuffer('float32', y.data as Float32Array, y.dims);
      assert.strictEqual(((await session.run({ X: rebuilt })).Y.data as Float32Array)[1], 64);
    });

    it("copies 'cpu-pinned' data that the binding did not allocate", async () => {
      const foreign = Tensor.fromPinnedBuffer('float32', Float32Array.from([1, 1, 1, 1, 1, 2]), [3, 2]);
      assert.deepStrictEqual(
        Array.from((await session.run({ X: foreign })).Y.data as Float32Array),
        [1, 2, 3, 4, 5, 12],
      );
    });

    it("accepts 'cpu-pinned' per output", async () => {
      const perOutput = await InferenceSession.create(MODEL, {
        executionProviders: [{ name: EXAMPLE_EP, deviceType: 'cpu' }],
        preferredOutputLocation: { Y: 'cpu-pinned' },
      });
      try {
        assert.strictEqual((await perOutput.run({ X: x })).Y.location, 'cpu-pinned');
      } finally {
        await perOutput.release();
      }
    });

    it('rejects an EP device type that the EP does not offer', async () => {
      await assert.rejects(
        InferenceSession.create(MODEL, { executionProviders: [{ name: EXAMPLE_EP, deviceType: 'npu' }] }),
        /has no npu device/,
      );
    });
  });
});
