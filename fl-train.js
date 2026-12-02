// fl-train.js — the TensorFlow.js side: model, local client training, evaluation.
// `tf` is the global TensorFlow.js object loaded by the page's <script> tag.
import { IMAGE_SIZE } from './data.js';

/** Create and compile a small model. kind: 'mlp' (fast) or 'cnn' (more accurate, slower). */
export function createModel(tf, kind, learningRate, seed) {
  const init = () => tf.initializers.glorotUniform({ seed });
  const model = tf.sequential();
  if (kind === 'cnn') {
    model.add(tf.layers.reshape({ targetShape: [28, 28, 1], inputShape: [IMAGE_SIZE] }));
    model.add(tf.layers.conv2d({ filters: 8, kernelSize: 5, activation: 'relu', kernelInitializer: init() }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    model.add(tf.layers.conv2d({ filters: 16, kernelSize: 5, activation: 'relu', kernelInitializer: init() }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({ units: 10, activation: 'softmax', kernelInitializer: init() }));
  } else {
    model.add(tf.layers.dense({ units: 128, activation: 'relu', inputShape: [IMAGE_SIZE], kernelInitializer: init() }));
    model.add(tf.layers.dense({ units: 10, activation: 'softmax', kernelInitializer: init() }));
  }
  // Plain SGD, as in the original FedAvg paper. SGD keeps no state between clients.
  model.compile({ optimizer: tf.train.sgd(learningRate), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
  return model;
}

/** Read the model's weights as plain Float32Arrays (one per layer tensor). */
export function getWeights(model) {
  return model.getWeights().map((w) => w.dataSync().slice());
}

/** Overwrite the model's weights from plain Float32Arrays. */
export function setWeights(tf, model, arrays) {
  const shapes = model.getWeights().map((w) => w.shape);
  const tensors = arrays.map((a, i) => tf.tensor(a, shapes[i]));
  model.setWeights(tensors);
  tensors.forEach((t) => t.dispose());
}

/**
 * One client's local training: start from the global weights, run `epochs` passes over
 * the client's own data, and return the updated weights. Raw data never leaves this function;
 * only the weights do — that is the core idea of federated learning.
 */
export async function trainClient(tf, model, globalWeights, x, y, numClasses, epochs, batchSize) {
  setWeights(tf, model, globalWeights);
  const xs = tf.tensor2d(x, [y.length, IMAGE_SIZE]);
  const labels = tf.tensor1d(Int32Array.from(y), 'int32');
  const ys = tf.oneHot(labels, numClasses).toFloat();
  // shuffle: false because the caller already shuffles with the seeded rng (reproducible runs).
  await model.fit(xs, ys, { epochs, batchSize, shuffle: false, verbose: 0 });
  tf.dispose([xs, labels, ys]);
  return getWeights(model);
}

/** Evaluate the global model on the test set. Returns { loss, accuracy }. */
export function evaluate(tf, model, globalWeights, testTensors) {
  setWeights(tf, model, globalWeights);
  const [lossT, accT] = model.evaluate(testTensors.xs, testTensors.ys, { batchSize: 512 });
  const result = { loss: lossT.dataSync()[0], accuracy: accT.dataSync()[0] };
  tf.dispose([lossT, accT]);
  return result;
}

/** Build the (kept) test tensors once per run. */
export function makeTestTensors(tf, testX, testY, numClasses) {
  const xs = tf.tensor2d(testX, [testY.length, IMAGE_SIZE]);
  const labels = tf.tensor1d(Int32Array.from(testY), 'int32');
  const ys = tf.oneHot(labels, numClasses).toFloat();
  labels.dispose();
  return { xs, ys, dispose: () => tf.dispose([xs, ys]) };
}

/** Pick a backend: 'auto' tries WebGPU, then WebGL, then plain CPU. Returns the backend used. */
export async function chooseBackend(tf, wanted) {
  const order = wanted === 'auto' ? ['webgpu', 'webgl', 'cpu'] : [wanted, 'webgl', 'cpu'];
  for (const name of order) {
    if (name === 'webgpu' && !('gpu' in navigator)) continue;
    try {
      if (await tf.setBackend(name)) {
        await tf.ready();
        return tf.getBackend();
      }
    } catch (e) {
      /* try the next backend */
    }
  }
  return tf.getBackend();
}
