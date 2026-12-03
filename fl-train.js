// fl-train.js — the TensorFlow.js side: model, local client training (FedAvg / FedProx), evaluation.
// `tf` is the global TensorFlow.js object loaded by the page's <script> tag.
import { IMAGE_SIZE } from './data.js';

/** Create a small model. kind: 'logreg' (tiny), 'mlp' (fast) or 'cnn' (more accurate, slower). */
export function createModel(tf, kind, seed) {
  const init = () => tf.initializers.glorotUniform({ seed });
  const model = tf.sequential();
  if (kind === 'cnn') {
    model.add(tf.layers.reshape({ targetShape: [28, 28, 1], inputShape: [IMAGE_SIZE] }));
    model.add(tf.layers.conv2d({ filters: 8, kernelSize: 5, activation: 'relu', kernelInitializer: init() }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    model.add(tf.layers.conv2d({ filters: 16, kernelSize: 5, activation: 'relu', kernelInitializer: init() }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({ units: 10, kernelInitializer: init() })); // outputs logits
  } else if (kind === 'logreg') {
    // Logistic regression: one weight per pixel per digit (7,850 numbers). Small models need
    // much less noise for the same privacy, which is why DP experiments often start here.
    model.add(tf.layers.dense({ units: 10, inputShape: [IMAGE_SIZE], kernelInitializer: init() })); // outputs logits
  } else {
    model.add(tf.layers.dense({ units: 128, activation: 'relu', inputShape: [IMAGE_SIZE], kernelInitializer: init() }));
    model.add(tf.layers.dense({ units: 10, kernelInitializer: init() })); // outputs logits
  }
  // The last layer outputs raw scores (logits). The loss applies softmax internally, which keeps the
  // gradient non-zero even when the model is very confident (a clipped-probability loss would not).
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
 * One client's local training, starting from the global weights.
 *   FedAvg  (mu = 0): minimise the client's own loss F_k(w).
 *   FedProx (mu > 0): minimise F_k(w) + (mu / 2) * ||w - w_global||^2, which pulls the
 *                     client back towards the global model and limits client drift.
 * Only the new weights leave this function; the raw data never does.
 * Returns { weights, loss } where loss is the client's average data loss in its last epoch.
 */
export async function trainClient(tf, model, optimizer, globalWeights, x, y, numClasses, epochs, batchSize, mu = 0) {
  setWeights(tf, model, globalWeights);
  const vars = model.trainableWeights.map((w) => w.read());
  const n = y.length;
  const xs = tf.tensor2d(x, [n, IMAGE_SIZE]);
  const ys = tf.tidy(() => tf.oneHot(tf.tensor1d(Int32Array.from(y), 'int32'), numClasses).toFloat());
  const anchors = mu > 0 ? globalWeights.map((a, i) => tf.tensor(a, vars[i].shape)) : null;
  const lastEpochLosses = [];

  for (let e = 0; e < epochs; e++) {
    for (let start = 0; start < n; start += batchSize) {
      const size = Math.min(batchSize, n - start);
      let dataLoss = null;
      const cost = optimizer.minimize(() => {
        const xb = xs.slice([start, 0], [size, IMAGE_SIZE]);
        const yb = ys.slice([start, 0], [size, numClasses]);
        const logits = model.apply(xb, { training: true });
        const ce = tf.losses.softmaxCrossEntropy(yb, logits);
        if (!anchors) return ce;
        dataLoss = tf.keep(ce.clone());
        const prox = tf.addN(vars.map((v, i) => tf.sum(tf.square(tf.sub(v, anchors[i])))));
        return tf.add(ce, tf.mul(mu / 2, prox));
      }, true, vars);
      if (e === epochs - 1) {
        // Report only the data loss, so FedAvg and FedProx losses are comparable.
        if (dataLoss) { lastEpochLosses.push(dataLoss); cost.dispose(); } else lastEpochLosses.push(cost);
      } else {
        cost.dispose();
        if (dataLoss) dataLoss.dispose();
      }
    }
  }
  const meanT = tf.tidy(() => tf.stack(lastEpochLosses).mean());
  const loss = meanT.dataSync()[0];
  tf.dispose([xs, ys, meanT, ...lastEpochLosses, ...(anchors || [])]);
  return { weights: getWeights(model), loss };
}

/** Evaluate the global model on the test set. Returns { loss, accuracy }. */
export function evaluate(tf, model, globalWeights, testTensors) {
  setWeights(tf, model, globalWeights);
  const [lossT, accT] = tf.tidy(() => {
    const logits = model.predict(testTensors.xs, { batchSize: 512 });
    const loss = tf.losses.softmaxCrossEntropy(testTensors.ys, logits);
    const acc = logits.argMax(1).equal(testTensors.ys.argMax(1)).toFloat().mean();
    return [loss, acc];
  });
  const result = { loss: lossT.dataSync()[0], accuracy: accT.dataSync()[0] };
  tf.dispose([lossT, accT]);
  return result;
}

/** Build the (kept) test tensors once per run. */
export function makeTestTensors(tf, testX, testY, numClasses) {
  const xs = tf.tensor2d(testX, [testY.length, IMAGE_SIZE]);
  const ys = tf.tidy(() => tf.oneHot(tf.tensor1d(Int32Array.from(testY), 'int32'), numClasses).toFloat());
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

/** Share of the given test images that the global model classifies as `target` (attack success rate). */
export function targetRate(tf, model, globalWeights, xs, target) {
  if (!xs || xs.shape[0] === 0) return null;
  setWeights(tf, model, globalWeights);
  const rate = tf.tidy(() => model.predict(xs, { batchSize: 512 }).argMax(1).equal(tf.scalar(target, 'int32')).toFloat().mean());
  const v = rate.dataSync()[0];
  rate.dispose();
  return v;
}
