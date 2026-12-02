// data.js — loads MNIST in the browser, or makes a small synthetic stand-in for offline use.
import { makeRng } from './fl-core.js';

// MNIST as hosted for the official TensorFlow.js examples: 65,000 images packed into
// one PNG "sprite" (one 784-pixel row per image) plus a file of one-hot labels.
const MNIST_IMAGES_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
const MNIST_LABELS_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';
const IMAGE_SIZE = 784;
const NUM_CLASSES = 10;
const TOTAL = 65000;
const TRAIN_END = 55000; // images 0..54,999 are for training, 55,000..64,999 for testing

/**
 * Returns { trainX, trainY, testX, testY, numClasses, name }.
 * X arrays are Float32Array (n * 784, values 0..1); Y arrays are Uint8Array of class ids.
 */
export async function loadMnist(trainSize, testSize, onProgress = () => {}) {
  onProgress('Downloading MNIST images (about 10 MB)…');
  const img = new Image();
  img.crossOrigin = 'anonymous';
  const imgLoaded = new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = () => reject(new Error('Could not download MNIST images. Check the network, or choose the synthetic dataset.'));
  });
  img.src = MNIST_IMAGES_URL;
  const labelsResponse = fetch(MNIST_LABELS_URL);
  await imgLoaded;

  // Only decode the rows we need: the first trainSize training rows and the first testSize test rows.
  const pixels = (startRow, rows) => {
    const canvas = document.createElement('canvas');
    canvas.width = IMAGE_SIZE;
    canvas.height = rows;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, startRow, IMAGE_SIZE, rows, 0, 0, IMAGE_SIZE, rows);
    const rgba = ctx.getImageData(0, 0, IMAGE_SIZE, rows).data;
    const out = new Float32Array(rows * IMAGE_SIZE);
    for (let j = 0; j < out.length; j++) out[j] = rgba[j * 4] / 255;
    return out;
  };
  onProgress('Decoding images…');
  const trainX = pixels(0, trainSize);
  const testX = pixels(TRAIN_END, testSize);

  const res = await labelsResponse;
  if (!res.ok) throw new Error('Could not download MNIST labels (HTTP ' + res.status + ').');
  const oneHot = new Uint8Array(await res.arrayBuffer());
  if (oneHot.length !== TOTAL * NUM_CLASSES) throw new Error('MNIST labels file has an unexpected size.');
  const toClass = (row) => {
    for (let c = 0; c < NUM_CLASSES; c++) if (oneHot[row * NUM_CLASSES + c] === 1) return c;
    return 0;
  };
  const trainY = Uint8Array.from({ length: trainSize }, (_, i) => toClass(i));
  const testY = Uint8Array.from({ length: testSize }, (_, i) => toClass(TRAIN_END + i));
  return { trainX, trainY, testX, testY, numClasses: NUM_CLASSES, name: 'MNIST' };
}

/**
 * Synthetic stand-in with the same shape as MNIST (28x28, 10 classes): each class has a
 * random "prototype" image, and samples are that prototype plus noise. Needs no network,
 * so it works on locked-down campus networks and for automated tests.
 */
export function makeSynthetic(trainSize, testSize, seed = 1) {
  const rng = makeRng(seed);
  const prototypes = Array.from({ length: NUM_CLASSES }, () =>
    Float32Array.from({ length: IMAGE_SIZE }, () => (rng() < 0.2 ? 1 : 0))
  );
  const make = (n) => {
    const X = new Float32Array(n * IMAGE_SIZE);
    const Y = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const c = Math.floor(rng() * NUM_CLASSES);
      Y[i] = c;
      for (let j = 0; j < IMAGE_SIZE; j++) {
        // Weak signal + strong noise, tuned so IID vs non-IID differences show clearly.
        const v = prototypes[c][j] * 0.25 + rng() * 1.0;
        X[i * IMAGE_SIZE + j] = Math.min(1, v);
      }
    }
    return [X, Y];
  };
  const [trainX, trainY] = make(trainSize);
  const [testX, testY] = make(testSize);
  return { trainX, trainY, testX, testY, numClasses: NUM_CLASSES, name: 'Synthetic' };
}

/** Copy the rows listed in `indices` into a new contiguous Float32Array / Uint8Array. */
export function gatherRows(X, Y, indices) {
  const x = new Float32Array(indices.length * IMAGE_SIZE);
  const y = new Uint8Array(indices.length);
  indices.forEach((row, i) => {
    x.set(X.subarray(row * IMAGE_SIZE, (row + 1) * IMAGE_SIZE), i * IMAGE_SIZE);
    y[i] = Y[row];
  });
  return { x, y };
}

export { IMAGE_SIZE, NUM_CLASSES };
