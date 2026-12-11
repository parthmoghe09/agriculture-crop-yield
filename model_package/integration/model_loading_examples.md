# Model Loading Examples

All 10 models load and execute directly in the browser via `onnxruntime-web`:

```js
import * as ort from 'onnxruntime-web';

const session = await ort.InferenceSession.create('/models/regression/linear_regression.onnx');
const feeds = {
  Rainfall_mm: new ort.Tensor('float32', Float32Array.from([550.0]), [1, 1]),
  Temperature_Celsius: new ort.Tensor('float32', Float32Array.from([27.5]), [1, 1]),
  Days_to_Harvest: new ort.Tensor('float32', Float32Array.from([105.0]), [1, 1]),
  Fertilizer_Used: new ort.Tensor('float32', Float32Array.from([1.0]), [1, 1]),
  Irrigation_Used: new ort.Tensor('float32', Float32Array.from([1.0]), [1, 1]),
  Region: new ort.Tensor('string', ['North'], [1, 1]),
  Soil_Type: new ort.Tensor('string', ['Loam'], [1, 1]),
  Crop: new ort.Tensor('string', ['Wheat'], [1, 1]),
  Weather_Condition: new ort.Tensor('string', ['Sunny'], [1, 1]),
};
const results = await session.run(feeds);
console.log(results);
```
