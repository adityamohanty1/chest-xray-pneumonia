# Credits for the online scanner

**Model** (`part0.bin` to `part2.bin`): `densenet121-res224-rsna` from TorchXRayVision by Joseph Paul Cohen et al.
(https://github.com/mlmed/torchxrayvision, https://arxiv.org/abs/2111.00595). Weights licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changes: converted to ONNX, weights stored as 8-bit numbers,
split into parts, and only the pneumonia output kept. This project did not train it.

**Sample X-rays** (`../samples`): COVID-19 Image Repository, Hannover Medical School, Winther et al. 2020
(https://doi.org/10.6084/m9.figshare.12275009), CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/).
Changes: resized. Files 441c9cdd, ada8c494 and a8ac1969.

**ONNX Runtime Web** by Microsoft (MIT License), loaded from jsDelivr.
