## CPU: Jetson Nano next to the Pis (1 core ms / 4 cores frames/s)

| Model | Engine | Jetson 1c | Jetson 4c | Pi 4 1c | Pi 4 4c | Pi 2 1c | Pi 2 4c | Jetson mem |
|---|---|---|---|---|---|---|---|---|
| Det-S | C, int8 | 28.0 | 131.0 | 20.3 | 187.0 | 124.5 | 30.7 | 1916 kB |
| Det-W | C, int8 | 68.9 | 48.4 | 46.5 | 67.1 | 315.6 | 12.0 | 2232 kB |
| Det-S | ncnn int8 | 14.4 | 161.4 | 11.9 | 172.0 | 91.4 | 29.3 | 44724 kB |
| YOLOv8-pico | ncnn int8 | 32.7 | 49.2 | 27.5 | 50.8 | 215.4 | 7.6 | 50644 kB |
| NanoDet-Plus-m | ncnn int8 | 124.6 | 19.3 | 111.9 | 15.9 | 751.7 | 3.1 | 56648 kB |
| YOLOv8n | ncnn int8 | 157.9 | 16.9 | 131.6 | 14.7 | 879.7 | 3.1 | 73092 kB |
| SSDLite | ncnn int8 | 165.9 | 15.9 | 136.8 | 13.0 | 1050.6 | 2.6 | 65268 kB |
| YOLO11n | ncnn int8 | 168.0 | 15.8 | 137.8 | 14.3 | 988.2 | 2.8 | 65532 kB |
| Det-S | ONNX fp32 | 27.7 | 115.7 | 22.4 | -- | -- | -- | 63896 kB |
| Det-W | ONNX fp32 | 60.1 | 55.5 | 48.7 | -- | -- | -- | 64332 kB |

## GPU: TensorRT (network only, batch 1; latency includes host-device copies)

| Model | fp32 ms | fp16 ms | fp16 GPU compute ms | fp16 frames/s | fp16 mean input power W |
|---|---|---|---|---|---|
| Det-S | 1.64 | 1.47 | 1.43 | 674.7 | 6.81 |
| Det-W | 2.77 | 1.88 | 1.84 | 527.6 | 6.69 |
| YOLOv8-pico | 5.93 | 6.34 | 6.14 | 155.4 | 6.10 |
| NanoDet-Plus-m | 21.26 | 19.33 | 19.17 | 51.7 | 7.23 |
| YOLOv8n | 17.13 | 11.84 | 11.72 | 84.3 | 7.17 |
| SSDLite | 25.14 | 22.62 | 22.48 | 44.2 | 6.82 |
| YOLO11n | 17.23 | 12.83 | 12.70 | 77.9 | 7.10 |

## Energy at 15 frames/s (default clocks, MAXN; module input power)

Idle: 1.22 W (runs: 1.23, 1.22)

| Run | frames/s | missed | p50 ms | p99 ms | input W | above idle W | mJ/frame | above idle mJ/frame | max temp C |
|---|---|---|---|---|---|---|---|---|---|
| c_small_360_cv_f0 | 15.00 | 0 | 30.7 | 34.3 | 2.13 | 0.91 | 142 | 61 | 46.0 |
| c_small_wide_360_cv_f0 | 14.25 | 225 | 70.1 | 71.0 | 2.98 | 1.76 | 209 | 123 | 49.5 |
| trt_dets_fp16 | 15.00 | 0 | 14.4 | 18.5 | 1.46 | 0.23 | 97 | 16 | 49.0 |
| trt_detw_fp16 | 15.00 | 0 | 17.0 | 20.9 | 1.44 | 0.22 | 96 | 14 | 44.5 |
| trt_yolopico_fp16 | 15.00 | 0 | 21.2 | 24.8 | 2.20 | 0.98 | 146 | 65 | 44.0 |
| trt_nanodet_fp16 | 15.00 | 0 | 22.8 | 28.4 | 3.50 | 2.27 | 233 | 152 | 50.0 |
| trt_yolov8n_fp16 | 15.00 | 0 | 24.3 | 27.1 | 2.82 | 1.60 | 188 | 106 | 50.0 |
| trt_yolo11n_fp16 | 15.00 | 0 | 22.5 | 26.5 | 2.89 | 1.67 | 193 | 112 | 50.5 |
| ncnn4_yolopico | 15.00 | 0 | 23.4 | 30.9 | 2.83 | 1.61 | 189 | 107 | 50.5 |
| ncnn4_nanodet | 14.97 | 8 | 50.3 | 56.6 | 4.79 | 3.56 | 320 | 238 | 59.0 |
| ncnn4_yolov8n | 14.97 | 9 | 59.7 | 64.2 | 5.17 | 3.95 | 346 | 264 | 61.0 |
| ncnn4_ssdlite | 14.96 | 12 | 63.4 | 68.9 | 5.42 | 4.20 | 362 | 281 | 62.0 |
| ncnn4_yolo11n | 14.97 | 10 | 64.1 | 72.2 | 5.42 | 4.20 | 362 | 281 | 61.5 |
| long_c_dets | 15.00 | 0 | 30.5 | 33.8 | 2.10 | 0.88 | 140 | 59 | 45.5 |
| long_trt_yolov8n | 15.00 | 0 | 24.1 | 26.1 | 2.78 | 1.56 | 186 | 104 | 49.5 |
| trt_ssdlite_fp16 | 15.00 | 0 | 24.7 | 28.5 | 3.88 | 2.66 | 259 | 178 | 55.0 |

## fp16 accuracy check (fold 0, mAP@0.5 %)

| Model | ONNX fp32 | TRT fp32 | TRT fp16 | fp16 - ONNX (points) |
|---|---|---|---|---|
| Det-S | 65.28 | 65.28 | 65.24 | -0.04 |
| Det-W | 70.41 | 70.41 | 70.50 | 0.09 |
| YOLOv8-pico | 62.88 | 62.88 | 62.97 | 0.09 |
| NanoDet-Plus-m | 76.89 | 76.89 | 76.90 | 0.01 |
| YOLOv8n | 75.27 | 75.27 | 75.34 | 0.07 |
| SSDLite | 66.77 | 66.77 | 66.81 | 0.03 |
| YOLO11n | 61.85 | 61.85 | 61.72 | -0.13 |
