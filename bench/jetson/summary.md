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

## Energy at 15 frames/s (default clocks, MAXN; module input power)

Idle: -- W (runs: )

| Run | frames/s | missed | p50 ms | p99 ms | input W | above idle W | mJ/frame | above idle mJ/frame | max temp C |
|---|---|---|---|---|---|---|---|---|---|

## fp16 accuracy check (fold 0, mAP@0.5 %)

| Model | ONNX fp32 | TRT fp32 | TRT fp16 | fp16 - ONNX (points) |
|---|---|---|---|---|
| Det-S | 65.28 | -- | -- | -- |
| Det-W | 70.41 | -- | -- | -- |
| YOLOv8-pico | 62.88 | -- | -- | -- |
| NanoDet-Plus-m | 76.89 | -- | -- | -- |
| YOLOv8n | 75.27 | -- | -- | -- |
| SSDLite | 66.77 | -- | -- | -- |
| YOLO11n | 61.85 | -- | -- | -- |
