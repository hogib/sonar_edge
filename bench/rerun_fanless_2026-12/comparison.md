| Group | Item | Paper | Rerun | Diff % | Unit |
|---|---|---|---|---|---|
| tab:cost Pi 4 C int8 | Det-S 1 core | 20.3 | 20.23 | -0.3 | ms |
| tab:cost Pi 4 C int8 | Det-S 4 processes | 187 | 187.0 | -0.0 | frames/s |
| tab:cost Pi 4 C int8 | Det-S memory | 2.3 | 2.34 | 1.7 | MB (VmHWM kB/1000) |
| tab:cost Pi 4 C int8 | Det-W 1 core | 46.5 | 46.2 | -0.7 | ms |
| tab:cost Pi 4 C int8 | Det-W 4 processes | 67.1 | 67.63 | 0.8 | frames/s |
| tab:cost Pi 4 C int8 | Det-W memory | 2.6 | 2.61 | 0.3 | MB (VmHWM kB/1000) |
| tab:cost Pi 2 C int8 | Det-S 1 core (best NEON) | 124.5 | 124.67 | 0.1 | ms |
| tab:cost Pi 2 C int8 | Det-S 4 processes | 30.7 | 30.01 | -2.2 | frames/s |
| tab:cost Pi 2 C int8 | Det-W 1 core (best NEON) | 315.6 | 316.0 | 0.1 | ms |
| tab:cost Pi 2 C int8 | Det-W 4 processes | 12.0 | 11.94 | -0.5 | frames/s |
| ONNX fp32 Pi 4 | Det-S 1 thread | 22.4 | 22.65 | 1.1 | ms |
| ONNX fp32 Pi 4 | Det-S 4 threads | 9.0 | 8.62 | -4.2 | ms |
| ONNX fp32 Pi 4 | Det-W 1 thread | 48.7 | 51.27 | 5.3 ** | ms |
| ONNX fp32 Pi 4 | Det-W 4 threads | 17.2 | 16.93 | -1.6 | ms |
| ONNX fp32 Pi 4 | YOLOv8n 1 thread | 285.8 | 299.11 | 4.7 | ms |
| ONNX fp32 Pi 4 | YOLOv8n 4 threads | 107.8 | 110.11 | 2.1 | ms |
| ONNX fp32 Pi 4 | YOLO11n 1 thread | 244.3 | 231.53 | -5.2 ** | ms |
| ONNX fp32 Pi 4 | YOLO11n 4 threads | 95.0 | 95.38 | 0.4 | ms |
| ONNX fp32 Pi 4 | SSDLite 1 thread | 202.4 | 202.01 | -0.2 | ms |
| ONNX fp32 Pi 4 | SSDLite 4 threads | 94.2 | 94.68 | 0.5 | ms |
| ONNX fp32 Pi 4 | NanoDet-Plus-m 1 thread | 158.6 | 156.37 | -1.4 | ms |
| ONNX fp32 Pi 4 | NanoDet-Plus-m 4 threads | 66.1 | 65.84 | -0.4 | ms |
| ONNX fp32 Pi 4 | YOLOv8-pico 1 thread | 43.4 | 41.89 | -3.5 | ms |
| ONNX fp32 Pi 4 | YOLOv8-pico 4 threads | 20.4 | 20.01 | -1.9 | ms |
| ONNX fp32 Pi 4 | Det-S memory (pi_latency VmHWM, MiB; paper value from M7's method) | 58.1 | 64.62 | 11.2 ** | MiB |
| ONNX fp32 Pi 4 | Det-W memory (pi_latency VmHWM, MiB; paper value from M7's method) | 58.7 | 64.96 | 10.7 ** | MiB |
| ncnn fp32 | Det-S pi4 1 thread | 19.5 | 19.54 | 0.2 | ms |
| ncnn fp32 | Det-S pi4 4 threads | 11.3 | 11.33 | 0.2 | ms |
| ncnn fp32 | Det-S pi2 1 thread | 146.8 | 148.43 | 1.1 | ms |
| ncnn fp32 | Det-S pi2 4 threads | 53.7 | 54.04 | 0.6 | ms |
| ncnn int8 | Det-S pi4 1 thread | 11.9 | 11.93 | 0.2 | ms |
| ncnn int8 | Det-S pi4 4 threads | 5.8 | 5.88 | 1.3 | ms |
| ncnn int8 | Det-S pi2 1 thread | 91.4 | 90.69 | -0.8 | ms |
| ncnn int8 | Det-S pi2 4 threads | 34.1 | 34.34 | 0.7 | ms |
| ncnn fp32 | YOLOv8n pi4 1 thread | 157.4 | 158.44 | 0.7 | ms |
| ncnn fp32 | YOLOv8n pi4 4 threads | 92.0 | 93.57 | 1.7 | ms |
| ncnn fp32 | YOLOv8n pi2 1 thread | 1260.8 | 1264.79 | 0.3 | ms |
| ncnn fp32 | YOLOv8n pi2 4 threads | 439.3 | 449.7 | 2.4 | ms |
| ncnn int8 | YOLOv8n pi4 1 thread | 131.6 | 131.61 | 0.0 | ms |
| ncnn int8 | YOLOv8n pi4 4 threads | 68.2 | 69.17 | 1.4 | ms |
| ncnn int8 | YOLOv8n pi2 1 thread | 879.7 | 881.32 | 0.2 | ms |
| ncnn int8 | YOLOv8n pi2 4 threads | 321.9 | 320.44 | -0.5 | ms |
| ncnn fp32 | YOLO11n pi4 1 thread | 160.3 | 160.38 | 0.0 | ms |
| ncnn fp32 | YOLO11n pi4 4 threads | 85.3 | 86.34 | 1.2 | ms |
| ncnn fp32 | YOLO11n pi2 1 thread | 1299.6 | 1316.1 | 1.3 | ms |
| ncnn fp32 | YOLO11n pi2 4 threads | 448.9 | 453.06 | 0.9 | ms |
| ncnn int8 | YOLO11n pi4 1 thread | 137.8 | 137.95 | 0.1 | ms |
| ncnn int8 | YOLO11n pi4 4 threads | 70.0 | 70.23 | 0.3 | ms |
| ncnn int8 | YOLO11n pi2 1 thread | 988.2 | 997.18 | 0.9 | ms |
| ncnn int8 | YOLO11n pi2 4 threads | 352.4 | 354.43 | 0.6 | ms |
| ncnn fp32 | SSDLite pi4 1 thread | 140.3 | 140.76 | 0.3 | ms |
| ncnn fp32 | SSDLite pi4 4 threads | 93.1 | 96.09 | 3.2 | ms |
| ncnn fp32 | SSDLite pi2 1 thread | 1020.8 | 1011.05 | -1.0 | ms |
| ncnn fp32 | SSDLite pi2 4 threads | 426.7 | 436.24 | 2.2 | ms |
| ncnn int8 | SSDLite pi4 1 thread | 136.8 | 137.62 | 0.6 | ms |
| ncnn int8 | SSDLite pi4 4 threads | 76.7 | 77.67 | 1.3 | ms |
| ncnn int8 | SSDLite pi2 1 thread | 1050.6 | 1052.29 | 0.2 | ms |
| ncnn int8 | SSDLite pi2 4 threads | 391.2 | 386.22 | -1.3 | ms |
| ncnn fp32 | NanoDet-Plus-m pi4 1 thread | 122.8 | 122.2 | -0.5 | ms |
| ncnn fp32 | NanoDet-Plus-m pi4 4 threads | 74.2 | 74.43 | 0.3 | ms |
| ncnn fp32 | NanoDet-Plus-m pi2 1 thread | 873.9 | 878.67 | 0.5 | ms |
| ncnn fp32 | NanoDet-Plus-m pi2 4 threads | 372.2 | 371.02 | -0.3 | ms |
| ncnn int8 | NanoDet-Plus-m pi4 1 thread | 111.9 | 111.62 | -0.3 | ms |
| ncnn int8 | NanoDet-Plus-m pi4 4 threads | 62.7 | 65.23 | 4.0 | ms |
| ncnn int8 | NanoDet-Plus-m pi2 1 thread | 751.7 | 748.01 | -0.5 | ms |
| ncnn int8 | NanoDet-Plus-m pi2 4 threads | 318.2 | 318.09 | -0.0 | ms |
| ncnn fp32 | YOLOv8-pico pi4 1 thread | 29.1 | 29.41 | 1.1 | ms |
| ncnn fp32 | YOLOv8-pico pi4 4 threads | 20.1 | 20.3 | 1.0 | ms |
| ncnn fp32 | YOLOv8-pico pi2 1 thread | 204.1 | 204.57 | 0.2 | ms |
| ncnn fp32 | YOLOv8-pico pi2 4 threads | 106.1 | 107.41 | 1.2 | ms |
| ncnn int8 | YOLOv8-pico pi4 1 thread | 27.5 | 27.61 | 0.4 | ms |
| ncnn int8 | YOLOv8-pico pi4 4 threads | 19.7 | 20.07 | 1.9 | ms |
| ncnn int8 | YOLOv8-pico pi2 1 thread | 215.4 | 215.63 | 0.1 | ms |
| ncnn int8 | YOLOv8-pico pi2 4 threads | 131.2 | 127.76 | -2.6 | ms |
| standalone ncnn memory | Det-S Pi 4 int8 | 6.6 | 6.55 | -0.7 | MiB |
| standalone ncnn memory | Det-S Pi 4 fp32 | 14.4 | 14.35 | -0.3 | MiB |
| standalone ncnn memory | Det-S Pi 2 int8 | 8.3 | 8.31 | 0.1 | MiB |
| standalone ncnn memory | YOLOv8-pico Pi 4 int8 | 12.4 | 12.44 | 0.3 | MiB |
| standalone ncnn memory | YOLOv8-pico Pi 4 fp32 | 13.7 | 13.61 | -0.7 | MiB |
| standalone ncnn memory | YOLOv8-pico Pi 2 int8 | 13.8 | 13.85 | 0.4 | MiB |
| standalone ncnn memory | NanoDet-Plus-m Pi 4 int8 | 17.8 | 17.8 | -0.0 | MiB |
| standalone ncnn memory | NanoDet-Plus-m Pi 4 fp32 | 21.2 | 20.96 | -1.1 | MiB |
| standalone ncnn memory | NanoDet-Plus-m Pi 2 int8 | 19.1 | 19.12 | 0.1 | MiB |
| standalone ncnn memory | YOLOv8n Pi 4 int8 | 35.5 | 34.37 | -3.2 | MiB |
| standalone ncnn memory | YOLOv8n Pi 4 fp32 | 75.4 | 71.95 | -4.6 | MiB |
| standalone ncnn memory | YOLOv8n Pi 2 int8 | 35.6 | 35.67 | 0.2 | MiB |
| standalone ncnn memory | SSDLite Pi 4 int8 | 26.3 | 26.27 | -0.1 | MiB |
| standalone ncnn memory | SSDLite Pi 4 fp32 | 40.2 | 40.05 | -0.4 | MiB |
| standalone ncnn memory | SSDLite Pi 2 int8 | 27.6 | 27.61 | 0.0 | MiB |
| standalone ncnn memory | YOLO11n Pi 4 int8 | 28.1 | 26.67 | -5.1 ** | MiB |
| standalone ncnn memory | YOLO11n Pi 4 fp32 | 53.5 | 48.68 | -9.0 ** | MiB |
| standalone ncnn memory | YOLO11n Pi 2 int8 | 27.9 | 27.95 | 0.2 | MiB |
| ncnn from Python memory | Pi 4 int8, smallest | 40.9 | 40.82 | -0.2 | MiB |
| ncnn from Python memory | Pi 4 int8, largest | 68.7 | 68.6 | -0.1 | MiB |
| end to end Pi 4 | Det-S from the fan image | 21.9 | 22.01 | 0.5 | ms |
| 30-min stream pi4 | processed | 15.0 | 15.0 | 0.0 | frames/s |
| 30-min stream pi4 | dropped | 0.03 | 0.01 | -66.7 ** | % |
| 30-min stream pi4 | latency median | 29.9 | 22.32 | -25.4 ** | ms |
| 30-min stream pi4 | latency p95 | 31.9 | 23.66 | -25.8 ** | ms |
| 30-min stream pi4 | latency p99 | 47.3 | 39.21 | -17.1 ** | ms |
| 30-min stream pi4 | processing per frame | 21.8 | 21.79 | -0.0 | ms |
| 30-min stream pi4 | max temperature | 56.9 | 57.4 | 0.9 | C |
| 30-min stream pi2 | processed | 14.97 | 14.82 | -1.0 | frames/s |
| 30-min stream pi2 | dropped | 0.23 | 1.21 | 426.1 ** | % |
| 30-min stream pi2 | latency median | 144.6 | 144.62 | 0.0 | ms |
| 30-min stream pi2 | latency p95 | 149.0 | 161.22 | 8.2 ** | ms |
| 30-min stream pi2 | latency p99 | 160.1 | 209.68 | 31.0 ** | ms |
| 30-min stream pi2 | processing per frame | 135.0 | 136.33 | 1.0 | ms |
| 30-min stream pi2 | max temperature | 50.3 | 51.9 | 3.2 | C |
| 1-min stream pi4 | 1 worker 15 fps, median latency | 22.6 | 22.57 | -0.1 |  |
| 1-min stream pi4 | 1 worker 30 fps, median latency | 22.3 | 22.45 | 0.7 |  |
| 1-min stream pi4 | 1 worker offered 60, processed | 46 | 45.42 | -1.3 |  |
| 1-min stream pi4 | 2 workers offered 60, processed | 59.5 | 60.0 | 0.8 |  |
| 1-min stream pi4 | 4 workers offered 120, processed | 119.9 | 119.9 | 0.0 |  |
| 1-min stream pi2 | 1 worker offered 15, processed | 7.4 | 7.4 | 0.0 |  |
| 1-min stream pi2 | 2 workers offered 15, processed | 14.8 | 14.42 | -2.6 |  |
| 1-min stream pi2 | 3 workers 15 fps, median latency | 143 | 141.93 | -0.7 |  |
