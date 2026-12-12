# CUDA fine-tuning prototype
Stockfish runs offline for labels. The CUDA program updates the engine’s
existing 32-input, 16-neuron evaluator using Huber loss and Adam, and only
looks at the development set to select a checkpoint. The held-out scoring
and Rust play use the CPU. No GPU dependency is introduced into the engine.

Input CSV uses White-oriented signed features, except phase (shared by both
colours). Columns: teacher cp, base eval cp, sample weight, 32 normalized
features. The warm-start text is row-major 32 weights + bias + output weight
for each of the 16 neurons. The selected model is exported in the normal
Rust JSON format. Build with nvcc (CUDA 13 on Kieran-pc) and disable FMA if
matching the Rust evaluator's rounding is important:

```powershell
nvcc -O3 --fmad=false -arch=sm_89 train_value.cu -o train_value.exe
.\train_value.exe train.csv development.csv prior.txt candidate.json 36 4080
```
