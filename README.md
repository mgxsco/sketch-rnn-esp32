# Sketch-RNN for ESP32

Minimal Sketch-RNN decoder implementation for generating line drawings on ESP32.

**Target Hardware:** [TTGO T-Display](https://github.com/Xinyuan-LilyGO/TTGO-T-Display) (ESP32 + ST7789 240x135 display)

## Architecture

```
Input (5): [dx, dy, pen_down, pen_up, pen_end]
    ↓
LSTM Cell (128 hidden)
    ↓
MDN Output Layer → [mixture params for dx,dy] + [pen state logits]
    ↓
Sample next stroke
    ↓
Loop until pen_end
```

**Parameters:** ~85K (~170KB float16, ~85KB int8)

## Project Structure

```
sketch-rnn-esp32/
├── python/
│   ├── train_tiny_sketch_rnn.py   # Training script
│   ├── export_weights.py          # Export weights to C
│   ├── visualize.py               # Visualization tools
│   ├── validate_c_impl.py         # Generate test vectors
│   └── requirements.txt
├── esp32/
│   ├── CMakeLists.txt             # ESP-IDF project
│   ├── main/
│   │   └── main.c                 # TTGO T-Display demo
│   └── components/
│       ├── sketch_rnn/
│       │   ├── sketch_rnn.h       # API header
│       │   ├── sketch_rnn.c       # LSTM + MDN implementation
│       │   └── sketch_rnn_weights.h  # (generated)
│       └── display/
│           ├── st7789.h           # ST7789 driver header
│           └── st7789.c           # Display driver
└── test/
    ├── test_sketch_rnn.c          # Desktop test harness
    └── Makefile
```

## Quick Start

### 1. Train a Model

```bash
cd python
pip install -r requirements.txt

# Train on "cat" category
python train_tiny_sketch_rnn.py --category cat --epochs 50

# Or with smaller model for tighter memory
python train_tiny_sketch_rnn.py --category cat --hidden 64 --mixtures 10 --epochs 50
```

### 2. Export Weights

```bash
# Export as float16 (recommended)
python export_weights.py \
    --model models/cat_model.pt \
    --output ../esp32/components/sketch_rnn \
    --quantize float16

# Or int8 for smaller size
python export_weights.py \
    --model models/cat_model.pt \
    --output ../esp32/components/sketch_rnn \
    --quantize int8
```

### 3. Test on Desktop

```bash
cd test
make test
# Creates test_output.svg

# Generate multiple samples
make samples
```

### 4. Build for TTGO T-Display

```bash
cd esp32
idf.py set-target esp32
idf.py build
idf.py flash monitor
```

**Controls:**
- **Button 1 (GPIO 35):** Generate new drawing
- **Button 2 (GPIO 0):** Cycle temperature (0.2 → 0.4 → 0.6 → 0.8 → 1.0)

**Display:** 240x135 ST7789 TFT, white lines on black background

## API Usage

```c
#include "sketch_rnn.h"

// Initialize
sketch_model_t model;
sketch_model_init_embedded(&model);

// Create context
sketch_context_t ctx;
sketch_context_init(&ctx, &model, 0.4f, seed);

// Generate drawing
sketch_stroke_t strokes[200];
int num_strokes = sketch_generate_drawing(&ctx, strokes, 200);

// Convert to points for rendering
float points[400];
int num_points = sketch_strokes_to_points(strokes, num_strokes,
                                          model.scale, points, 200);
```

## Visualization

```bash
# Generate samples from trained model
python visualize.py --model models/cat_model.pt --num 10 --output drawings/

# Visualize JSON output from C test
python visualize.py --json ../test/test_output.json
```

## Memory Usage

| Component | float32 | float16 | int8 |
|-----------|---------|---------|------|
| LSTM weights | 276KB | 138KB | 69KB |
| MDN weights | 64KB | 32KB | 16KB |
| Runtime buffers | ~2KB | ~2KB | ~2KB |
| **Total** | ~342KB | ~172KB | ~87KB |

## Configuration Options

Edit model size in `train_tiny_sketch_rnn.py`:

| Setting | Small | Medium | Large |
|---------|-------|--------|-------|
| hidden_size | 64 | 128 | 256 |
| num_mixtures | 10 | 20 | 30 |
| Parameters | ~27K | ~85K | ~300K |
| Size (float16) | ~54KB | ~170KB | ~600KB |

## QuickDraw Categories

Some good categories for ESP32 demos:
- `cat`, `dog`, `bird`, `fish`
- `flower`, `tree`, `sun`, `moon`
- `face`, `hand`, `eye`
- `house`, `car`, `bicycle`
- `star`, `heart`, `circle`

Full list: https://quickdraw.withgoogle.com/data

## Troubleshooting

**Model too large?**
- Reduce `--hidden` to 64
- Reduce `--mixtures` to 10
- Use int8 quantization

**Poor quality drawings?**
- Train longer (more epochs)
- Try different temperature (0.2-0.6)
- Use larger model if memory allows

**ESP32 crashes?**
- Check heap with `heap_caps_get_free_size(MALLOC_CAP_DEFAULT)`
- Reduce max_strokes
- Use static allocation instead of malloc

## License

MIT
