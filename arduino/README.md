# Sketch-RNN Arduino Setup for TTGO T-Display

## Prerequisites

1. **Arduino IDE 2.x** or **1.8.x**
2. **ESP32 Board Support**
   - In Arduino IDE: File → Preferences → Additional Board Manager URLs
   - Add: `https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json`
   - Tools → Board → Boards Manager → Search "esp32" → Install

3. **TFT_eSPI Library**
   - Sketch → Include Library → Manage Libraries
   - Search "TFT_eSPI" by Bodmer → Install

## Configure TFT_eSPI for T-Display

**Option A: Edit library config**
1. Find TFT_eSPI library folder:
   - macOS: `~/Documents/Arduino/libraries/TFT_eSPI/`
   - Windows: `Documents\Arduino\libraries\TFT_eSPI\`
2. Edit `User_Setup_Select.h`:
   - Comment out the default: `// #include <User_Setup.h>`
   - Uncomment: `#include <User_Setups/Setup25_TTGO_T_Display.h>`

**Option B: Copy our config**
1. Copy `User_Setup.h` from this folder to `TFT_eSPI/`
2. In `User_Setup_Select.h`, make sure only `#include <User_Setup.h>` is active

## Upload

1. Open `SketchRNN_TDisplay.ino` in Arduino IDE
2. Select board: Tools → Board → ESP32 Arduino → **ESP32 Dev Module**
3. Select port: Tools → Port → (your USB port)
4. Settings:
   - Flash Size: 4MB
   - Partition Scheme: Default 4MB
   - Upload Speed: 921600
5. Click Upload

## Controls

- **Button 1 (top)**: Generate new drawing
- **Button 2 (bottom)**: Cycle temperature (0.2 → 0.4 → 0.6 → 0.8 → 1.0)

## Troubleshooting

**Upload fails?**
- Hold GPIO 0 button while clicking upload
- Try lower upload speed (115200)

**Display blank?**
- Check TFT_eSPI configuration
- Verify you selected correct board

**Model load failed?**
- Make sure `sketch_rnn_weights.h` is in the project folder
- If missing, run: `python export_weights.py --model models/cat_model.pt --output ../arduino/SketchRNN_TDisplay --quantize float16`

## Files

```
SketchRNN_TDisplay/
├── SketchRNN_TDisplay.ino  # Main Arduino sketch
├── sketch_rnn.h            # Model API
├── sketch_rnn.cpp          # LSTM + MDN implementation
├── sketch_rnn_weights.h    # Trained weights (169KB)
└── User_Setup.h            # TFT_eSPI config for T-Display
```
