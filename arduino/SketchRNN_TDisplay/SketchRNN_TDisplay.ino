/**
 * Sketch-RNN for TTGO T-Display (Arduino)
 *
 * Generates cat drawings using a neural network
 *
 * Button 1 (GPIO 35): Generate new drawing
 * Button 2 (GPIO 0):  Change temperature
 *
 * Required: TFT_eSPI library (configure for T-Display)
 */

#include <TFT_eSPI.h>
#include "sketch_rnn.h"

// Display
TFT_eSPI tft = TFT_eSPI();

// Buttons
#define BTN_NEW     35
#define BTN_TEMP    0

// Drawing config
#define MAX_STROKES 150  // Reduced to save memory
#define DRAW_COLOR  TFT_WHITE
#define BG_COLOR    TFT_BLACK

// Temperature presets
const float temperatures[] = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f};
int tempIndex = 1;  // Start at 0.4

// Model
sketch_model_t model;
sketch_context_t sketchCtx;
sketch_stroke_t strokes[MAX_STROKES];

// Button debounce
unsigned long lastButtonPress = 0;
#define DEBOUNCE_MS 200

void setup() {
  Serial.begin(115200);
  delay(2000);  // Give serial time to connect
  Serial.println();
  Serial.println("=== Sketch-RNN for TTGO T-Display ===");
  Serial.println("Starting setup...");
  Serial.flush();

  // Initialize display
  Serial.println("Calling tft.init()...");
  Serial.flush();
  delay(100);
  tft.init();
  Serial.println("tft.init() done");
  Serial.flush();

  Serial.println("Setting rotation...");
  tft.setRotation(1);  // Landscape
  Serial.println("Filling screen...");
  tft.fillScreen(BG_COLOR);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);
  tft.drawString("Loading model...", 10, 60, 2);
  Serial.println("Display initialized.");
  yield();

  // Initialize buttons
  Serial.println("Initializing buttons...");
  pinMode(BTN_NEW, INPUT_PULLUP);
  pinMode(BTN_TEMP, INPUT_PULLUP);
  Serial.println("Buttons initialized.");
  yield();

  // Initialize model
  Serial.println("Loading model weights...");
  if (sketch_model_init_embedded(&model) != 0) {
    Serial.println("ERROR: Failed to load model!");
    tft.fillScreen(TFT_RED);
    tft.drawString("Model load failed!", 10, 60, 2);
    while(1) delay(1000);
  }

  Serial.printf("Model loaded (scale=%.2f)\n", model.scale);
  Serial.printf("Hidden=%d, Mixtures=%d\n", SKETCH_RNN_HIDDEN_SIZE, SKETCH_RNN_NUM_MIXTURES);
  yield();

  // Generate first drawing
  Serial.println("Generating first drawing...");
  generateAndDisplay();
  Serial.println("Setup complete!");
}

void loop() {
  // Check buttons
  if (digitalRead(BTN_NEW) == LOW) {
    if (millis() - lastButtonPress > DEBOUNCE_MS) {
      lastButtonPress = millis();
      generateAndDisplay();
    }
  }

  if (digitalRead(BTN_TEMP) == LOW) {
    if (millis() - lastButtonPress > DEBOUNCE_MS) {
      lastButtonPress = millis();
      tempIndex = (tempIndex + 1) % 5;
      Serial.printf("Temperature: %.1f\n", temperatures[tempIndex]);
      generateAndDisplay();
    }
  }

  delay(10);
}

void generateAndDisplay() {
  uint32_t seed = esp_random();
  float temp = temperatures[tempIndex];

  Serial.printf("Generating (seed=%lu, temp=%.1f)...\n", seed, temp);
  yield();

  // Show generating message
  tft.fillScreen(BG_COLOR);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);
  tft.drawString("Generating...", 10, 60, 2);
  yield();

  // Generate
  Serial.println("Initializing context...");
  sketch_context_init(&sketchCtx, &model, temp, seed);
  yield();

  Serial.println("Starting stroke generation...");
  unsigned long startTime = millis();
  int numStrokes = sketch_generate_drawing(&sketchCtx, strokes, MAX_STROKES);
  unsigned long genTime = millis() - startTime;

  Serial.printf("Generated %d strokes in %lu ms\n", numStrokes, genTime);
  yield();

  // Render
  Serial.println("Rendering...");
  renderDrawing(strokes, numStrokes, model.scale);
  Serial.println("Render complete.");
}

void renderDrawing(sketch_stroke_t* strokes, int numStrokes, float scale) {
  tft.fillScreen(BG_COLOR);

  if (numStrokes == 0) return;

  // Find bounding box
  float x = 0, y = 0;
  float minX = 0, maxX = 0, minY = 0, maxY = 0;

  for (int i = 0; i < numStrokes; i++) {
    x += strokes[i].dx * scale;
    y += strokes[i].dy * scale;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (i % 50 == 0) yield();
  }

  // Calculate scaling to fit display
  float drawWidth = maxX - minX;
  float drawHeight = maxY - minY;

  if (drawWidth < 1) drawWidth = 1;
  if (drawHeight < 1) drawHeight = 1;

  float scaleX = (tft.width() - 20) / drawWidth;
  float scaleY = (tft.height() - 20) / drawHeight;
  float displayScale = min(scaleX, scaleY);

  // Center offset
  float centerX = tft.width() / 2 - (minX + maxX) / 2 * displayScale;
  float centerY = tft.height() / 2 - (minY + maxY) / 2 * displayScale;

  // Draw lines
  x = 0;
  y = 0;
  bool penDown = true;
  int prevX = (int)centerX;
  int prevY = (int)centerY;

  for (int i = 0; i < numStrokes; i++) {
    x += strokes[i].dx * scale;
    y += strokes[i].dy * scale;

    int currX = (int)(x * displayScale + centerX);
    int currY = (int)(y * displayScale + centerY);

    if (penDown) {
      tft.drawLine(prevX, prevY, currX, currY, DRAW_COLOR);
    }

    prevX = currX;
    prevY = currY;

    if (strokes[i].pen_state == 0) {
      penDown = true;
    } else if (strokes[i].pen_state == 1) {
      penDown = false;
    } else {
      break;  // pen_end
    }

    if (i % 50 == 0) yield();
  }

  // Show temperature
  tft.setTextColor(TFT_DARKGREY, TFT_BLACK);
  tft.drawString("T=" + String(temperatures[tempIndex], 1), 5, 5, 1);
}
