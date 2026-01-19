/**
 * Sketch-RNN Test (No Display)
 *
 * Tests model loading and generation without TFT
 * Upload this first to verify model works
 */

#include "sketch_rnn.h"

#define MAX_STROKES 100

sketch_model_t model;
sketch_context_t sketchCtx;
sketch_stroke_t strokes[MAX_STROKES];

void setup() {
  Serial.begin(115200);
  delay(2000);

  Serial.println();
  Serial.println("=== Sketch-RNN Test (No Display) ===");
  Serial.printf("Free heap: %d bytes\n", ESP.getFreeHeap());

  // Initialize model
  Serial.println("Loading model...");
  unsigned long startLoad = millis();

  if (sketch_model_init_embedded(&model) != 0) {
    Serial.println("ERROR: Failed to load model!");
    while(1) delay(1000);
  }

  Serial.printf("Model loaded in %lu ms\n", millis() - startLoad);
  Serial.printf("Scale: %.2f\n", model.scale);
  Serial.printf("Free heap after load: %d bytes\n", ESP.getFreeHeap());

  // Generate a drawing
  Serial.println("\nGenerating drawing...");
  uint32_t seed = esp_random();

  sketch_context_init(&sketchCtx, &model, 0.4f, seed);

  unsigned long startGen = millis();
  int numStrokes = sketch_generate_drawing(&sketchCtx, strokes, MAX_STROKES);
  unsigned long genTime = millis() - startGen;

  Serial.printf("Generated %d strokes in %lu ms\n", numStrokes, genTime);
  Serial.printf("Free heap after gen: %d bytes\n", ESP.getFreeHeap());

  // Print first few strokes
  Serial.println("\nFirst 10 strokes:");
  for (int i = 0; i < min(10, numStrokes); i++) {
    Serial.printf("  [%d] dx=%.2f dy=%.2f pen=%d\n",
                  i, strokes[i].dx, strokes[i].dy, strokes[i].pen_state);
  }

  Serial.println("\n=== TEST PASSED ===");
}

void loop() {
  // Generate new drawing every 5 seconds
  delay(5000);

  Serial.println("\nGenerating new drawing...");
  uint32_t seed = esp_random();
  sketch_context_init(&sketchCtx, &model, 0.4f, seed);

  unsigned long startGen = millis();
  int numStrokes = sketch_generate_drawing(&sketchCtx, strokes, MAX_STROKES);
  Serial.printf("Generated %d strokes in %lu ms\n", numStrokes, millis() - startGen);
}
