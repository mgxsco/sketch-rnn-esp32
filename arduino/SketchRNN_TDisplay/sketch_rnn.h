/**
 * Sketch-RNN Minimal Decoder for ESP32
 *
 * Unconditional stroke generation using LSTM + MDN
 * Architecture: LSTM(128) + GMM(20 mixtures)
 *
 * Memory usage:
 *   - Weights: ~170KB (float16) or ~85KB (int8)
 *   - Runtime: ~2KB (hidden states + buffers)
 */

#ifndef SKETCH_RNN_H
#define SKETCH_RNN_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Configuration (can be overridden by sketch_rnn_weights.h)
#ifndef SKETCH_RNN_HIDDEN_SIZE
#define SKETCH_RNN_HIDDEN_SIZE 128
#endif

#ifndef SKETCH_RNN_INPUT_SIZE
#define SKETCH_RNN_INPUT_SIZE 5
#endif

#ifndef SKETCH_RNN_NUM_MIXTURES
#define SKETCH_RNN_NUM_MIXTURES 20
#endif

#define SKETCH_RNN_MDN_OUTPUT_SIZE (SKETCH_RNN_NUM_MIXTURES * 6 + 3)

// Stroke representation
typedef struct {
    float dx;           // Delta x (normalized)
    float dy;           // Delta y (normalized)
    uint8_t pen_state;  // 0=down, 1=up, 2=end
} sketch_stroke_t;

// LSTM state
typedef struct {
    float h[SKETCH_RNN_HIDDEN_SIZE];  // Hidden state
    float c[SKETCH_RNN_HIDDEN_SIZE];  // Cell state
} sketch_lstm_state_t;

// MDN output parameters
typedef struct {
    float pi[SKETCH_RNN_NUM_MIXTURES];      // Mixture weights (softmax applied)
    float mu_x[SKETCH_RNN_NUM_MIXTURES];    // X means
    float mu_y[SKETCH_RNN_NUM_MIXTURES];    // Y means
    float sigma_x[SKETCH_RNN_NUM_MIXTURES]; // X std devs
    float sigma_y[SKETCH_RNN_NUM_MIXTURES]; // Y std devs
    float rho[SKETCH_RNN_NUM_MIXTURES];     // Correlations
    float pen_logits[3];                     // Pen state logits
} sketch_mdn_output_t;

// Model weights (loaded from file or embedded)
typedef struct {
    const void *lstm_weight_ih;  // [input_size, 4*hidden_size]
    const void *lstm_weight_hh;  // [hidden_size, 4*hidden_size]
    const void *lstm_bias;       // [4*hidden_size]
    const void *mdn_weight;      // [hidden_size, mdn_output_size]
    const void *mdn_bias;        // [mdn_output_size]
    float scale;                 // Normalization scale factor
    float weight_scale;          // For int8 quantization (1.0 for float)
    bool is_float16;             // Weight format flag
    bool is_int8;                // Weight format flag
} sketch_model_t;

// Generation context
typedef struct {
    sketch_model_t *model;
    sketch_lstm_state_t state;
    float input[SKETCH_RNN_INPUT_SIZE];
    float temperature;
    uint32_t rng_state;          // PRNG state
    int stroke_count;
    bool finished;
} sketch_context_t;

/**
 * Initialize the model with embedded weights.
 * Call once at startup.
 *
 * @param model Pointer to model struct to initialize
 * @return 0 on success, -1 on error
 */
int sketch_model_init_embedded(sketch_model_t *model);

/**
 * Initialize the model from binary file.
 *
 * @param model Pointer to model struct to initialize
 * @param path Path to weights binary file
 * @return 0 on success, -1 on error
 */
int sketch_model_init_from_file(sketch_model_t *model, const char *path);

/**
 * Free model resources.
 *
 * @param model Pointer to model struct
 */
void sketch_model_free(sketch_model_t *model);

/**
 * Initialize generation context.
 *
 * @param ctx Pointer to context to initialize
 * @param model Pointer to initialized model
 * @param temperature Sampling temperature (0.1-1.0, lower = more deterministic)
 * @param seed Random seed (0 for time-based)
 */
void sketch_context_init(sketch_context_t *ctx, sketch_model_t *model,
                         float temperature, uint32_t seed);

/**
 * Reset context for new drawing.
 *
 * @param ctx Pointer to context
 */
void sketch_context_reset(sketch_context_t *ctx);

/**
 * Generate next stroke.
 *
 * @param ctx Pointer to context
 * @param stroke Output stroke
 * @return true if more strokes available, false if drawing complete
 */
bool sketch_generate_stroke(sketch_context_t *ctx, sketch_stroke_t *stroke);

/**
 * Generate complete drawing.
 *
 * @param ctx Pointer to context
 * @param strokes Output stroke array
 * @param max_strokes Maximum strokes to generate
 * @return Number of strokes generated
 */
int sketch_generate_drawing(sketch_context_t *ctx, sketch_stroke_t *strokes,
                           int max_strokes);

/**
 * Convert stroke sequence to absolute coordinates.
 *
 * @param strokes Input stroke array (delta format)
 * @param num_strokes Number of strokes
 * @param scale Model scale factor
 * @param points Output points array [x0, y0, x1, y1, ...]
 * @param max_points Maximum points
 * @return Number of points written
 */
int sketch_strokes_to_points(const sketch_stroke_t *strokes, int num_strokes,
                             float scale, float *points, int max_points);

// Low-level functions (for testing)

/**
 * Run single LSTM step.
 */
void sketch_lstm_step(sketch_model_t *model, const float *input,
                      sketch_lstm_state_t *state);

/**
 * Compute MDN output from hidden state.
 */
void sketch_mdn_forward(sketch_model_t *model, const float *hidden,
                        sketch_mdn_output_t *output);

/**
 * Sample from MDN output.
 */
void sketch_mdn_sample(sketch_mdn_output_t *output, float temperature,
                       uint32_t *rng_state, sketch_stroke_t *stroke);

#ifdef __cplusplus
}
#endif

#endif // SKETCH_RNN_H
