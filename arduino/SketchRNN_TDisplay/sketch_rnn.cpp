/**
 * Sketch-RNN Minimal Decoder Implementation
 */

#include "sketch_rnn.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

// Arduino yield for watchdog
#ifdef ARDUINO
#include <Arduino.h>
#define SKETCH_YIELD() yield()
#else
#define SKETCH_YIELD() ((void)0)
#endif

// Include embedded weights if available
#if __has_include("sketch_rnn_weights.h")
#include "sketch_rnn_weights.h"
#define HAS_EMBEDDED_WEIGHTS 1
#else
#define HAS_EMBEDDED_WEIGHTS 0
#endif

// Math helpers
static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float fast_tanh(float x) {
    // Fast approximation, can use tanhf() for accuracy
    if (x < -3.0f) return -1.0f;
    if (x > 3.0f) return 1.0f;
    float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

// PRNG (xorshift32)
static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

// Random float [0, 1)
static inline float random_uniform(uint32_t *state) {
    return (float)(xorshift32(state) & 0x7FFFFFFF) / (float)0x80000000;
}

// Random normal (Box-Muller, cached)
static float random_normal(uint32_t *state) {
    static float spare;
    static bool has_spare = false;

    if (has_spare) {
        has_spare = false;
        return spare;
    }

    float u, v, s;
    do {
        u = 2.0f * random_uniform(state) - 1.0f;
        v = 2.0f * random_uniform(state) - 1.0f;
        s = u * u + v * v;
    } while (s >= 1.0f || s == 0.0f);

    s = sqrtf(-2.0f * logf(s) / s);
    spare = v * s;
    has_spare = true;
    return u * s;
}

// Weight access helpers
static inline float get_weight_f16(const uint16_t *weights, int idx) {
    // Convert float16 bits to float32
    uint16_t h = weights[idx];

    // Extract components
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;

    union { uint32_t u; float f; } result;

    if (exp == 0) {
        // Zero or subnormal - treat as zero (subnormals rare in NN weights)
        result.u = sign << 31;
    } else if (exp == 31) {
        // Inf or NaN
        result.u = (sign << 31) | (0xFF << 23) | (mant << 13);
    } else {
        // Normal number: adjust exponent bias from 15 to 127
        result.u = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    return result.f;
}

static inline float get_weight(const sketch_model_t *model, const void *weights,
                               int idx) {
    if (model->is_float16) {
        return get_weight_f16((const uint16_t*)weights, idx);
    } else if (model->is_int8) {
        return ((const int8_t*)weights)[idx] * model->weight_scale;
    } else {
        return ((const float*)weights)[idx];
    }
}

// Matrix-vector multiply: y = W * x + b
static void matvec(const sketch_model_t *model, const void *W, const void *bias,
                   const float *x, float *y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float sum = bias ? get_weight(model, bias, i) : 0.0f;
        for (int j = 0; j < cols; j++) {
            sum += get_weight(model, W, j * rows + i) * x[j];
        }
        y[i] = sum;
    }
}

// Softmax with temperature
static void softmax_temp(float *x, int n, float temperature) {
    float max_val = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf((x[i] - max_val) / temperature);
        sum += x[i];
    }

    for (int i = 0; i < n; i++) {
        x[i] /= sum;
    }
}

// Sample from categorical distribution
static int sample_categorical(const float *probs, int n, uint32_t *state) {
    float r = random_uniform(state);
    float cumsum = 0.0f;

    for (int i = 0; i < n - 1; i++) {
        cumsum += probs[i];
        if (r < cumsum) return i;
    }
    return n - 1;
}

// ============================================================================
// Public API
// ============================================================================

int sketch_model_init_embedded(sketch_model_t *model) {
#if HAS_EMBEDDED_WEIGHTS
    model->lstm_weight_ih = lstm_weight_ih;
    model->lstm_weight_hh = lstm_weight_hh;
    model->lstm_bias = lstm_bias;
    model->mdn_weight = mdn_weight;
    model->mdn_bias = mdn_bias;
    model->scale = SKETCH_RNN_SCALE;

    model->weight_scale = 1.0f;
    model->is_int8 = false;
    model->is_float16 = false;

    #ifdef SKETCH_RNN_INT8
    model->weight_scale = SKETCH_RNN_WEIGHT_SCALE;
    model->is_int8 = true;
    #elif defined(SKETCH_RNN_FLOAT16)
    model->is_float16 = true;
    #endif
    // SKETCH_RNN_FLOAT32 uses defaults (is_int8=false, is_float16=false)

    return 0;
#else
    return -1;  // No embedded weights
#endif
}

int sketch_model_init_from_file(sketch_model_t *model, const char *path) {
    // TODO: Implement file loading for ESP32 filesystem
    // For now, return error - use embedded weights instead
    (void)path;
    (void)model;
    return -1;
}

void sketch_model_free(sketch_model_t *model) {
    // Embedded weights don't need freeing
    // If loaded from file, free here
    memset(model, 0, sizeof(*model));
}

void sketch_context_init(sketch_context_t *ctx, sketch_model_t *model,
                         float temperature, uint32_t seed) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->model = model;
    ctx->temperature = (temperature > 0.0f) ? temperature : 0.4f;
    ctx->rng_state = (seed != 0) ? seed : 12345;

    // Initialize with start token (pen down)
    ctx->input[0] = 0.0f;  // dx
    ctx->input[1] = 0.0f;  // dy
    ctx->input[2] = 1.0f;  // pen_down
    ctx->input[3] = 0.0f;  // pen_up
    ctx->input[4] = 0.0f;  // pen_end
}

void sketch_context_reset(sketch_context_t *ctx) {
    memset(&ctx->state, 0, sizeof(ctx->state));
    ctx->input[0] = 0.0f;
    ctx->input[1] = 0.0f;
    ctx->input[2] = 1.0f;
    ctx->input[3] = 0.0f;
    ctx->input[4] = 0.0f;
    ctx->stroke_count = 0;
    ctx->finished = false;
}

void sketch_lstm_step(sketch_model_t *model, const float *input,
                      sketch_lstm_state_t *state) {
    const int H = SKETCH_RNN_HIDDEN_SIZE;
    const int I = SKETCH_RNN_INPUT_SIZE;

    // Temporary buffers for gates
    float gates[4 * SKETCH_RNN_HIDDEN_SIZE];

    // Compute gates: gates = W_ih * input + W_hh * h + bias
    // Input contribution
    matvec(model, model->lstm_weight_ih, model->lstm_bias, input, gates, 4 * H, I);

    // Hidden contribution (add to gates)
    float hh_contrib[4 * SKETCH_RNN_HIDDEN_SIZE];
    matvec(model, model->lstm_weight_hh, NULL, state->h, hh_contrib, 4 * H, H);

    for (int i = 0; i < 4 * H; i++) {
        gates[i] += hh_contrib[i];
    }

    // Split into i, f, g, o gates
    float *i_gate = gates;
    float *f_gate = gates + H;
    float *g_gate = gates + 2 * H;
    float *o_gate = gates + 3 * H;

    // Apply activations and update state
    for (int j = 0; j < H; j++) {
        float i_val = sigmoid(i_gate[j]);
        float f_val = sigmoid(f_gate[j]);
        float g_val = fast_tanh(g_gate[j]);
        float o_val = sigmoid(o_gate[j]);

        state->c[j] = f_val * state->c[j] + i_val * g_val;
        state->h[j] = o_val * fast_tanh(state->c[j]);
    }
}

void sketch_mdn_forward(sketch_model_t *model, const float *hidden,
                        sketch_mdn_output_t *output) {
    const int H = SKETCH_RNN_HIDDEN_SIZE;
    const int M = SKETCH_RNN_NUM_MIXTURES;
    const int OUT = SKETCH_RNN_MDN_OUTPUT_SIZE;

    // Compute raw output: out = W * h + b
    float raw[SKETCH_RNN_MDN_OUTPUT_SIZE];
    matvec(model, model->mdn_weight, model->mdn_bias, hidden, raw, OUT, H);

    // Parse and apply activations
    int idx = 0;

    // Mixture weights (softmax applied later during sampling)
    for (int i = 0; i < M; i++) {
        output->pi[i] = raw[idx++];
    }

    // Means (no activation)
    for (int i = 0; i < M; i++) {
        output->mu_x[i] = raw[idx++];
    }
    for (int i = 0; i < M; i++) {
        output->mu_y[i] = raw[idx++];
    }

    // Std devs (exp activation)
    for (int i = 0; i < M; i++) {
        output->sigma_x[i] = expf(raw[idx++]);
    }
    for (int i = 0; i < M; i++) {
        output->sigma_y[i] = expf(raw[idx++]);
    }

    // Correlations (tanh activation)
    for (int i = 0; i < M; i++) {
        output->rho[i] = fast_tanh(raw[idx++]);
    }

    // Pen logits (softmax applied later)
    for (int i = 0; i < 3; i++) {
        output->pen_logits[i] = raw[idx++];
    }
}

void sketch_mdn_sample(sketch_mdn_output_t *output, float temperature,
                       uint32_t *rng_state, sketch_stroke_t *stroke) {
    const int M = SKETCH_RNN_NUM_MIXTURES;

    // Apply softmax with temperature to mixture weights
    float pi_temp[SKETCH_RNN_NUM_MIXTURES];
    memcpy(pi_temp, output->pi, M * sizeof(float));
    softmax_temp(pi_temp, M, temperature);

    // Sample mixture component
    int k = sample_categorical(pi_temp, M, rng_state);

    // Get mixture parameters
    float mu_x = output->mu_x[k];
    float mu_y = output->mu_y[k];
    float sigma_x = output->sigma_x[k] * sqrtf(temperature);
    float sigma_y = output->sigma_y[k] * sqrtf(temperature);
    float rho = output->rho[k];

    // Sample from bivariate normal
    float z1 = random_normal(rng_state);
    float z2 = random_normal(rng_state);

    stroke->dx = mu_x + sigma_x * z1;
    stroke->dy = mu_y + sigma_y * (rho * z1 + sqrtf(1.0f - rho * rho) * z2);

    // Sample pen state
    float pen_temp[3];
    memcpy(pen_temp, output->pen_logits, 3 * sizeof(float));
    softmax_temp(pen_temp, 3, temperature);
    stroke->pen_state = sample_categorical(pen_temp, 3, rng_state);
}

bool sketch_generate_stroke(sketch_context_t *ctx, sketch_stroke_t *stroke) {
    if (ctx->finished) {
        return false;
    }

    // Run LSTM step
    sketch_lstm_step(ctx->model, ctx->input, &ctx->state);

    // Get MDN output
    sketch_mdn_output_t mdn;
    sketch_mdn_forward(ctx->model, ctx->state.h, &mdn);

    // Sample next stroke
    sketch_mdn_sample(&mdn, ctx->temperature, &ctx->rng_state, stroke);

    ctx->stroke_count++;

    // Check for end
    if (stroke->pen_state == 2) {
        ctx->finished = true;
        return false;
    }

    // Prepare next input
    ctx->input[0] = stroke->dx;
    ctx->input[1] = stroke->dy;
    ctx->input[2] = (stroke->pen_state == 0) ? 1.0f : 0.0f;
    ctx->input[3] = (stroke->pen_state == 1) ? 1.0f : 0.0f;
    ctx->input[4] = 0.0f;

    return true;
}

int sketch_generate_drawing(sketch_context_t *ctx, sketch_stroke_t *strokes,
                           int max_strokes) {
    sketch_context_reset(ctx);

    int count = 0;
    while (count < max_strokes) {
        if (!sketch_generate_stroke(ctx, &strokes[count])) {
            // Include the final stroke if it's pen_end
            if (strokes[count].pen_state == 2) {
                count++;
            }
            break;
        }
        count++;

        // Yield every 10 strokes to prevent watchdog timeout
        if (count % 10 == 0) {
            SKETCH_YIELD();
        }
    }

    return count;
}

int sketch_strokes_to_points(const sketch_stroke_t *strokes, int num_strokes,
                             float scale, float *points, int max_points) {
    if (num_strokes == 0 || max_points < 2) {
        return 0;
    }

    float x = 0.0f;
    float y = 0.0f;
    int point_count = 0;

    // Add initial point
    points[point_count * 2] = x;
    points[point_count * 2 + 1] = y;
    point_count++;

    for (int i = 0; i < num_strokes && point_count < max_points; i++) {
        // Apply delta (denormalize with scale)
        x += strokes[i].dx * scale;
        y += strokes[i].dy * scale;

        // Add point if pen is down or this is the first point of a new stroke
        if (strokes[i].pen_state == 0 || (i > 0 && strokes[i-1].pen_state == 1)) {
            points[point_count * 2] = x;
            points[point_count * 2 + 1] = y;
            point_count++;
        }

        if (strokes[i].pen_state == 2) {
            break;
        }
    }

    return point_count;
}
