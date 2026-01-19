/**
 * Desktop test harness for Sketch-RNN
 *
 * Compile: gcc -O2 -o test_sketch_rnn test_sketch_rnn.c ../esp32/components/sketch_rnn/sketch_rnn.c -lm
 * Run: ./test_sketch_rnn > drawing.svg
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

// Override config before including
#define SKETCH_RNN_HIDDEN_SIZE 128
#define SKETCH_RNN_NUM_MIXTURES 20

#include "../esp32/components/sketch_rnn/sketch_rnn.h"

// For testing without trained weights, generate random weights
static float test_lstm_weight_ih[SKETCH_RNN_INPUT_SIZE * 4 * SKETCH_RNN_HIDDEN_SIZE];
static float test_lstm_weight_hh[SKETCH_RNN_HIDDEN_SIZE * 4 * SKETCH_RNN_HIDDEN_SIZE];
static float test_lstm_bias[4 * SKETCH_RNN_HIDDEN_SIZE];
static float test_mdn_weight[SKETCH_RNN_HIDDEN_SIZE * SKETCH_RNN_MDN_OUTPUT_SIZE];
static float test_mdn_bias[SKETCH_RNN_MDN_OUTPUT_SIZE];

static void init_random_weights(void) {
    srand(42);

    // Xavier initialization
    float scale_ih = sqrtf(2.0f / (SKETCH_RNN_INPUT_SIZE + SKETCH_RNN_HIDDEN_SIZE));
    float scale_hh = sqrtf(2.0f / (SKETCH_RNN_HIDDEN_SIZE * 2));
    float scale_mdn = sqrtf(2.0f / (SKETCH_RNN_HIDDEN_SIZE + SKETCH_RNN_MDN_OUTPUT_SIZE));

    for (int i = 0; i < SKETCH_RNN_INPUT_SIZE * 4 * SKETCH_RNN_HIDDEN_SIZE; i++) {
        test_lstm_weight_ih[i] = ((float)rand() / RAND_MAX * 2 - 1) * scale_ih;
    }

    for (int i = 0; i < SKETCH_RNN_HIDDEN_SIZE * 4 * SKETCH_RNN_HIDDEN_SIZE; i++) {
        test_lstm_weight_hh[i] = ((float)rand() / RAND_MAX * 2 - 1) * scale_hh;
    }

    // Initialize forget gate bias to 1.0 for better gradient flow
    for (int i = 0; i < 4 * SKETCH_RNN_HIDDEN_SIZE; i++) {
        if (i >= SKETCH_RNN_HIDDEN_SIZE && i < 2 * SKETCH_RNN_HIDDEN_SIZE) {
            test_lstm_bias[i] = 1.0f;  // Forget gate
        } else {
            test_lstm_bias[i] = 0.0f;
        }
    }

    for (int i = 0; i < SKETCH_RNN_HIDDEN_SIZE * SKETCH_RNN_MDN_OUTPUT_SIZE; i++) {
        test_mdn_weight[i] = ((float)rand() / RAND_MAX * 2 - 1) * scale_mdn;
    }

    for (int i = 0; i < SKETCH_RNN_MDN_OUTPUT_SIZE; i++) {
        test_mdn_bias[i] = 0.0f;
    }
}

static int init_test_model(sketch_model_t *model) {
    init_random_weights();

    model->lstm_weight_ih = test_lstm_weight_ih;
    model->lstm_weight_hh = test_lstm_weight_hh;
    model->lstm_bias = test_lstm_bias;
    model->mdn_weight = test_mdn_weight;
    model->mdn_bias = test_mdn_bias;
    model->scale = 25.0f;  // Typical QuickDraw scale
    model->weight_scale = 1.0f;
    model->is_float16 = false;
    model->is_int8 = false;

    return 0;
}

// Output formats
static void output_svg(const sketch_stroke_t *strokes, int num_strokes, float scale) {
    // Find bounding box
    float min_x = 0, max_x = 0, min_y = 0, max_y = 0;
    float x = 0, y = 0;

    for (int i = 0; i < num_strokes; i++) {
        x += strokes[i].dx * scale;
        y += strokes[i].dy * scale;
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }

    float width = max_x - min_x + 40;
    float height = max_y - min_y + 40;
    float offset_x = -min_x + 20;
    float offset_y = -min_y + 20;

    printf("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    printf("<svg xmlns=\"http://www.w3.org/2000/svg\" ");
    printf("width=\"%.0f\" height=\"%.0f\" viewBox=\"0 0 %.0f %.0f\">\n",
           width, height, width, height);
    printf("  <rect width=\"100%%\" height=\"100%%\" fill=\"white\"/>\n");

    // Draw strokes
    x = offset_x;
    y = offset_y;
    int pen_down = 1;

    printf("  <path d=\"M %.2f %.2f", x, y);

    for (int i = 0; i < num_strokes; i++) {
        float new_x = x + strokes[i].dx * scale;
        float new_y = y + strokes[i].dy * scale;

        if (pen_down) {
            printf(" L %.2f %.2f", new_x, new_y);
        } else {
            printf(" M %.2f %.2f", new_x, new_y);
        }

        x = new_x;
        y = new_y;

        // Update pen state
        if (strokes[i].pen_state == 1) {
            pen_down = 0;  // Lift pen
        } else if (strokes[i].pen_state == 0) {
            pen_down = 1;  // Put pen down
        } else {
            break;  // End
        }
    }

    printf("\" fill=\"none\" stroke=\"black\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n");
    printf("</svg>\n");
}

static void output_json(const sketch_stroke_t *strokes, int num_strokes) {
    printf("[\n");
    for (int i = 0; i < num_strokes; i++) {
        printf("  {\"dx\": %.4f, \"dy\": %.4f, \"pen\": %d}%s\n",
               strokes[i].dx, strokes[i].dy, strokes[i].pen_state,
               i < num_strokes - 1 ? "," : "");
    }
    printf("]\n");
}

static void output_stats(const sketch_stroke_t *strokes, int num_strokes, float scale) {
    float x = 0, y = 0;
    float total_dist = 0;
    int lift_count = 0;

    for (int i = 0; i < num_strokes; i++) {
        float dx = strokes[i].dx * scale;
        float dy = strokes[i].dy * scale;
        total_dist += sqrtf(dx * dx + dy * dy);
        x += dx;
        y += dy;

        if (strokes[i].pen_state == 1) lift_count++;
    }

    fprintf(stderr, "Drawing statistics:\n");
    fprintf(stderr, "  Strokes: %d\n", num_strokes);
    fprintf(stderr, "  Pen lifts: %d\n", lift_count);
    fprintf(stderr, "  Total distance: %.2f\n", total_dist);
    fprintf(stderr, "  Final position: (%.2f, %.2f)\n", x, y);
}

int main(int argc, char *argv[]) {
    // Parse arguments
    int max_strokes = 200;
    float temperature = 0.4f;
    uint32_t seed = (uint32_t)time(NULL);
    const char *format = "svg";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--max") == 0 && i + 1 < argc) {
            max_strokes = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            temperature = atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            format = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            fprintf(stderr, "Usage: %s [options]\n", argv[0]);
            fprintf(stderr, "  --max N       Max strokes (default: 200)\n");
            fprintf(stderr, "  --temp T      Temperature (default: 0.4)\n");
            fprintf(stderr, "  --seed S      Random seed\n");
            fprintf(stderr, "  --format F    Output format: svg, json (default: svg)\n");
            return 0;
        }
    }

    fprintf(stderr, "Sketch-RNN Test (seed=%u, temp=%.2f, max=%d)\n",
            seed, temperature, max_strokes);

    // Initialize model - try embedded weights first, fall back to random
    sketch_model_t model;
    if (sketch_model_init_embedded(&model) != 0) {
        fprintf(stderr, "No embedded weights, using random weights\n");
        if (init_test_model(&model) != 0) {
            fprintf(stderr, "Failed to initialize model\n");
            return 1;
        }
    } else {
        fprintf(stderr, "Using trained weights (scale=%.2f)\n", model.scale);
    }

    // Initialize context
    sketch_context_t ctx;
    sketch_context_init(&ctx, &model, temperature, seed);

    // Generate drawing
    sketch_stroke_t *strokes = malloc(max_strokes * sizeof(sketch_stroke_t));
    if (!strokes) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }

    int num_strokes = sketch_generate_drawing(&ctx, strokes, max_strokes);
    fprintf(stderr, "Generated %d strokes\n", num_strokes);

    // Output
    if (strcmp(format, "svg") == 0) {
        output_svg(strokes, num_strokes, model.scale);
    } else if (strcmp(format, "json") == 0) {
        output_json(strokes, num_strokes);
    }

    output_stats(strokes, num_strokes, model.scale);

    free(strokes);
    return 0;
}
