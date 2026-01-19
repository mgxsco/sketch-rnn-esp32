/**
 * Sketch-RNN Demo for TTGO T-Display
 *
 * Generates cat drawings on the 240x135 ST7789 display.
 * Button GPIO 35: Generate new drawing
 * Button GPIO 0:  Change temperature
 */

#include <stdio.h>
#include <string.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_random.h"

#include "sketch_rnn.h"
#include "st7789.h"

static const char *TAG = "sketch_rnn";

// Buttons
#define BTN_NEW_DRAWING     GPIO_NUM_35
#define BTN_CHANGE_TEMP     GPIO_NUM_0

// Drawing config
#define MAX_STROKES         300
#define DRAW_COLOR          ST7789_WHITE
#define BG_COLOR            ST7789_BLACK

// Temperature presets
static const float temperatures[] = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f};
static int temp_index = 1;  // Start at 0.4

// Model and context
static sketch_model_t model;
static sketch_context_t ctx;
static sketch_stroke_t strokes[MAX_STROKES];

// Button state
static volatile bool btn_new_pressed = false;
static volatile bool btn_temp_pressed = false;

static void IRAM_ATTR btn_new_isr(void *arg) {
    btn_new_pressed = true;
}

static void IRAM_ATTR btn_temp_isr(void *arg) {
    btn_temp_pressed = true;
}

static void setup_buttons(void) {
    gpio_config_t io_conf = {
        .pin_bit_mask = (1ULL << BTN_NEW_DRAWING) | (1ULL << BTN_CHANGE_TEMP),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_NEGEDGE,
    };
    gpio_config(&io_conf);

    gpio_install_isr_service(0);
    gpio_isr_handler_add(BTN_NEW_DRAWING, btn_new_isr, NULL);
    gpio_isr_handler_add(BTN_CHANGE_TEMP, btn_temp_isr, NULL);
}

static void render_drawing(const sketch_stroke_t *strokes, int num_strokes, float scale) {
    // Clear screen
    st7789_clear(BG_COLOR);

    if (num_strokes == 0) return;

    // First pass: find bounding box
    float x = 0, y = 0;
    float min_x = 0, max_x = 0, min_y = 0, max_y = 0;

    for (int i = 0; i < num_strokes; i++) {
        x += strokes[i].dx * scale;
        y += strokes[i].dy * scale;
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }

    // Calculate scaling to fit display with padding
    float draw_width = max_x - min_x;
    float draw_height = max_y - min_y;

    if (draw_width < 1) draw_width = 1;
    if (draw_height < 1) draw_height = 1;

    float scale_x = (ST7789_WIDTH - 20) / draw_width;
    float scale_y = (ST7789_HEIGHT - 20) / draw_height;
    float display_scale = (scale_x < scale_y) ? scale_x : scale_y;

    // Center offset
    float center_x = ST7789_WIDTH / 2 - (min_x + max_x) / 2 * display_scale;
    float center_y = ST7789_HEIGHT / 2 - (min_y + max_y) / 2 * display_scale;

    // Second pass: draw lines
    st7789_start_write();

    x = 0;
    y = 0;
    int pen_down = 1;
    int prev_x = (int)(center_x);
    int prev_y = (int)(center_y);

    for (int i = 0; i < num_strokes; i++) {
        x += strokes[i].dx * scale;
        y += strokes[i].dy * scale;

        int curr_x = (int)(x * display_scale + center_x);
        int curr_y = (int)(y * display_scale + center_y);

        if (pen_down) {
            st7789_draw_line(prev_x, prev_y, curr_x, curr_y, DRAW_COLOR);
        }

        prev_x = curr_x;
        prev_y = curr_y;

        if (strokes[i].pen_state == 0) {
            pen_down = 1;
        } else if (strokes[i].pen_state == 1) {
            pen_down = 0;
        } else {
            break;  // pen_end
        }
    }

    st7789_end_write();
}

static void generate_and_display(void) {
    uint32_t seed = esp_random();
    float temp = temperatures[temp_index];

    ESP_LOGI(TAG, "Generating (seed=%lu, temp=%.1f)...", (unsigned long)seed, temp);

    sketch_context_init(&ctx, &model, temp, seed);
    int num_strokes = sketch_generate_drawing(&ctx, strokes, MAX_STROKES);

    ESP_LOGI(TAG, "Generated %d strokes", num_strokes);

    render_drawing(strokes, num_strokes, model.scale);
}

void app_main(void) {
    ESP_LOGI(TAG, "Sketch-RNN for TTGO T-Display");
    ESP_LOGI(TAG, "Model: hidden=%d, mixtures=%d",
             SKETCH_RNN_HIDDEN_SIZE, SKETCH_RNN_NUM_MIXTURES);

    // Initialize display
    ESP_LOGI(TAG, "Initializing display...");
    st7789_init();

    // Show loading message
    st7789_clear(BG_COLOR);
    // TODO: Add text rendering for "Loading..."

    // Initialize model
    ESP_LOGI(TAG, "Loading model...");
    if (sketch_model_init_embedded(&model) != 0) {
        ESP_LOGE(TAG, "Failed to load model - check sketch_rnn_weights.h");
        st7789_clear(ST7789_RED);
        return;
    }
    ESP_LOGI(TAG, "Model loaded (scale=%.2f)", model.scale);

    // Setup buttons
    setup_buttons();

    // Generate first drawing
    generate_and_display();

    // Main loop
    while (1) {
        if (btn_new_pressed) {
            btn_new_pressed = false;
            vTaskDelay(pdMS_TO_TICKS(50));  // Debounce
            generate_and_display();
        }

        if (btn_temp_pressed) {
            btn_temp_pressed = false;
            vTaskDelay(pdMS_TO_TICKS(50));  // Debounce

            temp_index = (temp_index + 1) % (sizeof(temperatures) / sizeof(temperatures[0]));
            ESP_LOGI(TAG, "Temperature: %.1f", temperatures[temp_index]);

            // Regenerate with new temperature
            generate_and_display();
        }

        vTaskDelay(pdMS_TO_TICKS(10));
    }
}
