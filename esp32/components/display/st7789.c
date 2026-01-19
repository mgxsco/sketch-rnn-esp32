/**
 * ST7789 Display Driver Implementation
 */

#include "st7789.h"
#include "driver/spi_master.h"
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <string.h>

// ST7789 commands
#define ST7789_NOP          0x00
#define ST7789_SWRESET      0x01
#define ST7789_SLPIN        0x10
#define ST7789_SLPOUT       0x11
#define ST7789_NORON        0x13
#define ST7789_INVOFF       0x20
#define ST7789_INVON        0x21
#define ST7789_DISPOFF      0x28
#define ST7789_DISPON       0x29
#define ST7789_CASET        0x2A
#define ST7789_RASET        0x2B
#define ST7789_RAMWR        0x2C
#define ST7789_MADCTL       0x36
#define ST7789_COLMOD       0x3A

// MADCTL flags
#define MADCTL_MY           0x80
#define MADCTL_MX           0x40
#define MADCTL_MV           0x20
#define MADCTL_ML           0x10
#define MADCTL_RGB          0x00
#define MADCTL_BGR          0x08

// SPI settings
#define SPI_CLOCK_SPEED     40000000  // 40 MHz

static spi_device_handle_t spi_handle;
static bool in_transaction = false;

// Column/row offset for T-Display (135x240 mapped to 240x320 controller)
#define COL_OFFSET  52
#define ROW_OFFSET  40

static void send_cmd(uint8_t cmd) {
    gpio_set_level(ST7789_PIN_DC, 0);
    spi_transaction_t t = {
        .length = 8,
        .tx_buffer = &cmd,
    };
    spi_device_polling_transmit(spi_handle, &t);
}

static void send_data(const uint8_t *data, size_t len) {
    if (len == 0) return;
    gpio_set_level(ST7789_PIN_DC, 1);
    spi_transaction_t t = {
        .length = len * 8,
        .tx_buffer = data,
    };
    spi_device_polling_transmit(spi_handle, &t);
}

static void send_data_byte(uint8_t data) {
    send_data(&data, 1);
}

static void set_window(int16_t x0, int16_t y0, int16_t x1, int16_t y1) {
    // Apply offsets for T-Display
    x0 += COL_OFFSET;
    x1 += COL_OFFSET;
    y0 += ROW_OFFSET;
    y1 += ROW_OFFSET;

    uint8_t data[4];

    send_cmd(ST7789_CASET);
    data[0] = x0 >> 8;
    data[1] = x0 & 0xFF;
    data[2] = x1 >> 8;
    data[3] = x1 & 0xFF;
    send_data(data, 4);

    send_cmd(ST7789_RASET);
    data[0] = y0 >> 8;
    data[1] = y0 & 0xFF;
    data[2] = y1 >> 8;
    data[3] = y1 & 0xFF;
    send_data(data, 4);

    send_cmd(ST7789_RAMWR);
}

void st7789_init(void) {
    // GPIO setup
    gpio_config_t io_conf = {
        .pin_bit_mask = (1ULL << ST7789_PIN_DC) | (1ULL << ST7789_PIN_RST),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    gpio_config(&io_conf);

    // SPI setup
    spi_bus_config_t bus_cfg = {
        .mosi_io_num = ST7789_PIN_MOSI,
        .miso_io_num = -1,
        .sclk_io_num = ST7789_PIN_SCLK,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = ST7789_WIDTH * ST7789_HEIGHT * 2,
    };
    spi_bus_initialize(SPI2_HOST, &bus_cfg, SPI_DMA_CH_AUTO);

    spi_device_interface_config_t dev_cfg = {
        .clock_speed_hz = SPI_CLOCK_SPEED,
        .mode = 0,
        .spics_io_num = ST7789_PIN_CS,
        .queue_size = 7,
    };
    spi_bus_add_device(SPI2_HOST, &dev_cfg, &spi_handle);

    // Backlight PWM setup
    ledc_timer_config_t ledc_timer = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .timer_num = LEDC_TIMER_0,
        .duty_resolution = LEDC_TIMER_8_BIT,
        .freq_hz = 5000,
        .clk_cfg = LEDC_AUTO_CLK,
    };
    ledc_timer_config(&ledc_timer);

    ledc_channel_config_t ledc_channel = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = LEDC_CHANNEL_0,
        .timer_sel = LEDC_TIMER_0,
        .intr_type = LEDC_INTR_DISABLE,
        .gpio_num = ST7789_PIN_BL,
        .duty = 0,
        .hpoint = 0,
    };
    ledc_channel_config(&ledc_channel);

    // Hardware reset
    gpio_set_level(ST7789_PIN_RST, 0);
    vTaskDelay(pdMS_TO_TICKS(20));
    gpio_set_level(ST7789_PIN_RST, 1);
    vTaskDelay(pdMS_TO_TICKS(150));

    // Initialize display
    send_cmd(ST7789_SWRESET);
    vTaskDelay(pdMS_TO_TICKS(150));

    send_cmd(ST7789_SLPOUT);
    vTaskDelay(pdMS_TO_TICKS(120));

    send_cmd(ST7789_COLMOD);
    send_data_byte(0x55);  // 16-bit color

    send_cmd(ST7789_MADCTL);
    send_data_byte(MADCTL_MX | MADCTL_MV | MADCTL_RGB);  // Landscape, RGB

    send_cmd(ST7789_INVON);  // Inversion on (required for T-Display)

    send_cmd(ST7789_NORON);
    vTaskDelay(pdMS_TO_TICKS(10));

    send_cmd(ST7789_DISPON);
    vTaskDelay(pdMS_TO_TICKS(10));

    // Clear screen
    st7789_clear(ST7789_BLACK);

    // Turn on backlight
    st7789_set_backlight(80);
}

void st7789_set_backlight(uint8_t brightness) {
    uint32_t duty = (brightness * 255) / 100;
    ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, duty);
    ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
}

void st7789_clear(uint16_t color) {
    st7789_fill_rect(0, 0, ST7789_WIDTH, ST7789_HEIGHT, color);
}

void st7789_draw_pixel(int16_t x, int16_t y, uint16_t color) {
    if (x < 0 || x >= ST7789_WIDTH || y < 0 || y >= ST7789_HEIGHT) return;

    set_window(x, y, x, y);
    uint8_t data[2] = {color >> 8, color & 0xFF};
    send_data(data, 2);
}

void st7789_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1, uint16_t color) {
    int16_t dx = abs(x1 - x0);
    int16_t dy = abs(y1 - y0);
    int16_t sx = x0 < x1 ? 1 : -1;
    int16_t sy = y0 < y1 ? 1 : -1;
    int16_t err = dx - dy;

    while (1) {
        st7789_draw_pixel(x0, y0, color);

        if (x0 == x1 && y0 == y1) break;

        int16_t e2 = 2 * err;
        if (e2 > -dy) {
            err -= dy;
            x0 += sx;
        }
        if (e2 < dx) {
            err += dx;
            y0 += sy;
        }
    }
}

void st7789_fill_rect(int16_t x, int16_t y, int16_t w, int16_t h, uint16_t color) {
    if (x >= ST7789_WIDTH || y >= ST7789_HEIGHT) return;
    if (x + w > ST7789_WIDTH) w = ST7789_WIDTH - x;
    if (y + h > ST7789_HEIGHT) h = ST7789_HEIGHT - y;

    set_window(x, y, x + w - 1, y + h - 1);

    // Fill with color
    uint8_t hi = color >> 8;
    uint8_t lo = color & 0xFF;

    gpio_set_level(ST7789_PIN_DC, 1);

    // Send in chunks for DMA efficiency
    const int chunk_size = 512;
    uint8_t chunk[chunk_size];
    for (int i = 0; i < chunk_size; i += 2) {
        chunk[i] = hi;
        chunk[i + 1] = lo;
    }

    int total_pixels = w * h;
    int pixels_per_chunk = chunk_size / 2;

    while (total_pixels > 0) {
        int send_pixels = total_pixels > pixels_per_chunk ? pixels_per_chunk : total_pixels;
        spi_transaction_t t = {
            .length = send_pixels * 16,
            .tx_buffer = chunk,
        };
        spi_device_polling_transmit(spi_handle, &t);
        total_pixels -= send_pixels;
    }
}

void st7789_push_buffer(int16_t x, int16_t y, int16_t w, int16_t h, const uint16_t *buffer) {
    if (x >= ST7789_WIDTH || y >= ST7789_HEIGHT) return;

    set_window(x, y, x + w - 1, y + h - 1);

    gpio_set_level(ST7789_PIN_DC, 1);

    // Swap bytes for SPI (big-endian)
    size_t len = w * h;
    uint16_t *swapped = (uint16_t *)heap_caps_malloc(len * 2, MALLOC_CAP_DMA);
    if (swapped) {
        for (size_t i = 0; i < len; i++) {
            swapped[i] = __builtin_bswap16(buffer[i]);
        }
        spi_transaction_t t = {
            .length = len * 16,
            .tx_buffer = swapped,
        };
        spi_device_polling_transmit(spi_handle, &t);
        heap_caps_free(swapped);
    }
}

void st7789_start_write(void) {
    spi_device_acquire_bus(spi_handle, portMAX_DELAY);
    in_transaction = true;
}

void st7789_end_write(void) {
    if (in_transaction) {
        spi_device_release_bus(spi_handle);
        in_transaction = false;
    }
}
