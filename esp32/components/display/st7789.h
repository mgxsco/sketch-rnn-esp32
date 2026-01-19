/**
 * ST7789 Display Driver for TTGO T-Display
 *
 * Resolution: 135x240 (portrait) or 240x135 (landscape)
 */

#ifndef ST7789_H
#define ST7789_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// TTGO T-Display pinout
#define ST7789_PIN_MOSI     19
#define ST7789_PIN_SCLK     18
#define ST7789_PIN_CS       5
#define ST7789_PIN_DC       16
#define ST7789_PIN_RST      23
#define ST7789_PIN_BL       4

// Display dimensions (landscape orientation)
#define ST7789_WIDTH        240
#define ST7789_HEIGHT       135

// Colors (RGB565)
#define ST7789_BLACK        0x0000
#define ST7789_WHITE        0xFFFF
#define ST7789_RED          0xF800
#define ST7789_GREEN        0x07E0
#define ST7789_BLUE         0x001F

/**
 * Initialize the display.
 */
void st7789_init(void);

/**
 * Set backlight brightness (0-100).
 */
void st7789_set_backlight(uint8_t brightness);

/**
 * Clear screen with color.
 */
void st7789_clear(uint16_t color);

/**
 * Draw a single pixel.
 */
void st7789_draw_pixel(int16_t x, int16_t y, uint16_t color);

/**
 * Draw a line (Bresenham).
 */
void st7789_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1, uint16_t color);

/**
 * Draw a filled rectangle.
 */
void st7789_fill_rect(int16_t x, int16_t y, int16_t w, int16_t h, uint16_t color);

/**
 * Push a framebuffer region to display.
 * Buffer is RGB565 format, row-major.
 */
void st7789_push_buffer(int16_t x, int16_t y, int16_t w, int16_t h, const uint16_t *buffer);

/**
 * Begin/end batch drawing (for efficiency).
 */
void st7789_start_write(void);
void st7789_end_write(void);

#ifdef __cplusplus
}
#endif

#endif // ST7789_H
