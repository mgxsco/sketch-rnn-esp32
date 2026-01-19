// TFT_eSPI User Setup for TTGO T-Display
// Copy this to your TFT_eSPI library folder, or use User_Setup_Select.h

#define USER_SETUP_INFO "TTGO T-Display ST7789"

// Driver
#define ST7789_DRIVER

// Resolution
#define TFT_WIDTH  135
#define TFT_HEIGHT 240

// Pins for TTGO T-Display
#define TFT_MOSI   19
#define TFT_SCLK   18
#define TFT_CS     5
#define TFT_DC     16
#define TFT_RST    23
#define TFT_BL     4

// Backlight control
#define TFT_BACKLIGHT_ON HIGH

// Fonts
#define LOAD_GLCD
#define LOAD_FONT2
#define LOAD_FONT4
#define LOAD_FONT6
#define LOAD_FONT7
#define LOAD_FONT8
#define LOAD_GFXFF

// Smooth fonts
#define SMOOTH_FONT

// SPI frequency
#define SPI_FREQUENCY  40000000
#define SPI_READ_FREQUENCY  20000000
#define SPI_TOUCH_FREQUENCY  2500000

// Color order
#define TFT_RGB_ORDER TFT_RGB

// Inversion (required for T-Display)
#define TFT_INVERSION_ON
