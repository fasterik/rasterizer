#include <stdint.h>
#include <SDL3/SDL.h>
#include <math.h>
#include <assert.h>

#define FB_WIDTH                16
#define FB_HEIGHT               9
#define SUBPIXEL_BITS           2
#define SUBPIXELS               (1 << SUBPIXEL_BITS)
#define SUBPIXEL_SCALE          30
#define WINDOW_WIDTH            (FB_WIDTH*SUBPIXELS*SUBPIXEL_SCALE)
#define WINDOW_HEIGHT           (FB_HEIGHT*SUBPIXELS*SUBPIXEL_SCALE)

#define PI 3.1415927f

#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define MAX(x, y) ((x) > (y) ? (x) : (y))

typedef struct {
    uint8_t r, g, b;
} RGB;

RGB frame_buffer[FB_WIDTH*FB_HEIGHT];

void set_pixel(int x, int y, float r, float g, float b) {
    assert(x >= 0 && x < FB_WIDTH && y >= 0 && y < FB_HEIGHT);
    assert(r >= 0 && r <= 1 && b >= 0 && b <= 1 && g >= 0 && g <= 1);

    RGB *pixel = &frame_buffer[y * FB_WIDTH + x];
    pixel->r = r * 255.0f + 0.5f;
    pixel->g = g * 255.0f + 0.5f;
    pixel->b = b * 255.0f + 0.5f;
}

int32_t determinant_2d(int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    // Signed area of the parallelogram formed by the points
    //   (0, 0)
    //   (x0, y0)
    //   (x1, y1)
    //   (x0 + x1, y0 + y1)
    return x0 * y1 - y0 * x1;
} 

int edge_bias(int32_t dx, int32_t dy) {
    // Top-left rule: pixel centers on an edge are only filled if the edge is a
    // top or left edge. This ensures that triangles sharing an edge have no
    // overlapping pixels.
    int is_top = dy == 0 && dx < 0;
    int is_left = dy > 0;
    return is_top || is_left ? 0 : -1;
}

void draw_triangle(int32_t x0, int32_t y0,
                   int32_t x1, int32_t y1,
                   int32_t x2, int32_t y2,
                   float r0, float g0, float b0,
                   float r1, float g1, float b1,
                   float r2, float g2, float b2)
{
    // area is double the signed area of the triangle.
    int32_t area = determinant_2d(x2 - x0, y2 - y0, x1 - x0, y1 - y0);

    // If the triangle is degenerate or vertices are wound clockwise, draw
    // nothing.
    if (area <= 0) return;
    float inv_area = 1.0f / area;

    // Get the bounding rectangle in pixel coordinates.
    int x_min = MIN(x0, MIN(x1, x2)) >> SUBPIXEL_BITS;
    int y_min = MIN(y0, MIN(y1, y2)) >> SUBPIXEL_BITS;
    int x_max = MAX(x0, MAX(x1, x2)) >> SUBPIXEL_BITS;
    int y_max = MAX(y0, MAX(y1, y2)) >> SUBPIXEL_BITS;

    // Clamp the bounding rectangle to valid pixel coordinates.
    if (x_min < 0) x_min = 0;
    if (x_max >= FB_WIDTH) x_max = FB_WIDTH - 1;
    if (y_min < 0) y_min = 0;
    if (y_max >= FB_HEIGHT) y_max = FB_HEIGHT - 1;

    // Bias edges for the top-left rule.
    int32_t bias0 = edge_bias(x2 - x1, y2 - y1);
    int32_t bias1 = edge_bias(x0 - x2, y0 - y2);
    int32_t bias2 = edge_bias(x1 - x0, y1 - y0);

    // Loop over pixels in the bounding rectangle.
    for (int py = y_min; py <= y_max; py++) {
        for (int px = x_min; px <= x_max; px++) {
            // Get the current pixel center.
            int32_t x = (px << SUBPIXEL_BITS) + (SUBPIXELS / 2);
            int32_t y = (py << SUBPIXEL_BITS) + (SUBPIXELS / 2);

            // Get the signed area of the sub-triangles.
            int32_t a0 = determinant_2d(x - x1, y - y1, x2 - x1, y2 - y1);
            int32_t a1 = determinant_2d(x - x2, y - y2, x0 - x2, y0 - y2);
            int32_t a2 = determinant_2d(x - x0, y - y0, x1 - x0, y1 - y0);

            // Signed area less than 0 means that the pixel is outside the
            // triangle.
            if (a0 + bias0 < 0 || a1 + bias1 < 0 || a2 + bias2 < 0) continue;

            // Get barycentric coordinates.
            float bary0 = a0 * inv_area;
            float bary1 = a1 * inv_area;
            float bary2 = a2 * inv_area;

            // Interpolate RGB components across the triangle.
            float r = bary0 * r0 + bary1 * r1 + bary2 * r2;
            float g = bary0 * g0 + bary1 * g1 + bary2 * g2;
            float b = bary0 * b0 + bary1 * b1 + bary2 * b2;

            set_pixel(px, py, r, g, b);
        }
    }
}

int main(void) {
    SDL_Init(SDL_INIT_VIDEO);

    int window_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    SDL_Window *window = SDL_CreateWindow("Rasterization", WINDOW_WIDTH, WINDOW_HEIGHT, window_flags);
    SDL_Renderer *renderer = SDL_CreateRenderer(window, NULL);
    SDL_SetRenderVSync(renderer, 1);

    SDL_Texture *texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, FB_WIDTH, FB_HEIGHT);
    SDL_SetTextureScaleMode(texture, SDL_SCALEMODE_NEAREST);

    SDL_Texture *debug_texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA8888, SDL_TEXTUREACCESS_TARGET, WINDOW_WIDTH, WINDOW_HEIGHT);
    SDL_SetTextureScaleMode(debug_texture, SDL_SCALEMODE_NEAREST);

    int32_t x0 = 32;
    int32_t y0 = 4;
    int32_t x1 = 6;
    int32_t y1 = 32;
    int32_t x2 = 58;
    int32_t y2 = 32;

    while (1) {
        // Handle input.
        float mouse_x, mouse_y;
        int window_w, window_h;
        SDL_GetMouseState(&mouse_x, &mouse_y);
        SDL_GetWindowSize(window, &window_w, &window_h);
        int mouse_subpixel_x = mouse_x / window_w * WINDOW_WIDTH / SUBPIXEL_SCALE + 0.5f;
        int mouse_subpixel_y = mouse_y / window_h * WINDOW_HEIGHT / SUBPIXEL_SCALE + 0.5f;
        const bool *keys = SDL_GetKeyboardState(NULL);

        if (keys[SDL_SCANCODE_1]) {
            x0 = mouse_subpixel_x;
            y0 = mouse_subpixel_y;
        } else if (keys[SDL_SCANCODE_2]) {
            x1 = mouse_subpixel_x;
            y1 = mouse_subpixel_y;
        } else if (keys[SDL_SCANCODE_3]) {
            x2 = mouse_subpixel_x;
            y2 = mouse_subpixel_y;
        }

        // Clear frame buffer.
        for (int i = 0; i < FB_WIDTH*FB_HEIGHT; i++) {
            frame_buffer[i] = (RGB){0, 0, 0};
        }

        draw_triangle(x0, y0, x1, y1, x2, y2, 1, 0, 0, 0, 1, 0, 0, 0, 1);

        // Draw the frame buffer.
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
        SDL_RenderClear(renderer);
        SDL_UpdateTexture(texture, NULL, frame_buffer, FB_WIDTH * sizeof(*frame_buffer));
        SDL_RenderTexture(renderer, texture, NULL, NULL);

        // Draw the debug grid.
        SDL_SetRenderTarget(renderer, debug_texture);
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
        SDL_RenderClear(renderer);

        int pixel_size = WINDOW_WIDTH / FB_WIDTH;
        int subpixel_size = WINDOW_WIDTH / (FB_WIDTH * SUBPIXELS);

        SDL_SetRenderDrawColor(renderer, 64, 64, 64, 255);
        for (int y = subpixel_size-1; y < WINDOW_HEIGHT; y += subpixel_size) {
            SDL_RenderLine(renderer, 0, y, WINDOW_WIDTH, y);
        }
        for (int x = subpixel_size-1; x < WINDOW_WIDTH; x += subpixel_size) {
            SDL_RenderLine(renderer, x, 0, x, WINDOW_HEIGHT);
        }
        SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
        for (int y = pixel_size-1; y < WINDOW_HEIGHT; y += pixel_size) {
            SDL_RenderLine(renderer, 0, y, WINDOW_WIDTH, y);
        }
        for (int x = pixel_size-1; x < WINDOW_WIDTH; x += pixel_size) {
            SDL_RenderLine(renderer, x, 0, x, WINDOW_HEIGHT);
        }

        SDL_SetRenderDrawColor(renderer, 255, 255, 0, 255);
        SDL_RenderLine(renderer, x0*SUBPIXEL_SCALE, y0*SUBPIXEL_SCALE, x1*SUBPIXEL_SCALE, y1*SUBPIXEL_SCALE);
        SDL_RenderLine(renderer, x1*SUBPIXEL_SCALE, y1*SUBPIXEL_SCALE, x2*SUBPIXEL_SCALE, y2*SUBPIXEL_SCALE);
        SDL_RenderLine(renderer, x2*SUBPIXEL_SCALE, y2*SUBPIXEL_SCALE, x0*SUBPIXEL_SCALE, y0*SUBPIXEL_SCALE);

        SDL_SetRenderTarget(renderer, NULL);
        SDL_RenderTexture(renderer, debug_texture, NULL, NULL);

        SDL_RenderPresent(renderer);

        // Handle window events.
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) goto done;
        }
    }

done:
    return 0;
}
