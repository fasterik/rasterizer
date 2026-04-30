#include <stdbool.h>
#include <stdint.h>
#include <SDL3/SDL.h>
#include <math.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>

#define FB_WIDTH                1920
#define FB_HEIGHT               1080
#define WINDOW_WIDTH            1920
#define WINDOW_HEIGHT           1080
#define SUBPIXEL_BITS           4
#define SUBPIXELS               (1 << SUBPIXEL_BITS)

#define PI 3.1415927f

#define MAX_VERTICES            1024
#define MAX_MESH_VERTICES       1024
#define MAX_TRIANGLES           1024

#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define MAX(x, y) ((x) > (y) ? (x) : (y))

typedef struct {
    uint8_t r, g, b;
} RGB;

typedef struct {
    float x, y;
} Vec2;

typedef struct {
    float x, y, z;
} Vec3;

typedef struct {
    float x, y, z, w;
} Vec4;

typedef struct {
    int32_t screen_x;
    int32_t screen_y;
    Vec4 clip_pos;
    Vec3 color;
} ScreenVertex;

typedef struct {
    int base_vertex;
    int num_vertices;
    int num_triangles;
    int triangles[MAX_TRIANGLES][3];
} Mesh;

RGB frame_buffer[FB_WIDTH*FB_HEIGHT];
float depth_buffer[FB_WIDTH*FB_HEIGHT];

float object_to_world[16];
float object_to_camera[16];
float object_to_clip[16];
float world_to_camera[16];
float camera_to_clip[16];

int vertex_buffer_count;
Vec3 vertex_buffer[MAX_VERTICES];
ScreenVertex screen_vertices[MAX_MESH_VERTICES];
Mesh bunny_mesh;

Vec2 vec2_normalize(Vec2 v) {
    float len = sqrtf(v.x*v.x + v.y*v.y);
    return (Vec2){v.x/len, v.y/len};
}

Vec3 vec3_add(Vec3 v0, Vec3 v1) {
    return (Vec3){v0.x+v1.x, v0.y+v1.y, v0.z+v1.z};
}

Vec3 vec3_mul(Vec3 v, float f) {
    return (Vec3){v.x*f, v.y*f, v.z*f};
}

float vec4_dot(Vec4 v0, Vec4 v1) {
    return v0.x*v1.x + v0.y*v1.y + v0.z*v1.z + v0.w*v1.w;
}

void matrix_mul(float *m0, float *m1, float *dest) {
    float m2[16] = {
        m0[0]*m1[0] + m0[1]*m1[4] + m0[2]*m1[8] + m0[3]*m1[12],
        m0[0]*m1[1] + m0[1]*m1[5] + m0[2]*m1[9] + m0[3]*m1[13],
        m0[0]*m1[2] + m0[1]*m1[6] + m0[2]*m1[10] + m0[3]*m1[14],
        m0[0]*m1[3] + m0[1]*m1[7] + m0[2]*m1[11] + m0[3]*m1[15],

        m0[4]*m1[0] + m0[5]*m1[4] + m0[6]*m1[8] + m0[7]*m1[12],
        m0[4]*m1[1] + m0[5]*m1[5] + m0[6]*m1[9] + m0[7]*m1[13],
        m0[4]*m1[2] + m0[5]*m1[6] + m0[6]*m1[10] + m0[7]*m1[14],
        m0[4]*m1[3] + m0[5]*m1[7] + m0[6]*m1[11] + m0[7]*m1[15],

        m0[8]*m1[0] + m0[9]*m1[4] + m0[10]*m1[8] + m0[11]*m1[12],
        m0[8]*m1[1] + m0[9]*m1[5] + m0[10]*m1[9] + m0[11]*m1[13],
        m0[8]*m1[2] + m0[9]*m1[6] + m0[10]*m1[10] + m0[11]*m1[14],
        m0[8]*m1[3] + m0[9]*m1[7] + m0[10]*m1[11] + m0[11]*m1[15],

        m0[12]*m1[0] + m0[13]*m1[4] + m0[14]*m1[8] + m0[15]*m1[12],
        m0[12]*m1[1] + m0[13]*m1[5] + m0[14]*m1[9] + m0[15]*m1[13],
        m0[12]*m1[2] + m0[13]*m1[6] + m0[14]*m1[10] + m0[15]*m1[14],
        m0[12]*m1[3] + m0[13]*m1[7] + m0[14]*m1[11] + m0[15]*m1[15]
    };

    memcpy(dest, m2, 16 * sizeof(*dest));
}

Vec4 matrix_vector_mul(float *m, Vec3 v) {
    return (Vec4){
        m[0]*v.x + m[1]*v.y + m[2]*v.z + m[3],
        m[4]*v.x + m[5]*v.y + m[6]*v.z + m[7],
        m[8]*v.x + m[9]*v.y + m[10]*v.z + m[11],
        m[12]*v.x + m[13]*v.y + m[14]*v.z + m[15]
    };
}

void matrix_load_identity(float *m) {
    m[0]  = 1; m[1]  = 0; m[2]  = 0; m[3]  = 0;
    m[4]  = 0; m[5]  = 1; m[6]  = 0; m[7]  = 0;
    m[8]  = 0; m[9]  = 0; m[10] = 1; m[11] = 0;
    m[12] = 0; m[13] = 0; m[14] = 0; m[15] = 1;
}

void matrix_load_perspective(float *m, float aspect, float fov_y, float near, float far) {
    float tf = tanf(fov_y / 2);
    float sx = 1.0f / (aspect * tf);
    float sy = -1.0f / tf;
    float sz = -far / (far - near);
    float tz = (-far * near) / (far - near);

    m[0]  = sx; m[1]  = 0;  m[2]  = 0;  m[3]  = 0;
    m[4]  = 0;  m[5]  = sy; m[6]  = 0;  m[7]  = 0;
    m[8]  = 0;  m[9]  = 0;  m[10] = sz; m[11] = tz;
    m[12] = 0;  m[13] = 0;  m[14] = -1; m[15] = 0;
}

void matrix_mul_rotate_x(float *m1, float t) {
    float ct = cosf(t);
    float st = sinf(t);
    float m0[] = {
        1, 0, 0, 0,
        0, ct, -st, 0,
        0, st, ct, 0,
        0, 0, 0, 1
    };
    matrix_mul(m0, m1, m1);
}

void matrix_mul_rotate_y(float *m1, float t) {
    float ct = cosf(t);
    float st = sinf(t);
    float m0[] = {
        ct, 0, st, 0,
        0, 1, 0, 0,
        -st, 0, ct, 0,
        0, 0, 0, 1
    };
    matrix_mul(m0, m1, m1);
}

void matrix_mul_translate(float *m1, Vec3 t) {
    float m0[16] = {
        1, 0, 0, t.x,
        0, 1, 0, t.y,
        0, 0, 1, t.z,
        0, 0, 0, 1
    };
    matrix_mul(m0, m1, m1);
}

ScreenVertex vertex_lerp(ScreenVertex *v0, ScreenVertex *v1, float t) {
    float inv_t = 1.0f - t;
    return (ScreenVertex){
        .clip_pos.x = inv_t * v0->clip_pos.x + t * v1->clip_pos.x,
        .clip_pos.y = inv_t * v0->clip_pos.y + t * v1->clip_pos.y,
        .clip_pos.z = inv_t * v0->clip_pos.z + t * v1->clip_pos.z,
        .clip_pos.w = inv_t * v0->clip_pos.w + t * v1->clip_pos.w,
        .color.x = inv_t * v0->color.x + t * v1->color.x,
        .color.y = inv_t * v0->color.y + t * v1->color.y,
        .color.z = inv_t * v0->color.z + t * v1->color.z
    };
}

void load_obj(const char *path, Mesh *mesh) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open file '%s'\n", path);
        exit(1);
    }

    mesh->base_vertex = vertex_buffer_count;

    char line[256];
    Vec3 v;
    int vi[3];
    while (fgets(line, sizeof(line), f)) {
        // Vertex
        if (sscanf(line, "v %f %f %f", &v.x, &v.y, &v.z) == 3) {
            assert(vertex_buffer_count < MAX_VERTICES);
            vertex_buffer[vertex_buffer_count++] = v;
            mesh->num_vertices++;
        }
        // Face
        else if (sscanf(line, "f %d//%*d %d//%*d %d//%*d", &vi[0], &vi[1], &vi[2]) == 3) {
            // Fix 1-based indexing from OBJ.
            vi[0]--;
            vi[1]--;
            vi[2]--;
            assert(mesh->num_triangles < MAX_TRIANGLES);
            memcpy(&mesh->triangles[mesh->num_triangles++], vi, sizeof(vi));
        }
    }

    fclose(f);
}

void set_pixel(int x, int y, Vec3 color) {
    assert(x >= 0 && x < FB_WIDTH && y >= 0 && y < FB_HEIGHT);
    assert(color.x >= 0 && color.x <= 1 && color.y >= 0 && color.y <= 1 && color.z >= 0 && color.z <= 1);

    RGB *pixel = &frame_buffer[y * FB_WIDTH + x];
    pixel->r = color.x * 255.0f + 0.5f;
    pixel->g = color.y * 255.0f + 0.5f;
    pixel->b = color.z * 255.0f + 0.5f;
}

float get_depth(int x, int y) {
    assert(x >= 0 && x < FB_WIDTH && y >= 0 && y < FB_HEIGHT);
    return depth_buffer[y * FB_WIDTH + x];
}

void set_depth(int x, int y, float depth) {
    assert(x >= 0 && x < FB_WIDTH && y >= 0 && y < FB_HEIGHT);
    depth_buffer[y * FB_WIDTH + x] = depth;
}

void ndc_to_screen(float nx, float ny, int32_t *sx, int32_t *sy) {
    *sx = lroundf((nx * 0.5f + 0.5f) * FB_WIDTH * SUBPIXELS);
    *sy = lroundf((ny * 0.5f + 0.5f) * FB_HEIGHT * SUBPIXELS);
}

Vec3 int_to_color(uint32_t x) {
    x++;
    x = (x ^ (x >> 16)) * 0x21f0aaad;
    x = (x ^ (x >> 15)) * 0xd35a2d97;
    x = (x ^ (x >> 15));
    return (Vec3){
        ((x >> 16) & 0xff) / 255.0f,
        ((x >> 8) & 0xff) / 255.0f,
        (x & 0xff) / 255.0f
    };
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

void draw_triangle(ScreenVertex *v0, ScreenVertex *v1, ScreenVertex *v2) {
    int32_t x0 = v0->screen_x;
    int32_t y0 = v0->screen_y;
    int32_t x1 = v1->screen_x;
    int32_t y1 = v1->screen_y;
    int32_t x2 = v2->screen_x;
    int32_t y2 = v2->screen_y;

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

    // Divide attributes by W for perspective-correct interpolation.
    float inv_w0 = 1.0f / v0->clip_pos.w;
    float inv_w1 = 1.0f / v1->clip_pos.w;
    float inv_w2 = 1.0f / v2->clip_pos.w;
    Vec3 color0 = vec3_mul(v0->color, inv_w0);
    Vec3 color1 = vec3_mul(v1->color, inv_w1);
    Vec3 color2 = vec3_mul(v2->color, inv_w2);
    // Z was already divided by W.
    float z0 = v0->clip_pos.z;
    float z1 = v1->clip_pos.z;
    float z2 = v2->clip_pos.z;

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

            // Interpolate Z across the triangle.
            float z = bary0 * z0 + bary1 * z1 + bary2 * z2;

            // Only draw if current depth is less than the value in the
            // depth buffer.
            if (z >= get_depth(px, py)) continue;

            // Interpolate 1/W across the triangle.
            float inv_w = bary0 * inv_w0 + bary1 * inv_w1 + bary2 * inv_w2;

            // Interpolate color across the triangle.
            Vec3 color = {
                (bary0 * color0.x + bary1 * color1.x + bary2 * color2.x) / inv_w,
                (bary0 * color0.y + bary1 * color1.y + bary2 * color2.y) / inv_w,
                (bary0 * color0.z + bary1 * color1.z + bary2 * color2.z) / inv_w
            };

            set_pixel(px, py, color);
            set_depth(px, py, z);
        }
    }
}

int clip_polygon(ScreenVertex buffer[][16], int *index, int num_vertices, Vec4 plane) {
    int num_out_vertices = 0;
    ScreenVertex *src = buffer[*index];
    *index ^= 1;
    ScreenVertex *dest = buffer[*index];

    for (int i = 0; i < num_vertices; i++) {
        ScreenVertex *v0 = &src[i];
        ScreenVertex *v1 = &src[(i+1) % num_vertices];
        float d0 = vec4_dot(plane, v0->clip_pos);
        float d1 = vec4_dot(plane, v1->clip_pos);

        if (d0 >= 0) {
            // v0 is in inside the clipping region, add it.
            dest[num_out_vertices++] = *v0;
            if (d1 < 0) {
                // v1 is outside the clipping region, replace it with the
                // intersection between the edge and the plane.
                dest[num_out_vertices++] = vertex_lerp(v0, v1, d0 / (d0 - d1));
            }
        } else if (d1 >= 0) {
            // v0 is outside the clipping region, but v1 is inside. Replace v0
            // with the intersection between the edge and the plane, and then
            // we'll process v1 in the next iteration.
            dest[num_out_vertices++] = vertex_lerp(v0, v1, d0 / (d0 - d1));
        }
    }

    return num_out_vertices;
}

void draw_mesh(Mesh *mesh) {
    // Transform vertices to homogeneous clip space.
    for (int i = 0; i < mesh->num_vertices; i++) {
        Vec3 *v = &vertex_buffer[mesh->base_vertex + i];
        ScreenVertex *sv = &screen_vertices[i];
        sv->clip_pos = matrix_vector_mul(object_to_clip, *v);
        sv->color = int_to_color(i);
    }

    for (int i = 0; i < mesh->num_triangles; i++) {
        ScreenVertex buffer[2][16];
        int index = 0;
        buffer[index][0] = screen_vertices[mesh->triangles[i][0]];
        buffer[index][1] = screen_vertices[mesh->triangles[i][1]];
        buffer[index][2] = screen_vertices[mesh->triangles[i][2]];

        // Clip the triangle against the six clipping planes.
        int num_vertices = 3;
        num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){-1, 0, 0, 1});
        num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){1, 0, 0, 1});
        num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, -1, 0, 1});
        num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, 1, 0, 1});
        num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, 0, -1, 1});
        num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, 0, 1, 0});

        // Get the screen space coordinates of the clipped vertices.
        ScreenVertex *polygon = buffer[index];
        for (int j = 0; j < num_vertices; j++) {
            ScreenVertex *sv = &polygon[j];

            // Perspective divide.
            sv->clip_pos.x /= sv->clip_pos.w;
            sv->clip_pos.y /= sv->clip_pos.w;
            sv->clip_pos.z /= sv->clip_pos.w;

            ndc_to_screen(sv->clip_pos.x, sv->clip_pos.y, &sv->screen_x, &sv->screen_y);
        }

        // Draw the polygon.
        for (int j = 2; j < num_vertices; j++) {
            draw_triangle(&polygon[0], &polygon[j-1], &polygon[j]);
        }
    }
}

void draw_bunny(Vec3 position, float theta_y) {
    matrix_load_identity(object_to_world);
    matrix_mul_rotate_y(object_to_world, theta_y);
    matrix_mul_translate(object_to_world, position);
    matrix_mul(world_to_camera, object_to_world, object_to_camera);
    matrix_mul(camera_to_clip, object_to_camera, object_to_clip);

    draw_mesh(&bunny_mesh);
}

int main(void) {
    SDL_Init(SDL_INIT_VIDEO);

    int window_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    SDL_Window *window = SDL_CreateWindow("Perspective", WINDOW_WIDTH, WINDOW_HEIGHT, window_flags);
    SDL_Renderer *renderer = SDL_CreateRenderer(window, NULL);
    SDL_SetRenderVSync(renderer, 1);

    SDL_Texture *texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, FB_WIDTH, FB_HEIGHT);
    SDL_SetTextureScaleMode(texture, SDL_SCALEMODE_NEAREST);

    load_obj("assets/bunny.obj", &bunny_mesh);

    // Camera parameters.
    float aspect = (float)FB_WIDTH / FB_HEIGHT;
    float fov_y = PI / 4;
    float near = 0.1f;
    float far = 10.0f;
    float camera_pitch = 0;
    float camera_yaw = 0;
    Vec3 camera_pos = {0, 0, 0};
    bool camera_input = false;

    float dt = 0;
    SDL_Time t1, t2;
    SDL_GetCurrentTime(&t1);

    while (1) {
        // Camera keyboard controls.
        if (camera_input) {
            const bool *key_state = SDL_GetKeyboardState(NULL);
            Vec2 delta = {0, 0};
            if (key_state[SDL_SCANCODE_W]) delta.y += 1.0f;
            if (key_state[SDL_SCANCODE_A]) delta.x -= 1.0f;
            if (key_state[SDL_SCANCODE_S]) delta.y -= 1.0f;
            if (key_state[SDL_SCANCODE_D]) delta.x += 1.0f;

            if (delta.x != 0 || delta.y != 0) {
                delta = vec2_normalize(delta);
                float speed = 2.0f;
                float dpos = speed * dt;
                float cp = cosf(camera_pitch);
                float sp = sinf(camera_pitch);
                float cy = cosf(camera_yaw);
                float sy = sinf(camera_yaw);

                Vec3 camera_forward = {cp*-sy, sp, -cp*cy};
                Vec3 camera_right = {cy, 0, -sy};

                camera_pos = vec3_add(camera_pos, vec3_mul(camera_right, delta.x * dpos));
                camera_pos = vec3_add(camera_pos, vec3_mul(camera_forward, delta.y * dpos));
            }
        }

        // Clear buffers.
        for (int i = 0; i < FB_WIDTH*FB_HEIGHT; i++) {
            frame_buffer[i] = (RGB){0, 0, 0};
            depth_buffer[i] = 1.0f;
        }

        // Set up matrices.
        matrix_load_identity(world_to_camera);
        matrix_mul_translate(world_to_camera, vec3_mul(camera_pos, -1));
        matrix_mul_rotate_y(world_to_camera, -camera_yaw);
        matrix_mul_rotate_x(world_to_camera, -camera_pitch);

        matrix_load_perspective(camera_to_clip, aspect, fov_y, near, far);

        // Draw the scene.
        draw_bunny((Vec3){0, 0, -2}, 0),
        draw_bunny((Vec3){2, 0, -2}, PI/3);
        draw_bunny((Vec3){-2, 0, -2}, 2*PI/3);
        draw_bunny((Vec3){0, 0, -4}, 3*PI/3);
        draw_bunny((Vec3){2, 0, -4}, 4*PI/3);
        draw_bunny((Vec3){-2, 0, -4}, 5*PI/3);

        // Present the frame buffer to the display.
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
        SDL_RenderClear(renderer);
        SDL_UpdateTexture(texture, NULL, frame_buffer, FB_WIDTH * sizeof(*frame_buffer));
        SDL_RenderTexture(renderer, texture, NULL, NULL);
        SDL_RenderPresent(renderer);

        // Handle window events.
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
                case SDL_EVENT_QUIT:
                    goto done;
                case SDL_EVENT_MOUSE_BUTTON_DOWN: {
                    if (event.button.button == SDL_BUTTON_RIGHT) {
                        SDL_SetWindowRelativeMouseMode(window, 1);
                        camera_input = true;
                    }
                    break;
                }
                case SDL_EVENT_MOUSE_BUTTON_UP: {
                    if (event.button.button == SDL_BUTTON_RIGHT) {
                        SDL_SetWindowRelativeMouseMode(window, 0);
                        camera_input = false;
                    }
                    break;
                }
                case SDL_EVENT_MOUSE_MOTION: {
                    if (camera_input) {
                        float dx = event.motion.xrel;
                        float dy = event.motion.yrel;
                        float sens = 0.0015f;
                        camera_yaw -= dx * sens;
                        camera_pitch -= dy * sens;

                        if (camera_pitch > PI / 2) camera_pitch = PI / 2;
                        else if (camera_pitch < -PI / 2) camera_pitch = -PI / 2;

                        camera_yaw = fmodf(camera_yaw + PI, 2 * PI);
                        if (camera_yaw < 0) camera_yaw += 2 * PI;
                        camera_yaw -= PI;
                    }
                    break;
                }
            }
        }

        // Update current time.
        SDL_GetCurrentTime(&t2);
        dt = (t2 - t1) * 1e-9;
        t1 = t2;
    }

done:
    return 0;
}
