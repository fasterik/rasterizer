#include <stdbool.h>
#include <stdint.h>
#include <SDL3/SDL.h>
#include <math.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdatomic.h>
#include <cgltf.h>
#include <stb_ds.h>
#include <stb_image.h>

#define PROFILE 0
#include "profile.h"

#define FB_WIDTH                1920
#define FB_HEIGHT               1080
#define WINDOW_WIDTH            1920
#define WINDOW_HEIGHT           1080
#define SUBPIXEL_BITS           4
#define SUBPIXELS               (1 << SUBPIXEL_BITS)

#define TILE_WIDTH              32
#define TILE_SIZE_SUBPIXELS     (TILE_WIDTH * SUBPIXELS)
#define FB_WIDTH_TILES          ((FB_WIDTH + (TILE_WIDTH-1)) / TILE_WIDTH)
#define FB_HEIGHT_TILES         ((FB_HEIGHT + (TILE_WIDTH-1)) / TILE_WIDTH)
#define NUM_TILES               (FB_WIDTH_TILES * FB_HEIGHT_TILES)
#define FB_PADDED_WIDTH         (FB_WIDTH_TILES * TILE_WIDTH)
#define FB_PADDED_HEIGHT        (FB_HEIGHT_TILES * TILE_WIDTH)

#define MAX_MIP_LEVELS          16
#define MAX_VERTICES            (1<<20)
#define MAX_LIGHTS              8

#define PI 3.1415927f

#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define SWAP(T, x, y) do {T m__temp = (x); (x) = (y); (y) = m__temp;} while (0)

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
    Vec3 world_pos;
    Vec2 tex_coord;
    Vec3 normal;
} ScreenVertex;

typedef struct {
    int base_vertex;
    int num_vertices;
    int num_triangles;
    int *indices;
} Mesh;

typedef struct {
    int num_mip_levels;
    int width[MAX_MIP_LEVELS];
    int height[MAX_MIP_LEVELS];
    int offset[MAX_MIP_LEVELS];
    Vec4 *data;
} Texture;

typedef struct {
    int base_color;
    float alpha_cutoff;
    bool mask;
} Material;

typedef struct {
    int num_meshes;
    int *meshes;
    int *materials;
} Model;

typedef struct {
    int model;
    float transform[16];
    int child;
    int next_sibling;
} SceneNode;

typedef struct {
    cgltf_node *key;
    int value;
} NodeEntry;

typedef struct {
    cgltf_image *key;
    int value;
} TextureEntry;

typedef struct {
    Material key;
    int value;
} MaterialEntry;

typedef struct {
    Vec3 position;
    Vec3 color;
    float intensity;
} PointLight;

Vec3 frame_buffer[FB_PADDED_WIDTH*FB_PADDED_HEIGHT];
float depth_buffer[FB_PADDED_WIDTH*FB_PADDED_HEIGHT];
RGB out_frame_buffer[FB_WIDTH*FB_HEIGHT];

float object_to_world[16];
float object_to_camera[16];
float object_to_clip[16];
float world_to_camera[16];
float camera_to_clip[16];
float normal_to_world[9];

int vertex_buffer_count;
Vec3 vertex_positions[MAX_VERTICES];
Vec2 vertex_tex_coords[MAX_VERTICES];
Vec3 vertex_normals[MAX_VERTICES];
ScreenVertex screen_vertices[MAX_VERTICES];
ScreenVertex *clip_vertices;
int *clip_indices;
int *clip_materials;
int tile_triangle_count[NUM_TILES];
int tile_indices_offset[NUM_TILES + 1];
int tile_cursors[NUM_TILES];
int *tile_indices;

Mesh *meshes;
Texture *textures;
Material *materials;
Model *models;
SceneNode *scene_nodes;
int num_scene_nodes;
PointLight lights[MAX_LIGHTS];
int num_lights;
Vec3 ambient_light;
Vec3 camera_pos;

uint8_t linear_to_srgb_table[256];

SDL_Semaphore *worker_semaphore;
SDL_Semaphore *done_semaphore;
atomic_int next_tile_index;
atomic_bool worker_quit;

Vec2 vec2_mul(Vec2 v, float f) {
    return (Vec2){v.x*f, v.y*f};
}

Vec2 vec2_normalize(Vec2 v) {
    float len = sqrtf(v.x*v.x + v.y*v.y);
    return (Vec2){v.x/len, v.y/len};
}

Vec3 vec3_add(Vec3 v0, Vec3 v1) {
    return (Vec3){v0.x+v1.x, v0.y+v1.y, v0.z+v1.z};
}

Vec3 vec3_sub(Vec3 v0, Vec3 v1) {
    return (Vec3){v0.x-v1.x, v0.y-v1.y, v0.z-v1.z};
}

Vec3 vec3_mul(Vec3 v, float f) {
    return (Vec3){v.x*f, v.y*f, v.z*f};
}

Vec3 vec3_mul3(Vec3 v0, Vec3 v1) {
    return (Vec3){v0.x*v1.x, v0.y*v1.y, v0.z*v1.z};
}

float vec3_dot(Vec3 v0, Vec3 v1) {
    return v0.x*v1.x + v0.y*v1.y + v0.z*v1.z;
}

Vec3 vec3_normalize(Vec3 v) {
    float len = sqrtf(v.x*v.x + v.y*v.y + v.z*v.z);
    return (Vec3){v.x/len, v.y/len, v.z/len};
}

Vec4 vec4_add(Vec4 v0, Vec4 v1) {
    return (Vec4){v0.x+v1.x, v0.y+v1.y, v0.z+v1.z, v0.w+v1.w};
}

Vec4 vec4_mul(Vec4 v, float f) {
    return (Vec4){v.x*f, v.y*f, v.z*f, v.w*f};
}

Vec3 to_vec3(Vec4 v) {
    return (Vec3){v.x, v.y, v.z};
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

Vec3 mat3_vector_mul(float *m, Vec3 v) {
    return (Vec3){
        m[0]*v.x + m[1]*v.y + m[2]*v.z,
        m[3]*v.x + m[4]*v.y + m[5]*v.z,
        m[6]*v.x + m[7]*v.y + m[8]*v.z
    };
}

Vec4 mat4_vector_mul(float *m, Vec3 v) {
    return (Vec4){
        m[0]*v.x + m[1]*v.y + m[2]*v.z + m[3],
        m[4]*v.x + m[5]*v.y + m[6]*v.z + m[7],
        m[8]*v.x + m[9]*v.y + m[10]*v.z + m[11],
        m[12]*v.x + m[13]*v.y + m[14]*v.z + m[15]
    };
}

void mat4_upper_3x3_inverse_transpose(float *m, float *dest) {
    // m is a 4x4 matrix, dest is a 3x3 matrix.
    float c[9];
    c[0] = m[5]*m[10] - m[6]*m[9];
    c[1] = m[6]*m[8]  - m[4]*m[10];
    c[2] = m[4]*m[9]  - m[5]*m[8];
    c[3] = m[2]*m[9]  - m[1]*m[10];
    c[4] = m[0]*m[10] - m[2]*m[8];
    c[5] = m[1]*m[8]  - m[0]*m[9];
    c[6] = m[1]*m[6]  - m[2]*m[5];
    c[7] = m[2]*m[4]  - m[0]*m[6];
    c[8] = m[0]*m[5]  - m[1]*m[4];

    float det = m[0]*c[0] + m[1]*c[1] + m[2]*c[2];
    float inv_det = 1.0f / det;

    for (int i = 0; i < 9; i++) {
        dest[i] = c[i] * inv_det;
    }
}

void matrix_transpose(float *m) {
    SWAP(float, m[1], m[4]);
    SWAP(float, m[2], m[8]);
    SWAP(float, m[3], m[12]);
    SWAP(float, m[6], m[9]);
    SWAP(float, m[7], m[13]);
    SWAP(float, m[11], m[14]);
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
        .world_pos.x = inv_t * v0->world_pos.x + t * v1->world_pos.x,
        .world_pos.y = inv_t * v0->world_pos.y + t * v1->world_pos.y,
        .world_pos.z = inv_t * v0->world_pos.z + t * v1->world_pos.z,
        .tex_coord.x = inv_t * v0->tex_coord.x + t * v1->tex_coord.x,
        .tex_coord.y = inv_t * v0->tex_coord.y + t * v1->tex_coord.y,
        .normal.x = inv_t * v0->normal.x + t * v1->normal.x,
        .normal.y = inv_t * v0->normal.y + t * v1->normal.y,
        .normal.z = inv_t * v0->normal.z + t * v1->normal.z
    };
}

void set_pixel(int x, int y, Vec3 color) {
    assert(x >= 0 && x < FB_PADDED_WIDTH && y >= 0 && y < FB_PADDED_HEIGHT);
    frame_buffer[y * FB_PADDED_WIDTH + x] = color;
}

float get_depth(int x, int y) {
    assert(x >= 0 && x < FB_PADDED_WIDTH && y >= 0 && y < FB_PADDED_HEIGHT);
    return depth_buffer[y * FB_PADDED_WIDTH + x];
}

void set_depth(int x, int y, float depth) {
    assert(x >= 0 && x < FB_PADDED_WIDTH && y >= 0 && y < FB_PADDED_HEIGHT);
    depth_buffer[y * FB_PADDED_WIDTH + x] = depth;
}

void ndc_to_screen(float nx, float ny, int32_t *sx, int32_t *sy) {
    *sx = lroundf((nx * 0.5f + 0.5f) * FB_WIDTH * SUBPIXELS);
    *sy = lroundf((ny * 0.5f + 0.5f) * FB_HEIGHT * SUBPIXELS);
}

float linear_to_srgb(float x) {
    return x <= 0.0031308f ?
        x * 12.92f :
        1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

float linear_to_srgb_lookup(float x) {
    assert(x >= 0 && x <= 1);
    int index = x * 255.0f - 0.5f;
    return linear_to_srgb_table[index];
}

float srgb_to_linear(float x) {
    return x <= 0.04045f ?
        x / 12.92f :
        powf((x + 0.055f) / 1.055f, 2.4f);
}

float hdr_to_sdr(float x) {
    return x / (x + 1.0f);
}

int is_power_of_two(int x) {
    return x > 0 ? (x & (x - 1)) == 0 : x == 0;
}

void get_triangle_tile_bounding_rect(int i0, int i1, int i2, int32_t *tx0, int32_t *ty0, int32_t *tx1, int32_t *ty1) {
    ScreenVertex *v0 = &clip_vertices[i0];
    ScreenVertex *v1 = &clip_vertices[i1];
    ScreenVertex *v2 = &clip_vertices[i2];
    *tx0 = MIN(v0->screen_x, MIN(v1->screen_x, v2->screen_x)) / TILE_SIZE_SUBPIXELS;
    *tx1 = MAX(v0->screen_x, MAX(v1->screen_x, v2->screen_x)) / TILE_SIZE_SUBPIXELS;
    *ty0 = MIN(v0->screen_y, MIN(v1->screen_y, v2->screen_y)) / TILE_SIZE_SUBPIXELS;
    *ty1 = MAX(v0->screen_y, MAX(v1->screen_y, v2->screen_y)) / TILE_SIZE_SUBPIXELS;
    if (*tx0 < 0) *tx0 = 0;
    if (*tx1 >= FB_WIDTH_TILES) *tx1 = FB_WIDTH_TILES - 1;
    if (*ty0 < 0) *ty0 = 0;
    if (*ty1 >= FB_HEIGHT_TILES) *ty1 = FB_HEIGHT_TILES - 1;
}

Vec4 sample_texture(Texture *texture, Vec2 tex_coord, int mip_level) {
    assert(mip_level >= 0 && mip_level < texture->num_mip_levels);

    int width = texture->width[mip_level];
    int height = texture->height[mip_level];
    int offset = texture->offset[mip_level];
    Vec4 *data = &texture->data[offset];

    // Get the integer coordinates of the four nearest texels.
    float ts = tex_coord.x * width - 0.5f;
    float tt = tex_coord.y * height - 0.5f;
    float fs = floorf(ts);
    float ft = floorf(tt);
    int32_t x0 = fs;
    int32_t y0 = ft;
    int32_t x1 = x0 + 1;
    int32_t y1 = y0 + 1;

    // Wrap coordinates to the valid range.
    int32_t x_mask = width - 1;
    int32_t y_mask = height - 1;
    x0 = x0 & x_mask;
    y0 = y0 & y_mask;
    x1 = x1 & x_mask;
    y1 = y1 & y_mask;

    Vec4 *c0 = &data[y0 * width + x0];
    Vec4 *c1 = &data[y0 * width + x1];
    Vec4 *c2 = &data[y1 * width + x0];
    Vec4 *c3 = &data[y1 * width + x1];

    // Lerp in the X direction, followed by the Y direction.
    float tx = ts - fs;
    float ty = tt - ft;
    float inv_tx = 1.0f - tx;
    float inv_ty = 1.0f - ty;

    return (Vec4){
        inv_ty*(inv_tx*c0->x + tx*c1->x) + ty*(inv_tx*c2->x + tx*c3->x),
        inv_ty*(inv_tx*c0->y + tx*c1->y) + ty*(inv_tx*c2->y + tx*c3->y),
        inv_ty*(inv_tx*c0->z + tx*c1->z) + ty*(inv_tx*c2->z + tx*c3->z),
        inv_ty*(inv_tx*c0->w + tx*c1->w) + ty*(inv_tx*c2->w + tx*c3->w)
    };
}

Vec4 sample_texture_trilinear(Texture *texture, Vec2 tex_coord, float ds_dx, float ds_dy, float dt_dx, float dt_dy) {
    ds_dx *= texture->width[0];
    ds_dy *= texture->width[0];
    dt_dx *= texture->height[0];
    dt_dy *= texture->height[0];

    float max_deriv = fmaxf(ds_dx*ds_dx + dt_dx*dt_dx, ds_dy*ds_dy + dt_dy*dt_dy);
    float mip_level = 0.5f * log2f(max_deriv);
    int level0 = floorf(mip_level);
    int level1 = level0 + 1;
    float t = mip_level - level0;
    float inv_t = 1.0f - t;

    level0 = MAX(0, MIN(texture->num_mip_levels - 1, level0));
    level1 = MAX(0, MIN(texture->num_mip_levels - 1, level1));
    Vec4 c0 = sample_texture(texture, tex_coord, level0);
    Vec4 c1 = sample_texture(texture, tex_coord, level1);

    return (Vec4){
        c0.x * inv_t + c1.x * t,
        c0.y * inv_t + c1.y * t,
        c0.z * inv_t + c1.z * t,
        c0.w * inv_t + c1.w * t
    };
}

Vec4 pixel_shader(Vec3 world_pos, Vec2 tex_coord, Vec3 normal, Material *material, float ds_dx, float ds_dy, float dt_dx, float dt_dy) {
    Vec4 base_color4 = sample_texture_trilinear(&textures[material->base_color], tex_coord, ds_dx, ds_dy, dt_dx, dt_dy);
    Vec3 base_color = to_vec3(base_color4);
    Vec3 color = vec3_mul3(base_color, ambient_light);
    Vec3 view_dir = vec3_normalize(vec3_sub(camera_pos, world_pos));
    float shininess = 256.0f;
    float specular_intensity = 0.03f;

    for (int i = 0; i < num_lights; i++) {
        PointLight *light = &lights[i];
        Vec3 to_light = vec3_sub(light->position, world_pos);
        float dist2 = vec3_dot(to_light, to_light);
        float atten = 1.0f / MAX(dist2, 1.0f);
        to_light = vec3_normalize(to_light);
        Vec3 half_dir = vec3_normalize(vec3_add(to_light, view_dir));

        float l_dot_n = vec3_dot(to_light, normal);
        float h_dot_n = vec3_dot(half_dir, normal);
        float amount = light->intensity * atten;
        float diffuse_amount = amount * MAX(0.0f, l_dot_n);
        float specular_amount = specular_intensity * amount * powf(MAX(0.0f, h_dot_n), shininess);

        Vec3 diffuse = vec3_mul(vec3_mul3(light->color, base_color), diffuse_amount);
        color = vec3_add(color, diffuse);
        Vec3 specular = vec3_mul(light->color, specular_amount);
        color = vec3_add(color, specular);
    }

    return (Vec4){color.x, color.y, color.z, base_color4.w};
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

void draw_triangle(int tile_x, int tile_y, ScreenVertex *v0, ScreenVertex *v1, ScreenVertex *v2, int material_id) {
    int32_t x0 = v0->screen_x;
    int32_t y0 = v0->screen_y;
    int32_t x1 = v1->screen_x;
    int32_t y1 = v1->screen_y;
    int32_t x2 = v2->screen_x;
    int32_t y2 = v2->screen_y;

    // Get the bounding rectangle in pixel coordinates.
    int x_min = MIN(x0, MIN(x1, x2)) >> SUBPIXEL_BITS;
    int y_min = MIN(y0, MIN(y1, y2)) >> SUBPIXEL_BITS;
    int x_max = MAX(x0, MAX(x1, x2)) >> SUBPIXEL_BITS;
    int y_max = MAX(y0, MAX(y1, y2)) >> SUBPIXEL_BITS;

    // Clamp the bounding rectangle to valid pixel coordinates.
    if (x_min < tile_x) x_min = tile_x;
    if (x_max >= tile_x + TILE_WIDTH) x_max = tile_x + TILE_WIDTH - 1;
    if (y_min < tile_y) y_min = tile_y;
    if (y_max >= tile_y + TILE_WIDTH) y_max = tile_y + TILE_WIDTH - 1;

    // Early out for triangles that don't overlap the tile.
    if (x_min > x_max || y_min > y_max) return;

    // area is double the signed area of the triangle.
    int32_t area = determinant_2d(x2 - x0, y2 - y0, x1 - x0, y1 - y0);

    // If the triangle is degenerate or vertices are wound clockwise, draw
    // nothing.
    if (area <= 0) return;
    float inv_area = 1.0f / area;

    // Bias edges for the top-left rule.
    int32_t bias0 = edge_bias(x2 - x1, y2 - y1);
    int32_t bias1 = edge_bias(x0 - x2, y0 - y2);
    int32_t bias2 = edge_bias(x1 - x0, y1 - y0);

    // Divide attributes by W for perspective-correct interpolation.
    float inv_w0 = 1.0f / v0->clip_pos.w;
    float inv_w1 = 1.0f / v1->clip_pos.w;
    float inv_w2 = 1.0f / v2->clip_pos.w;
    Vec3 pos0 = vec3_mul(v0->world_pos, inv_w0);
    Vec3 pos1 = vec3_mul(v1->world_pos, inv_w1);
    Vec3 pos2 = vec3_mul(v2->world_pos, inv_w2);
    Vec2 tex0 = vec2_mul(v0->tex_coord, inv_w0);
    Vec2 tex1 = vec2_mul(v1->tex_coord, inv_w1);
    Vec2 tex2 = vec2_mul(v2->tex_coord, inv_w2);
    Vec3 normal0 = vec3_mul(v0->normal, inv_w0);
    Vec3 normal1 = vec3_mul(v1->normal, inv_w1);
    Vec3 normal2 = vec3_mul(v2->normal, inv_w2);
    // Z was already divided by W.
    float z0 = v0->clip_pos.z;
    float z1 = v1->clip_pos.z;
    float z2 = v2->clip_pos.z;

    // Derivatives of barycentric coordinates.
    float db0_dx = ((y2 - y1) << SUBPIXEL_BITS) * inv_area;
    float db0_dy = ((x1 - x2) << SUBPIXEL_BITS) * inv_area;
    float db1_dx = ((y0 - y2) << SUBPIXEL_BITS) * inv_area;
    float db1_dy = ((x2 - x0) << SUBPIXEL_BITS) * inv_area;
    float db2_dx = ((y1 - y0) << SUBPIXEL_BITS) * inv_area;
    float db2_dy = ((x0 - x1) << SUBPIXEL_BITS) * inv_area;

    // Derivatives of linear screen-space texture coordinates, S/W and T/W.
    float ds_inv_w_dx = db0_dx * tex0.x + db1_dx * tex1.x + db2_dx * tex2.x;
    float ds_inv_w_dy = db0_dy * tex0.x + db1_dy * tex1.x + db2_dy * tex2.x;
    float dt_inv_w_dx = db0_dx * tex0.y + db1_dx * tex1.y + db2_dx * tex2.y;
    float dt_inv_w_dy = db0_dy * tex0.y + db1_dy * tex1.y + db2_dy * tex2.y;

    // Derivatives of 1/W.
    float dinv_w_dx = db0_dx * inv_w0 + db1_dx * inv_w1 + db2_dx * inv_w2;
    float dinv_w_dy = db0_dy * inv_w0 + db1_dy * inv_w1 + db2_dy * inv_w2;

    Material *material = &materials[material_id];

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

            // Interpolate texture coordinates across the triangle.
            Vec3 world_pos = {
                (bary0 * pos0.x + bary1 * pos1.x + bary2 * pos2.x) / inv_w,
                (bary0 * pos0.y + bary1 * pos1.y + bary2 * pos2.y) / inv_w,
                (bary0 * pos0.z + bary1 * pos1.z + bary2 * pos2.z) / inv_w
            };
            Vec2 tex_coord = {
                (bary0 * tex0.x + bary1 * tex1.x + bary2 * tex2.x) / inv_w,
                (bary0 * tex0.y + bary1 * tex1.y + bary2 * tex2.y) / inv_w
            };
            Vec3 normal = {
                (bary0 * normal0.x + bary1 * normal1.x + bary2 * normal2.x) / inv_w,
                (bary0 * normal0.y + bary1 * normal1.y + bary2 * normal2.y) / inv_w,
                (bary0 * normal0.z + bary1 * normal1.z + bary2 * normal2.z) / inv_w
            };
            normal = vec3_normalize(normal);

            // Derivatives of texture coordinates.
            float ds_dx = (ds_inv_w_dx - tex_coord.x * dinv_w_dx) / inv_w;
            float ds_dy = (ds_inv_w_dy - tex_coord.x * dinv_w_dy) / inv_w;
            float dt_dx = (dt_inv_w_dx - tex_coord.y * dinv_w_dx) / inv_w;
            float dt_dy = (dt_inv_w_dy - tex_coord.y * dinv_w_dy) / inv_w;

            Vec4 color = pixel_shader(world_pos, tex_coord, normal, material, ds_dx, ds_dy, dt_dx, dt_dy);

            // Set the pixel if there is no alpha mask or alpha is
            // higher than the cutoff.
            if (!material->mask || color.w >= material->alpha_cutoff) {
                set_pixel(px, py, (Vec3){color.x, color.y, color.z});
                set_depth(px, py, z);
            }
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

void render_mesh(int mesh_id, int material_id) {
    Mesh *mesh = &meshes[mesh_id];

    // Transform vertices to homogeneous clip space.
    for (int i = 0; i < mesh->num_vertices; i++) {
        Vec3 *v = &vertex_positions[mesh->base_vertex + i];
        Vec3 *normal = &vertex_normals[mesh->base_vertex + i];
        ScreenVertex *sv = &screen_vertices[i];

        sv->clip_pos = mat4_vector_mul(object_to_clip, *v);
        sv->world_pos = to_vec3(mat4_vector_mul(object_to_world, *v));
        sv->tex_coord = vertex_tex_coords[mesh->base_vertex + i];
        sv->normal = vec3_normalize(mat3_vector_mul(normal_to_world, *normal));
    }

    for (int i = 0; i < mesh->num_triangles; i++) {
        ScreenVertex buffer[2][16];
        int index = 0;
        buffer[index][0] = screen_vertices[mesh->indices[i*3]];
        buffer[index][1] = screen_vertices[mesh->indices[i*3+1]];
        buffer[index][2] = screen_vertices[mesh->indices[i*3+2]];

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
        int base_index = arrlen(clip_vertices);
        for (int j = 0; j < num_vertices; j++) {
            ScreenVertex *sv = &polygon[j];

            // Perspective divide.
            sv->clip_pos.x /= sv->clip_pos.w;
            sv->clip_pos.y /= sv->clip_pos.w;
            sv->clip_pos.z /= sv->clip_pos.w;

            ndc_to_screen(sv->clip_pos.x, sv->clip_pos.y, &sv->screen_x, &sv->screen_y);
            arrput(clip_vertices, *sv);
        }

        // Append the polygon indices to the list.
        for (int j = 2; j < num_vertices; j++) {
            arrput(clip_indices, base_index);
            arrput(clip_indices, base_index+j-1);
            arrput(clip_indices, base_index+j);
            arrput(clip_materials, material_id);
        }
    }
}

void render_model(int model_id) {
    Model *model = &models[model_id];

    for (int i = 0; i < model->num_meshes; i++) {
        render_mesh(model->meshes[i], model->materials[i]);
    }
}

void render_scene(void) {
    arrsetlen(clip_vertices, 0);
    arrsetlen(clip_indices, 0);
    arrsetlen(clip_materials, 0);

    SceneNode *stack[256];
    int stack_count = 1;
    stack[0] = &scene_nodes[0];

    while (stack_count) {
        SceneNode *node = stack[--stack_count];

        if (node->model >= 0) {
            memcpy(object_to_world, node->transform, sizeof(object_to_world));
            matrix_mul(world_to_camera, object_to_world, object_to_camera);
            matrix_mul(camera_to_clip, object_to_camera, object_to_clip);
            mat4_upper_3x3_inverse_transpose(object_to_world, normal_to_world);
            render_model(node->model);
        }

        if (node->child >= 0) {
            SceneNode *child = &scene_nodes[node->child];
            stack[stack_count++] = child;

            while (child->next_sibling >= 0) {
                child = &scene_nodes[child->next_sibling];
                stack[stack_count++] = child;
            }
        }
    }
}

void create_texture(Texture *texture, int width, int height, uint8_t *data) {
    assert(width > 0 && height > 0);
    assert(is_power_of_two(width) && is_power_of_two(height));
    texture->width[0] = width;
    texture->height[0] = height;
    texture->offset[0] = 0;
    texture->num_mip_levels = 1;

    int size = width * height * 4 / 3;
    texture->data = malloc(size * sizeof(*texture->data));
    for (int i = 0; i < width * height; i++) {
        Vec4 *color = &texture->data[i];
        color->x = srgb_to_linear(data[i*4] / 255.0f);
        color->y = srgb_to_linear(data[i*4+1] / 255.0f);
        color->z = srgb_to_linear(data[i*4+2] / 255.0f);
        color->w = data[i*4+3] / 255.0f;
    }

    // Generate mipmaps.
    Vec4 *prev_level_data = texture->data;
    while (width > 1 || height > 1) {
        assert(texture->num_mip_levels < MAX_MIP_LEVELS);
        int prev_width = width;
        int prev_height = height;
        Vec4 *current_level_data = &prev_level_data[width*height];
        if (width > 1) width /= 2;
        if (height > 1) height /= 2;

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int x0 = prev_width > 1 ? x * 2 : 0;
                int x1 = prev_width > 1 ? x0 + 1 : 0;
                int y0 = prev_height > 1 ? y * 2 : 0;
                int y1 = prev_height > 1 ? y0 + 1 : 0;

                Vec4 avg = prev_level_data[y0 * prev_width + x0];
                avg = vec4_add(avg, prev_level_data[y0 * prev_width + x1]);
                avg = vec4_add(avg, prev_level_data[y1 * prev_width + x0]);
                avg = vec4_add(avg, prev_level_data[y1 * prev_width + x1]);

                current_level_data[y * width + x] = vec4_mul(avg, 0.25f);
            }
        }

        texture->width[texture->num_mip_levels] = width;
        texture->height[texture->num_mip_levels] = height;
        texture->offset[texture->num_mip_levels] = current_level_data - texture->data;
        prev_level_data = current_level_data;
        texture->num_mip_levels++;
    }
}

SceneNode *create_scene_node(cgltf_node *gltf_node, cgltf_data *data, NodeEntry **node_map) {
    SceneNode *node = arraddnptr(scene_nodes, 1);
    hmput(*node_map, gltf_node, num_scene_nodes++);
    if (gltf_node) {
        node->model = gltf_node->mesh ? gltf_node->mesh - data->meshes : -1;
        cgltf_node_transform_world(gltf_node, node->transform);
        // GLTF uses column-major matrices, so we transpose it.
        matrix_transpose(node->transform);
    } else {
        node->model = -1;
    }
    node->child = -1;
    node->next_sibling = -1;

    return node;
}

void scene_node_append_child(int parent_id, int child_id) {
    SceneNode *node = &scene_nodes[parent_id];
    if (node->child < 0) {
        node->child = child_id;
    } else {
        SceneNode *child = &scene_nodes[node->child];
        while (child->next_sibling >= 0) {
            child = &scene_nodes[child->next_sibling];
        }
        child->next_sibling = child_id;
    }
}

void load_gltf(const char *path) {
    cgltf_options options = {0};
    cgltf_data *data = NULL;
    cgltf_result result = cgltf_parse_file(&options, path, &data);
    if (result != cgltf_result_success) {
        fprintf(stderr, "Failed to parse GLTF file: '%s'", path);
        exit(1);
    }

    result = cgltf_load_buffers(&options, data, path);
    if (result != cgltf_result_success) {
        fprintf(stderr, "Failed to load GLTF buffers: '%s'", path);
        exit(1);
    }

    TextureEntry *texture_table = NULL;
    int num_textures = arrlen(textures);
    MaterialEntry *material_table = NULL;
    int num_materials = arrlen(materials);

    // Load models/meshes.
    // What we call a "model" GLTF calls a "mesh". What we call a "mesh" GLTF
    // calls a "primitive".
    for (size_t model_index = 0; model_index < data->meshes_count; model_index++) {
        Model *model = arraddnptr(models, 1);
        cgltf_mesh *gltf_mesh = &data->meshes[model_index];
        model->num_meshes = gltf_mesh->primitives_count;
        model->meshes = malloc(model->num_meshes * sizeof(*model->meshes));
        model->materials = malloc(model->num_meshes * sizeof(*model->materials));

        for (size_t mesh_index = 0; mesh_index < gltf_mesh->primitives_count; mesh_index++) {
            model->meshes[mesh_index] = arrlen(meshes);
            model->materials[mesh_index] = -1;

            cgltf_primitive *primitive = &gltf_mesh->primitives[mesh_index];
            assert(primitive->type == cgltf_primitive_type_triangles);
            assert(primitive->indices);

            Mesh *mesh = arraddnptr(meshes, 1);
            mesh->base_vertex = vertex_buffer_count;
            mesh->num_vertices = 0;
            mesh->num_triangles = primitive->indices->count / 3;
            mesh->indices = malloc(primitive->indices->count * sizeof(*mesh->indices));

            // Load vertex attributes.
            for (size_t i = 0; i < primitive->attributes_count; i++) {
                cgltf_attribute *attr = &primitive->attributes[i];

                if (attr->type == cgltf_attribute_type_position) {
                    for (size_t j = 0; j < attr->data->count; j++) {
                        Vec3 *position = &vertex_positions[mesh->base_vertex + j];
                        cgltf_accessor_read_float(attr->data, j, (float *)position, 3);
                        mesh->num_vertices++;
                    }
                } else if (attr->type == cgltf_attribute_type_texcoord && attr->index == 0) {
                    for (size_t j = 0; j < attr->data->count; j++) {
                        Vec2 *tex_coord = &vertex_tex_coords[mesh->base_vertex + j];
                        cgltf_accessor_read_float(attr->data, j, (float *)tex_coord, 2);
                    }
                } else if (attr->type == cgltf_attribute_type_normal) {
                    for (size_t j = 0; j < attr->data->count; j++) {
                        Vec3 *normal = &vertex_normals[mesh->base_vertex + j];
                        cgltf_accessor_read_float(attr->data, j, (float *)normal, 3);
                    }
                }
            }

            vertex_buffer_count += mesh->num_vertices;
            assert(vertex_buffer_count <= MAX_VERTICES);

            // Load indices.
            for (size_t i = 0; i < primitive->indices->count; i++) {
                cgltf_accessor_read_uint(primitive->indices, i, (cgltf_uint *)&mesh->indices[i], 1);
            }

            // Determine texture and material ids for the primitive.
            if (primitive->material && primitive->material->has_pbr_metallic_roughness) {
                cgltf_texture *texture = primitive->material->pbr_metallic_roughness.base_color_texture.texture;
                assert(texture && texture->image);
                cgltf_image *image = texture->image;
                bool mask = primitive->material->alpha_mode == cgltf_alpha_mode_mask;
                float alpha_cutoff = mask ? primitive->material->alpha_cutoff : 0.0f;
                if (!image->buffer_view) {
                    fprintf(stderr, "The GLTF file '%s' appears to use URIs. We only support the binary formats\n", path);
                    exit(1);
                }
                if (hmgeti(texture_table, image) < 0) {
                    hmput(texture_table, image, num_textures++);
                    arraddnptr(textures, 1);
                }

                Material material = {
                    .base_color = hmget(texture_table, image),
                    .alpha_cutoff = alpha_cutoff,
                    .mask = mask
                };
                if (hmgeti(material_table, material) < 0) {
                    hmput(material_table, material, num_materials++);
                    arraddnptr(materials, 1);
                }
                model->materials[mesh_index] = hmget(material_table, material);
            }
        }
    }

    // Load textures.
    for (int i = 0; i < hmlen(texture_table); i++) {
        cgltf_image *image = texture_table[i].key;
        int texture_id = texture_table[i].value;
        uint8_t *raw_image = (uint8_t *)image->buffer_view->buffer->data + image->buffer_view->offset;

        int width, height;
        uint8_t *texture_data = stbi_load_from_memory(raw_image, image->buffer_view->size, &width, &height, NULL, 4);
        if (texture_data) {
            create_texture(&textures[texture_id], width, height, texture_data);
            stbi_image_free(texture_data);
        } else {
            fprintf(stderr, "Failed to decode texture data for '%s'\n", path);
            exit(1);
        }
    }

    // Load materials.
    for (int i = 0; i < hmlen(material_table); i++) {
        int id = material_table[i].value;
        materials[id] = material_table[i].key;
    }

    // Load scene.
    assert(data->scenes_count == 1);
    cgltf_scene *scene = &data->scenes[0];
    NodeEntry *node_map = NULL;
    create_scene_node(NULL, data, &node_map);

    cgltf_node *stack[256];
    int stack_count = 0;
    for (size_t i = scene->nodes_count; i > 0; i--) {
        stack[stack_count++] = scene->nodes[i-1];
    }

    while (stack_count) {
        cgltf_node *gltf_node = stack[--stack_count];
        SceneNode *node = create_scene_node(gltf_node, data, &node_map);

        int parent_id = gltf_node->parent ? hmget(node_map, gltf_node->parent) : 0;
        int child_id = node - scene_nodes;
        scene_node_append_child(parent_id, child_id);

        for (size_t i = gltf_node->children_count; i > 0; i--) {
            cgltf_node *gltf_child = gltf_node->children[i-1];
            stack[stack_count++] = gltf_child;
        }
    }

    cgltf_free(data);
}

int worker_thread_proc(void *data) {
    (void)data;

    while (1) {
        SDL_WaitSemaphore(worker_semaphore);
        if (atomic_load(&worker_quit)) break;

        while (1) {
            int tile_index = atomic_fetch_add(&next_tile_index, 1);
            if (tile_index >= NUM_TILES) break;

            int tile_x = (tile_index % FB_WIDTH_TILES) * TILE_WIDTH;
            int tile_y = (tile_index / FB_WIDTH_TILES) * TILE_WIDTH;
            int current_num_triangles = tile_triangle_count[tile_index];
            int base_index = tile_indices_offset[tile_index];

            for (int i = 0; i < current_num_triangles; i++) {
                int tri = tile_indices[base_index + i];
                int i0 = clip_indices[tri*3];
                int i1 = clip_indices[tri*3+1];
                int i2 = clip_indices[tri*3+2];
                draw_triangle(tile_x, tile_y, &clip_vertices[i0], &clip_vertices[i1], &clip_vertices[i2], clip_materials[tri]);
            }
        }

        SDL_SignalSemaphore(done_semaphore);
    }

    return 0;
}

int main(void) {
    SDL_Init(SDL_INIT_VIDEO);

    int window_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    SDL_Window *window = SDL_CreateWindow("Threading", WINDOW_WIDTH, WINDOW_HEIGHT, window_flags);
    SDL_Renderer *renderer = SDL_CreateRenderer(window, NULL);
    SDL_SetRenderVSync(renderer, 1);

    SDL_Texture *texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, FB_WIDTH, FB_HEIGHT);
    SDL_SetTextureScaleMode(texture, SDL_SCALEMODE_NEAREST);

    // Create a default material/texture.
    Texture *default_texture = arraddnptr(textures, 1);
    Material *default_material = arraddnptr(materials, 1);

    int width = 256;
    int height = 256;
    uint32_t *checker_data = malloc(width * height * sizeof(*checker_data));
    for (int i = 0; i < width*height; i++) {
        int x = i % width;
        int y = i / width;
        checker_data[i] = (x/16 % 2) != (y/16 % 2) ? 0xffeeeeee : 0xff333333;
    }
    create_texture(default_texture, width, height, (uint8_t *)checker_data);
    memset(default_material, 0, sizeof(*default_material));

    load_gltf("assets/sponza.glb");

    // Camera parameters.
    float aspect = (float)FB_WIDTH / FB_HEIGHT;
    float fov_y = PI / 4;
    float near = 0.1f;
    float far = 50.0f;
    float camera_pitch = 0;
    float camera_yaw = PI / 2;
    camera_pos = (Vec3){0, 1, 0};
    bool camera_input = false;

    // Lighting parameters.
    ambient_light = (Vec3){0.05f, 0.05f, 0.06f};

    PointLight *light;

    light = &lights[num_lights++];
    light->position = (Vec3){0, 25, 0};
    light->color = (Vec3){1.0f, 1.0f, 0.8f};
    light->intensity = 100.0f;

    light = &lights[num_lights++];
    light->position = (Vec3){-4.0f, 2.0f, 0.0f};
    light->color = (Vec3){1.0f, 1.0f, 1.0f};
    light->intensity = 3.0f;

    light = &lights[num_lights++];
    light->position = (Vec3){4.0f, 1.5f, 0.0f};
    light->color = (Vec3){1.0f, 1.0f, 1.0f};
    light->intensity = 3.0f;

    arrsetcap(clip_vertices, 1<<20);
    arrsetcap(clip_indices, 1<<22);
    arrsetcap(clip_materials, 1<<20);
    arrsetcap(tile_indices, 1<<24);

    // Start worker threads.
    worker_semaphore = SDL_CreateSemaphore(0);
    done_semaphore = SDL_CreateSemaphore(0);
    int num_threads = SDL_GetNumLogicalCPUCores();
    SDL_Thread **threads = malloc(num_threads * sizeof(*threads));
    for (int i = 0; i < num_threads; i++) {
        threads[i] = SDL_CreateThread(worker_thread_proc, NULL, NULL);
    }

    // Fill linear -> sRGB lookup table.
    for (int i = 0; i < 256; i++) {
        linear_to_srgb_table[i] = linear_to_srgb(i / 255.0f) * 255.0f + 0.5f;
    }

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

        PROFILE_START_FRAME();
        PROFILE_START(clear);

        // Clear buffers.
        Vec3 clear_color = {0.53f, 0.71f, 0.93f};
        for (int i = 0; i < FB_PADDED_WIDTH*FB_PADDED_HEIGHT; i++) {
            frame_buffer[i] = clear_color;
            depth_buffer[i] = 1.0f;
        }

        PROFILE_END(clear);
        PROFILE_START(project_and_clip);

        // Set up matrices.
        matrix_load_identity(world_to_camera);
        matrix_mul_translate(world_to_camera, vec3_mul(camera_pos, -1));
        matrix_mul_rotate_y(world_to_camera, -camera_yaw);
        matrix_mul_rotate_x(world_to_camera, -camera_pitch);

        matrix_load_perspective(camera_to_clip, aspect, fov_y, near, far);

        render_scene();

        PROFILE_END(project_and_clip);
        PROFILE_START(triangle_bin);

        // Count the number of triangles overlapping each tile.
        int num_triangles = arrlen(clip_indices) / 3;
        memset(tile_triangle_count, 0, sizeof(tile_triangle_count));

        for (int i = 0; i < num_triangles; i++) {
            int32_t tx0, ty0, tx1, ty1;
            get_triangle_tile_bounding_rect(clip_indices[i*3], clip_indices[i*3+1], clip_indices[i*3+2], &tx0, &ty0, &tx1, &ty1);

            for (int32_t y = ty0; y <= ty1; y++) {
                for (int32_t x = tx0; x <= tx1; x++) {
                    tile_triangle_count[y * FB_WIDTH_TILES + x]++;
                }
            }
        }

        // Calculate the offset for each tile's triangle list.
        tile_indices_offset[0] = 0;
        for (int i = 0; i < NUM_TILES; i++) {
            tile_indices_offset[i+1] = tile_indices_offset[i] + tile_triangle_count[i];
        }

        // Copy indices to the tile triangle lists.
        arrsetlen(tile_indices, tile_indices_offset[NUM_TILES]);
        memcpy(tile_cursors, tile_indices_offset, sizeof(tile_cursors));
        for (int i = 0; i < num_triangles; i++) {
            int32_t tx0, ty0, tx1, ty1;
            get_triangle_tile_bounding_rect(clip_indices[i*3], clip_indices[i*3+1], clip_indices[i*3+2], &tx0, &ty0, &tx1, &ty1);

            for (int32_t y = ty0; y <= ty1; y++) {
                for (int32_t x = tx0; x <= tx1; x++) {
                    tile_indices[tile_cursors[y * FB_WIDTH_TILES + x]++] = i;
                }
            }
        }

        PROFILE_END(triangle_bin);
        PROFILE_START(rasterize);

        // Signal worker threads to start rasterizing.
        atomic_store(&next_tile_index, 0);
        for (int i = 0; i < num_threads; i++) {
            SDL_SignalSemaphore(worker_semaphore);
        }
        for (int i = 0; i < num_threads; i++) {
            SDL_WaitSemaphore(done_semaphore);
        }

        PROFILE_END(rasterize);
        PROFILE_START(postprocess);

        // Apply tone mapping and gamma correction.
        for (int y = 0; y < FB_HEIGHT; y++) {
            for (int x = 0; x < FB_WIDTH; x++) {
                int si = y * FB_PADDED_WIDTH + x;
                int di = y * FB_WIDTH + x;
                out_frame_buffer[di] = (RGB){
                    linear_to_srgb_lookup(hdr_to_sdr(frame_buffer[si].x)),
                    linear_to_srgb_lookup(hdr_to_sdr(frame_buffer[si].y)),
                    linear_to_srgb_lookup(hdr_to_sdr(frame_buffer[si].z))
                };
            }
        }

        PROFILE_END(postprocess);
        PROFILE_END_FRAME();

        // Present the frame buffer to the display.
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
        SDL_RenderClear(renderer);
        SDL_UpdateTexture(texture, NULL, out_frame_buffer, FB_WIDTH * sizeof(*out_frame_buffer));
        SDL_FRect src_rect = {0, 0, FB_WIDTH, FB_HEIGHT};
        SDL_RenderTexture(renderer, texture, &src_rect, NULL);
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
    // Shut down worker threads.
    atomic_store(&worker_quit, 1);
    for (int i = 0; i < num_threads; i++) {
        SDL_SignalSemaphore(worker_semaphore);
    }
    for (int i = 0; i < num_threads; i++) {
        SDL_WaitThread(threads[i], NULL);
    }

    return 0;
}
