#include <immintrin.h>
#include <stdbool.h>
#include <stdint.h>
#include <SDL3/SDL.h>
#include <math.h>
#include <float.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdatomic.h>
#include <stdalign.h>
#include <cgltf.h>
#include <stb_ds.h>
#include <stb_image.h>
#include <avx_mathfun.h>

#define PROFILE 0
#include "profile.h"

#define FB_WIDTH                1920
#define FB_HEIGHT               1080
#define WINDOW_WIDTH            1920
#define WINDOW_HEIGHT           1080
#define SUBPIXEL_BITS           4
#define SUBPIXELS               (1 << SUBPIXEL_BITS)

#define TILE_WIDTH              32
#define TILE_SIZE               (TILE_WIDTH * TILE_WIDTH)
#define TILE_WIDTH_SUBPIXELS    (TILE_WIDTH * SUBPIXELS)
#define FB_WIDTH_TILES          ((FB_WIDTH + (TILE_WIDTH-1)) / TILE_WIDTH)
#define FB_HEIGHT_TILES         ((FB_HEIGHT + (TILE_WIDTH-1)) / TILE_WIDTH)
#define NUM_TILES               (FB_WIDTH_TILES * FB_HEIGHT_TILES)
#define FB_PADDED_WIDTH         (FB_WIDTH_TILES * TILE_WIDTH)
#define FB_PADDED_HEIGHT        (FB_HEIGHT_TILES * TILE_WIDTH)

#define MAX_MIP_LEVELS          16
#define MAX_VERTICES            (1<<20)
#define MAX_LIGHTS              8

#define CACHE_LINE_SIZE         64

#define PI 3.1415927f

#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define SWAP(T, x, y) do {T m__temp = (x); (x) = (y); (y) = m__temp;} while (0)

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
    float m[16];
} Mat4;

typedef union {
    struct { __m256 x, y; };
    struct { float fx[8], fy[8]; };
} Vec2_8;

typedef union {
    struct { __m256 x, y, z; };
    struct { float fx[8], fy[8], fz[8]; };
} Vec3_8;

typedef union {
    struct { __m256 x, y, z, w; };
    struct { float fx[8], fy[8], fz[8], fw[8]; };
    __m256 v[4];
} Vec4_8;

typedef struct {
    __m256 m[9];
} Mat3_8;

typedef struct {
    __m256 m[16];
} Mat4_8;

typedef struct {
    alignas(32) float pos_x[MAX_VERTICES];
    alignas(32) float pos_y[MAX_VERTICES];
    alignas(32) float pos_z[MAX_VERTICES];
    alignas(32) float tex_coord_s[MAX_VERTICES];
    alignas(32) float tex_coord_t[MAX_VERTICES];
    alignas(32) float normal_x[MAX_VERTICES];
    alignas(32) float normal_y[MAX_VERTICES];
    alignas(32) float normal_z[MAX_VERTICES];
    int count;
} VertexBuffer;

typedef struct {
    alignas(32) float clip_pos_x[MAX_VERTICES];
    alignas(32) float clip_pos_y[MAX_VERTICES];
    alignas(32) float clip_pos_z[MAX_VERTICES];
    alignas(32) float clip_pos_w[MAX_VERTICES];
    alignas(32) float clip_pos_inv_w[MAX_VERTICES];
    Vec3 world_pos[MAX_VERTICES];
    Vec2 tex_coord[MAX_VERTICES];
    Vec3 normal[MAX_VERTICES];
    uint8_t out_code[MAX_VERTICES];
} ClipAttribs;

typedef struct {
    int base_vertex;
    int num_vertices;
    int num_triangles;
    int *indices;
    Vec3 aabb_center;
} Mesh;

typedef struct {
    int num_mip_levels;
    int width[MAX_MIP_LEVELS];
    int height[MAX_MIP_LEVELS];
    int offset[MAX_MIP_LEVELS];
    uint32_t *data;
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

typedef struct {
    int id;
    int mesh;
    int material;
    float distance_to_camera;
} DrawCall;

enum {
    PASS_DEPTH,
    PASS_SHADING
};

alignas(CACHE_LINE_SIZE) float frame_buffer[FB_PADDED_WIDTH*FB_PADDED_HEIGHT*3];
alignas(CACHE_LINE_SIZE) float depth_buffer[FB_PADDED_WIDTH*FB_PADDED_HEIGHT];
alignas(32) uint8_t out_frame_buffer[FB_PADDED_WIDTH*FB_PADDED_HEIGHT*4];

float object_to_world[16];
float object_to_camera[16];
float object_to_clip[16];
float world_to_camera[16];
float camera_to_clip[16];
float normal_to_world[9];
Mat4_8 object_to_world8;
Mat4_8 object_to_clip8;
Mat3_8 normal_to_world8;

DrawCall *draw_calls;
Mat4 *draw_transforms;

VertexBuffer vertex_buffer;
int *clip_indices;
int *clip_materials;
int tile_triangle_count[NUM_TILES];
int tile_indices_offset[NUM_TILES + 1];
int tile_cursors[NUM_TILES];
int *tile_indices;

ClipAttribs transform_attribs;
ClipAttribs clip_attribs;
alignas(32) int32_t screen_x[MAX_VERTICES];
alignas(32) int32_t screen_y[MAX_VERTICES];
int num_clip_vertices;

Mesh *meshes;
Texture *textures;
Material *materials;
Model *models;
SceneNode *scene_nodes;
int num_scene_nodes;
PointLight lights[MAX_LIGHTS];
int num_lights;
Vec3 ambient_light;
float camera_pitch;
float camera_yaw;
Vec3 camera_pos;
Vec3 camera_right;
Vec3 camera_forward;

// sRGB values must be 4 bytes for AVX2 gather.
int linear_to_srgb_table[256];
float srgb_to_linear_table[256];

int num_threads;
SDL_Semaphore *worker_semaphore;
SDL_Semaphore *done_semaphore;
atomic_int next_tile_index;
atomic_bool worker_quit;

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

Vec2_8 vec2_8_mul(Vec2_8 v0, __m256 f) {
    return (Vec2_8){
        .x = _mm256_mul_ps(v0.x, f),
        .y = _mm256_mul_ps(v0.y, f)
    };
}

Vec3_8 vec3_8_add(Vec3_8 v0, Vec3_8 v1) {
    return (Vec3_8){
        .x = _mm256_add_ps(v0.x, v1.x),
        .y = _mm256_add_ps(v0.y, v1.y),
        .z = _mm256_add_ps(v0.z, v1.z)
    };
}

Vec3_8 vec3_8_sub(Vec3_8 v0, Vec3_8 v1) {
    return (Vec3_8){
        .x = _mm256_sub_ps(v0.x, v1.x),
        .y = _mm256_sub_ps(v0.y, v1.y),
        .z = _mm256_sub_ps(v0.z, v1.z)
    };
}

Vec3_8 vec3_8_mul(Vec3_8 v0, __m256 f) {
    return (Vec3_8){
        .x = _mm256_mul_ps(v0.x, f),
        .y = _mm256_mul_ps(v0.y, f),
        .z = _mm256_mul_ps(v0.z, f)
    };
}

Vec3_8 vec3_8_mul3(Vec3_8 v0, Vec3_8 v1) {
    return (Vec3_8){
        .x = _mm256_mul_ps(v0.x, v1.x),
        .y = _mm256_mul_ps(v0.y, v1.y),
        .z = _mm256_mul_ps(v0.z, v1.z)
    };
}

__m256 vec3_8_dot(Vec3_8 v0, Vec3_8 v1) {
    return _mm256_fmadd_ps(v0.x, v1.x,
           _mm256_fmadd_ps(v0.y, v1.y,
           _mm256_mul_ps(v0.z, v1.z)));
}

Vec3_8 vec3_8_normalize(Vec3_8 v) {
    __m256 len2 = vec3_8_dot(v, v);
    __m256 inv_len = _mm256_rsqrt_ps(len2);
    return (Vec3_8){
        .x = _mm256_mul_ps(v.x, inv_len),
        .y = _mm256_mul_ps(v.y, inv_len),
        .z = _mm256_mul_ps(v.z, inv_len)
    };
}

Vec2_8 to_vec2_8(Vec2 v) {
    return (Vec2_8){
        .x = _mm256_set1_ps(v.x),
        .y = _mm256_set1_ps(v.y)
    };
}

Vec3_8 to_vec3_8(Vec3 v) {
    return (Vec3_8){
        .x = _mm256_set1_ps(v.x),
        .y = _mm256_set1_ps(v.y),
        .z = _mm256_set1_ps(v.z)
    };
}

Vec3_8 vec4_8_to_3_8(Vec4_8 v) {
    return (Vec3_8){.x = v.x, .y = v.y, .z = v.z};
}

Mat3_8 to_mat3_8(float *m) {
    return (Mat3_8){{
        _mm256_set1_ps(m[0]), _mm256_set1_ps(m[1]), _mm256_set1_ps(m[2]),
        _mm256_set1_ps(m[3]), _mm256_set1_ps(m[4]), _mm256_set1_ps(m[5]),
        _mm256_set1_ps(m[6]), _mm256_set1_ps(m[7]), _mm256_set1_ps(m[8])
    }};
}

Mat4_8 to_mat4_8(float *m) {
    return (Mat4_8){{
        _mm256_set1_ps(m[0]), _mm256_set1_ps(m[1]), _mm256_set1_ps(m[2]), _mm256_set1_ps(m[3]),
        _mm256_set1_ps(m[4]), _mm256_set1_ps(m[5]), _mm256_set1_ps(m[6]), _mm256_set1_ps(m[7]),
        _mm256_set1_ps(m[8]), _mm256_set1_ps(m[9]), _mm256_set1_ps(m[10]), _mm256_set1_ps(m[11]),
        _mm256_set1_ps(m[12]), _mm256_set1_ps(m[13]), _mm256_set1_ps(m[14]), _mm256_set1_ps(m[15])
    }};
}

__m256 mm256_log2_ps(__m256 x) {
    return _mm256_div_ps(log256_ps(x), _mm256_set1_ps(0.6931471805599453f));
}

__m256 mm256_pow_ps(__m256 x, __m256 y) {
    __m256 result = exp256_ps(_mm256_mul_ps(y, log256_ps(x)));
    __m256 mask = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
    return _mm256_and_ps(mask, result);
}

__m256 interpolate_8(__m256 a0, __m256 a1, __m256 a2, __m256 bary0, __m256 bary1, __m256 bary2) {
    return _mm256_fmadd_ps(bary0, a0, _mm256_fmadd_ps(bary1, a1, _mm256_mul_ps(bary2, a2)));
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

Vec3_8 mat3_8_vector_mul(Mat3_8 *m, Vec3_8 v) {
    return (Vec3_8){
        .x = _mm256_fmadd_ps(m->m[0], v.x,
             _mm256_fmadd_ps(m->m[1], v.y,
               _mm256_mul_ps(m->m[2], v.z))),
        .y = _mm256_fmadd_ps(m->m[3], v.x,
             _mm256_fmadd_ps(m->m[4], v.y,
               _mm256_mul_ps(m->m[5], v.z))),
        .z = _mm256_fmadd_ps(m->m[6], v.x,
             _mm256_fmadd_ps(m->m[7], v.y,
               _mm256_mul_ps(m->m[8], v.z)))
    };
}

Vec4_8 mat4_8_vector_mul(Mat4_8 *m, Vec3_8 v) {
    return (Vec4_8){
        .x = _mm256_fmadd_ps(m->m[0], v.x,
             _mm256_fmadd_ps(m->m[1], v.y,
             _mm256_fmadd_ps(m->m[2], v.z,
                             m->m[3]))),
        .y = _mm256_fmadd_ps(m->m[4], v.x,
             _mm256_fmadd_ps(m->m[5], v.y,
             _mm256_fmadd_ps(m->m[6], v.z,
                             m->m[7]))),
        .z = _mm256_fmadd_ps(m->m[8], v.x,
             _mm256_fmadd_ps(m->m[9], v.y,
             _mm256_fmadd_ps(m->m[10], v.z,
                             m->m[11]))),
        .w = _mm256_fmadd_ps(m->m[12], v.x,
             _mm256_fmadd_ps(m->m[13], v.y,
             _mm256_fmadd_ps(m->m[14], v.z,
                             m->m[15])))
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

int create_clip_vertex(int si) {
    assert(num_clip_vertices < MAX_VERTICES);
    int di = num_clip_vertices++;
    ClipAttribs *src = &transform_attribs;
    ClipAttribs *dest = &clip_attribs;

    dest->clip_pos_x[di] = src->clip_pos_x[si];
    dest->clip_pos_y[di] = src->clip_pos_y[si];
    dest->clip_pos_z[di] = src->clip_pos_z[si];
    dest->clip_pos_w[di] = src->clip_pos_w[si];
    dest->world_pos[di] = src->world_pos[si];
    dest->tex_coord[di] = src->tex_coord[si];
    dest->normal[di] = src->normal[si];

    return di;
}

int create_clip_vertex_lerp(int si0, int si1, float t) {
    assert(num_clip_vertices < MAX_VERTICES);
    float inv_t = 1.0f - t;
    int di = num_clip_vertices++;
    ClipAttribs *a = &clip_attribs;

    a->clip_pos_x[di] = inv_t * a->clip_pos_x[si0] + t * a->clip_pos_x[si1];
    a->clip_pos_y[di] = inv_t * a->clip_pos_y[si0] + t * a->clip_pos_y[si1];
    a->clip_pos_z[di] = inv_t * a->clip_pos_z[si0] + t * a->clip_pos_z[si1];
    a->clip_pos_w[di] = inv_t * a->clip_pos_w[si0] + t * a->clip_pos_w[si1];
    a->world_pos[di] = (Vec3){
        inv_t * a->world_pos[si0].x + t * a->world_pos[si1].x,
        inv_t * a->world_pos[si0].y + t * a->world_pos[si1].y,
        inv_t * a->world_pos[si0].z + t * a->world_pos[si1].z
    };
    a->tex_coord[di] = (Vec2){
        inv_t * a->tex_coord[si0].x + t * a->tex_coord[si1].x,
        inv_t * a->tex_coord[si0].y + t * a->tex_coord[si1].y
    };
    a->normal[di] = (Vec3){
        inv_t * a->normal[si0].x + t * a->normal[si1].x,
        inv_t * a->normal[si0].y + t * a->normal[si1].y,
        inv_t * a->normal[si0].z + t * a->normal[si1].z
    };

    return di;
}

float linear_to_srgb(float x) {
    return x <= 0.0031308f ?
        x * 12.92f :
        1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

float srgb_to_linear(float x) {
    return x <= 0.04045f ?
        x / 12.92f :
        powf((x + 0.055f) / 1.055f, 2.4f);
}

__m256i linear_to_srgb_lookup(__m256 x) {
    __m256i index = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(255.0f)));
    return _mm256_i32gather_epi32(linear_to_srgb_table, index, 4);
}

__m256 srgb_to_linear_lookup(__m256 x) {
    return _mm256_i32gather_ps(srgb_to_linear, x, 4);
}

uint32_t morton_encode(uint32_t x, uint32_t y) {
    assert(x <= 0xffff && y <= 0xffff);

    x = (x | (x << 8)) & 0x00ff00ff;
    x = (x | (x << 4)) & 0x0f0f0f0f;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;

    y = (y | (y << 8)) & 0x00ff00ff;
    y = (y | (y << 4)) & 0x0f0f0f0f;
    y = (y | (y << 2)) & 0x33333333;
    y = (y | (y << 1)) & 0x55555555;

    return x | (y << 1);
}

__m256i morton_encode_8(__m256i x, __m256i y) {
    __m256i m0 = _mm256_set1_epi32(0x00ff00ff);
    __m256i m1 = _mm256_set1_epi32(0x0f0f0f0f);
    __m256i m2 = _mm256_set1_epi32(0x33333333);
    __m256i m3 = _mm256_set1_epi32(0x55555555);

    x = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 8)), m0);
    x = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 4)), m1);
    x = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 2)), m2);
    x = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 1)), m3);

    y = _mm256_and_si256(_mm256_or_si256(y, _mm256_slli_epi32(y, 8)), m0);
    y = _mm256_and_si256(_mm256_or_si256(y, _mm256_slli_epi32(y, 4)), m1);
    y = _mm256_and_si256(_mm256_or_si256(y, _mm256_slli_epi32(y, 2)), m2);
    y = _mm256_and_si256(_mm256_or_si256(y, _mm256_slli_epi32(y, 1)), m3);

    return _mm256_or_si256(x, _mm256_slli_epi32(y, 1));
}

int is_power_of_two(int x) {
    return x > 0 ? (x & (x - 1)) == 0 : x == 0;
}

void get_triangle_tile_bounding_rect(int i0, int i1, int i2, int32_t *tx0, int32_t *ty0, int32_t *tx1, int32_t *ty1) {
    int32_t x0 = screen_x[i0];
    int32_t y0 = screen_y[i0];
    int32_t x1 = screen_x[i1];
    int32_t y1 = screen_y[i1];
    int32_t x2 = screen_x[i2];
    int32_t y2 = screen_y[i2];
    *tx0 = MIN(x0, MIN(x1, x2)) / TILE_WIDTH_SUBPIXELS;
    *tx1 = MAX(x0, MAX(x1, x2)) / TILE_WIDTH_SUBPIXELS;
    *ty0 = MIN(y0, MIN(y1, y2)) / TILE_WIDTH_SUBPIXELS;
    *ty1 = MAX(y0, MAX(y1, y2)) / TILE_WIDTH_SUBPIXELS;
    if (*tx0 < 0) *tx0 = 0;
    if (*tx1 >= FB_WIDTH_TILES) *tx1 = FB_WIDTH_TILES - 1;
    if (*ty0 < 0) *ty0 = 0;
    if (*ty1 >= FB_HEIGHT_TILES) *ty1 = FB_HEIGHT_TILES - 1;
}

Vec4_8 texture_decode(Texture *texture, __m256i offset) {
    // Gather RGBA8888 sRGB-encoded values.
    __m256i srgb = _mm256_i32gather_epi32(texture->data, offset, 4);

    // Shift R/G/B/A components into place.
    __m256i mask = _mm256_set1_epi32(0xff);
    __m256i r = _mm256_and_si256(srgb, mask);
    __m256i g = _mm256_and_si256(_mm256_srli_epi32(srgb, 8), mask);
    __m256i b = _mm256_and_si256(_mm256_srli_epi32(srgb, 16), mask);
    __m256i a = _mm256_srli_epi32(srgb, 24);

    // Decode linear RGB, convert RGBA to float.
    return (Vec4_8){
        .x = _mm256_i32gather_ps(srgb_to_linear_table, r, 4),
        .y = _mm256_i32gather_ps(srgb_to_linear_table, g, 4),
        .z = _mm256_i32gather_ps(srgb_to_linear_table, b, 4),
        .w = _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(1.0f / 255.0f))
    };
}

Vec4_8 sample_texture(Texture *texture, Vec2_8 tex_coord, __m256i mip_level) {
    __m256i width = _mm256_i32gather_epi32(texture->width, mip_level, 4);
    __m256i height = _mm256_i32gather_epi32(texture->height, mip_level, 4);
    __m256i offset = _mm256_i32gather_epi32(texture->offset, mip_level, 4);

    // Get the integer coordinates of the four nearest texels.
    __m256 one_half = _mm256_set1_ps(0.5f);
    __m256i one = _mm256_set1_epi32(1);
    __m256 fwidth = _mm256_cvtepi32_ps(width);
    __m256 fheight = _mm256_cvtepi32_ps(height);
    __m256 ts = _mm256_fmsub_ps(tex_coord.x, fwidth, one_half);
    __m256 tt = _mm256_fmsub_ps(tex_coord.y, fheight, one_half);
    __m256 fs = _mm256_floor_ps(ts);
    __m256 ft = _mm256_floor_ps(tt);
    __m256i x0 = _mm256_cvttps_epi32(fs);
    __m256i y0 = _mm256_cvttps_epi32(ft);
    __m256i x1 = _mm256_add_epi32(x0, one);
    __m256i y1 = _mm256_add_epi32(y0, one);

    // Wrap coordinates to the valid range.
    __m256i x_mask = _mm256_sub_epi32(width, one);
    __m256i y_mask = _mm256_sub_epi32(height, one);
    x0 = _mm256_and_si256(x0, x_mask);
    x1 = _mm256_and_si256(x1, x_mask);
    y0 = _mm256_and_si256(y0, y_mask);
    y1 = _mm256_and_si256(y1, y_mask);

    // Lerp in the X direction, followed by the Y direction.
    __m256 onef = _mm256_set1_ps(1.0f);
    __m256 tx = _mm256_sub_ps(ts, fs);
    __m256 ty = _mm256_sub_ps(tt, ft);
    __m256 inv_tx = _mm256_sub_ps(onef, tx);
    __m256 inv_ty = _mm256_sub_ps(onef, ty);

    __m256i offset0 = _mm256_add_epi32(offset, morton_encode_8(x0, y0));
    __m256i offset1 = _mm256_add_epi32(offset, morton_encode_8(x1, y0));
    __m256i offset2 = _mm256_add_epi32(offset, morton_encode_8(x0, y1));
    __m256i offset3 = _mm256_add_epi32(offset, morton_encode_8(x1, y1));

    Vec4_8 c0 = texture_decode(texture, offset0);
    Vec4_8 c1 = texture_decode(texture, offset1);
    Vec4_8 c2 = texture_decode(texture, offset2);
    Vec4_8 c3 = texture_decode(texture, offset3);

    return (Vec4_8){
        .x = _mm256_fmadd_ps(inv_ty, _mm256_fmadd_ps(inv_tx, c0.x, _mm256_mul_ps(tx, c1.x)), _mm256_mul_ps(ty, _mm256_fmadd_ps(inv_tx, c2.x, _mm256_mul_ps(tx, c3.x)))),
        .y = _mm256_fmadd_ps(inv_ty, _mm256_fmadd_ps(inv_tx, c0.y, _mm256_mul_ps(tx, c1.y)), _mm256_mul_ps(ty, _mm256_fmadd_ps(inv_tx, c2.y, _mm256_mul_ps(tx, c3.y)))),
        .z = _mm256_fmadd_ps(inv_ty, _mm256_fmadd_ps(inv_tx, c0.z, _mm256_mul_ps(tx, c1.z)), _mm256_mul_ps(ty, _mm256_fmadd_ps(inv_tx, c2.z, _mm256_mul_ps(tx, c3.z)))),
        .w = _mm256_fmadd_ps(inv_ty, _mm256_fmadd_ps(inv_tx, c0.w, _mm256_mul_ps(tx, c1.w)), _mm256_mul_ps(ty, _mm256_fmadd_ps(inv_tx, c2.w, _mm256_mul_ps(tx, c3.w))))
    };
}

Vec4_8 sample_texture_trilinear(Texture *texture, Vec2_8 tex_coord, __m256 ds_dx, __m256 ds_dy, __m256 dt_dx, __m256 dt_dy) {
    __m256 width = _mm256_set1_ps(texture->width[0]);
    __m256 height = _mm256_set1_ps(texture->height[0]);
    ds_dx = _mm256_mul_ps(ds_dx, width);
    ds_dy = _mm256_mul_ps(ds_dy, width);
    dt_dx = _mm256_mul_ps(dt_dx, height);
    dt_dy = _mm256_mul_ps(dt_dy, height);

    __m256 dx2 = _mm256_fmadd_ps(ds_dx, ds_dx, _mm256_mul_ps(dt_dx, dt_dx));
    __m256 dy2 = _mm256_fmadd_ps(ds_dy, ds_dy, _mm256_mul_ps(dt_dy, dt_dy));
    __m256 max_deriv = _mm256_max_ps(dx2, dy2);
    __m256 mip_level = _mm256_mul_ps(_mm256_set1_ps(0.5f), mm256_log2_ps(max_deriv));
    __m256 level0f = _mm256_floor_ps(mip_level);
    __m256i level0 = _mm256_cvttps_epi32(level0f);
    __m256i one = _mm256_set1_epi32(1);
    __m256i level1 = _mm256_add_epi32(level0, one);
    __m256 t = _mm256_sub_ps(mip_level, level0f);
    __m256 onef = _mm256_set1_ps(1.0f);
    __m256 inv_t = _mm256_sub_ps(onef, t);

    __m256i max_mip_level = _mm256_sub_epi32(_mm256_set1_epi32(texture->num_mip_levels), one);
    __m256 zero = _mm256_set1_epi32(0);
    level0 = _mm256_max_epi32(zero, _mm256_min_epi32(max_mip_level, level0));
    level1 = _mm256_max_epi32(zero, _mm256_min_epi32(max_mip_level, level1));
    Vec4_8 c0 = sample_texture(texture, tex_coord, level0);
    Vec4_8 c1 = sample_texture(texture, tex_coord, level1);

    return (Vec4_8){
        .x = _mm256_fmadd_ps(c0.x, inv_t, _mm256_mul_ps(c1.x, t)),
        .y = _mm256_fmadd_ps(c0.y, inv_t, _mm256_mul_ps(c1.y, t)),
        .z = _mm256_fmadd_ps(c0.z, inv_t, _mm256_mul_ps(c1.z, t)),
        .w = _mm256_fmadd_ps(c0.w, inv_t, _mm256_mul_ps(c1.w, t))
    };
}

Vec4_8 pixel_shader(Vec3_8 world_pos, Vec2_8 tex_coord, Vec3_8 normal, Material *material, __m256 ds_dx, __m256 ds_dy, __m256 dt_dx, __m256 dt_dy) {
    Vec4_8 base_color4 = sample_texture_trilinear(&textures[material->base_color], tex_coord, ds_dx, ds_dy, dt_dx, dt_dy);
    Vec3_8 base_color = vec4_8_to_3_8(base_color4);
    __m256 alpha = base_color4.w;
    Vec3_8 ambient_light8 = to_vec3_8(ambient_light);
    Vec3_8 color = vec3_8_mul3(base_color, ambient_light8);
    Vec3_8 camera_pos8 = to_vec3_8(camera_pos);
    Vec3_8 view_dir = vec3_8_normalize(vec3_8_sub(camera_pos8, world_pos));
    __m256 shininess = _mm256_set1_ps(256.0f);
    __m256 specular_intensity = _mm256_set1_ps(0.03f);

    for (int i = 0; i < num_lights; i++) {
        Vec3_8 light_pos = to_vec3_8(lights[i].position);
        Vec3_8 light_color = to_vec3_8(lights[i].color);
        __m256 light_intensity = _mm256_set1_ps(lights[i].intensity);
        Vec3_8 to_light = vec3_8_sub(light_pos, world_pos);
        __m256 dist2 = vec3_8_dot(to_light, to_light);
        __m256 one = _mm256_set1_ps(1.0f);
        __m256 atten = _mm256_rcp_ps(_mm256_max_ps(dist2, one));

        to_light = vec3_8_normalize(to_light);
        Vec3_8 half_dir = vec3_8_normalize(vec3_8_add(to_light, view_dir));

        __m256 zero = _mm256_setzero_ps();
        __m256 l_dot_n = vec3_8_dot(to_light, normal);
        __m256 h_dot_n = vec3_8_dot(half_dir, normal);
        __m256 amount = _mm256_mul_ps(light_intensity, atten);
        __m256 diffuse_amount = _mm256_mul_ps(amount, _mm256_max_ps(zero, l_dot_n));
        __m256 specular_amount = _mm256_mul_ps(specular_intensity, _mm256_mul_ps(amount, mm256_pow_ps(_mm256_max_ps(zero, h_dot_n), shininess)));

        Vec3_8 diffuse = vec3_8_mul(vec3_8_mul3(light_color, base_color), diffuse_amount);
        color = vec3_8_add(color, diffuse);
        Vec3_8 specular = vec3_8_mul(light_color, specular_amount);
        color = vec3_8_add(color, specular);
    }

    return (Vec4_8){.x = color.x, .y = color.y, .z = color.z, .w = alpha};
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

void draw_triangle(uint32_t tile_index, uint32_t tile_x, uint32_t tile_y, int i0, int i1, int i2, int material_id) {
    int32_t x0 = screen_x[i0];
    int32_t y0 = screen_y[i0];
    int32_t x1 = screen_x[i1];
    int32_t y1 = screen_y[i1];
    int32_t x2 = screen_x[i2];
    int32_t y2 = screen_y[i2];

    // Get the bounding rectangle in pixel coordinates.
    uint32_t x_min = MIN(x0, MIN(x1, x2)) >> SUBPIXEL_BITS;
    uint32_t y_min = MIN(y0, MIN(y1, y2)) >> SUBPIXEL_BITS;
    uint32_t x_max = MAX(x0, MAX(x1, x2)) >> SUBPIXEL_BITS;
    uint32_t y_max = MAX(y0, MAX(y1, y2)) >> SUBPIXEL_BITS;

    // Clamp the bounding rectangle to valid pixel coordinates.
    if (x_min < tile_x) x_min = tile_x;
    if (x_max >= tile_x + TILE_WIDTH) x_max = tile_x + TILE_WIDTH - 1;
    if (y_min < tile_y) y_min = tile_y;
    if (y_max >= tile_y + TILE_WIDTH) y_max = tile_y + TILE_WIDTH - 1;

    // Early out for triangles that don't overlap the tile.
    if (x_min > x_max || y_min > y_max) return;

    // Align min X/Y to 8-pixel chunks.
    x_min &= ~7;
    y_min &= ~7;

    // area is double the signed area of the triangle.
    int32_t area = determinant_2d(x2 - x0, y2 - y0, x1 - x0, y1 - y0);

    // If the triangle is degenerate or vertices are wound clockwise, draw
    // nothing.
    if (area <= 0) return;
    __m256 inv_area = _mm256_set1_ps(1.0f / area);

    // Bias edges for the top-left rule.
    __m256i bias0 = _mm256_set1_epi32(edge_bias(x2 - x1, y2 - y1));
    __m256i bias1 = _mm256_set1_epi32(edge_bias(x0 - x2, y0 - y2));
    __m256i bias2 = _mm256_set1_epi32(edge_bias(x1 - x0, y1 - y0));

    // Change per pixel in signed area.
    __m256i a0_dx = _mm256_set1_epi32((y2 - y1) << SUBPIXEL_BITS);
    __m256i a0_dy = _mm256_set1_epi32((x1 - x2) << SUBPIXEL_BITS);
    __m256i a1_dx = _mm256_set1_epi32((y0 - y2) << SUBPIXEL_BITS);
    __m256i a1_dy = _mm256_set1_epi32((x2 - x0) << SUBPIXEL_BITS);
    __m256i a2_dx = _mm256_set1_epi32((y1 - y0) << SUBPIXEL_BITS);
    __m256i a2_dy = _mm256_set1_epi32((x0 - x1) << SUBPIXEL_BITS);

    // Divide attributes by W for perspective-correct interpolation.
    ClipAttribs *a = &clip_attribs;
    __m256 inv_w0 = _mm256_set1_ps(a->clip_pos_inv_w[i0]);
    __m256 inv_w1 = _mm256_set1_ps(a->clip_pos_inv_w[i1]);
    __m256 inv_w2 = _mm256_set1_ps(a->clip_pos_inv_w[i2]);
    Vec3_8 pos0 = vec3_8_mul(to_vec3_8(a->world_pos[i0]), inv_w0);
    Vec3_8 pos1 = vec3_8_mul(to_vec3_8(a->world_pos[i1]), inv_w1);
    Vec3_8 pos2 = vec3_8_mul(to_vec3_8(a->world_pos[i2]), inv_w2);
    Vec2_8 tex0 = vec2_8_mul(to_vec2_8(a->tex_coord[i0]), inv_w0);
    Vec2_8 tex1 = vec2_8_mul(to_vec2_8(a->tex_coord[i1]), inv_w1);
    Vec2_8 tex2 = vec2_8_mul(to_vec2_8(a->tex_coord[i2]), inv_w2);
    Vec3_8 normal0 = vec3_8_mul(to_vec3_8(a->normal[i0]), inv_w0);
    Vec3_8 normal1 = vec3_8_mul(to_vec3_8(a->normal[i1]), inv_w1);
    Vec3_8 normal2 = vec3_8_mul(to_vec3_8(a->normal[i2]), inv_w2);

    // Derivatives of barycentric coordinates.
    __m256 db0_dx = _mm256_mul_ps(_mm256_cvtepi32_ps(a0_dx), inv_area);
    __m256 db0_dy = _mm256_mul_ps(_mm256_cvtepi32_ps(a0_dy), inv_area);
    __m256 db1_dx = _mm256_mul_ps(_mm256_cvtepi32_ps(a1_dx), inv_area);
    __m256 db1_dy = _mm256_mul_ps(_mm256_cvtepi32_ps(a1_dy), inv_area);
    __m256 db2_dx = _mm256_mul_ps(_mm256_cvtepi32_ps(a2_dx), inv_area);
    __m256 db2_dy = _mm256_mul_ps(_mm256_cvtepi32_ps(a2_dy), inv_area);

    // Derivatives of linear screen-space texture coordinates, S/W and T/W.
    __m256 ds_inv_w_dx = interpolate_8(tex0.x, tex1.x, tex2.x, db0_dx, db1_dx, db2_dx);
    __m256 ds_inv_w_dy = interpolate_8(tex0.x, tex1.x, tex2.x, db0_dy, db1_dy, db2_dy);
    __m256 dt_inv_w_dx = interpolate_8(tex0.y, tex1.y, tex2.y, db0_dx, db1_dx, db2_dx);
    __m256 dt_inv_w_dy = interpolate_8(tex0.y, tex1.y, tex2.y, db0_dy, db1_dy, db2_dy);

    // Derivatives of 1/W.
    __m256 dinv_w_dx = interpolate_8(inv_w0, inv_w1, inv_w2, db0_dx, db1_dx, db2_dx);
    __m256 dinv_w_dy = interpolate_8(inv_w0, inv_w1, inv_w2, db0_dy, db1_dy, db2_dy);

    // Z was already divided by W.
    __m256 z0 = _mm256_set1_ps(a->clip_pos_z[i0]);
    __m256 z1 = _mm256_set1_ps(a->clip_pos_z[i1]);
    __m256 z2 = _mm256_set1_ps(a->clip_pos_z[i2]);

    // Get the signed area of the triangles for the first 8 pixels.
    int32_t x = (x_min << SUBPIXEL_BITS) + (SUBPIXELS / 2);
    int32_t y = (y_min << SUBPIXEL_BITS) + (SUBPIXELS / 2);
    __m256i offset = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i a0_row = _mm256_add_epi32(_mm256_mullo_epi32(a0_dx, offset), _mm256_set1_epi32(determinant_2d(x - x1, y - y1, x2 - x1, y2 - y1)));
    __m256i a1_row = _mm256_add_epi32(_mm256_mullo_epi32(a1_dx, offset), _mm256_set1_epi32(determinant_2d(x - x2, y - y2, x0 - x2, y0 - y2)));
    __m256i a2_row = _mm256_add_epi32(_mm256_mullo_epi32(a2_dx, offset), _mm256_set1_epi32(determinant_2d(x - x0, y - y0, x1 - x0, y1 - y0)));

    // Advance signed area in the X direction by 8 pixels instead of 1.
    __m256i eight = _mm256_set1_epi32(8);
    a0_dx = _mm256_mullo_epi32(a0_dx, eight);
    a1_dx = _mm256_mullo_epi32(a1_dx, eight);
    a2_dx = _mm256_mullo_epi32(a2_dx, eight);

    Material *material = &materials[material_id];
    bool alpha_mask = material->mask;
    __m256 alpha_cutoff = _mm256_set1_ps(material->alpha_cutoff);

    // Loop over pixels in the bounding rectangle.
    for (uint32_t py = y_min; py <= y_max; py++) {
        __m256i a0 = a0_row;
        __m256i a1 = a1_row;
        __m256i a2 = a2_row;

        for (uint32_t px = x_min; px <= x_max; px += 8) {
            // Mask off pixels that are outside of the triangle.
            __m256i a0_bias = _mm256_add_epi32(a0, bias0);
            __m256i a1_bias = _mm256_add_epi32(a1, bias1);
            __m256i a2_bias = _mm256_add_epi32(a2, bias2);
            __m256i minus_one = _mm256_set1_epi32(-1);
            __m256i pixel_mask = _mm256_cmpgt_epi32(a0_bias, minus_one);
            pixel_mask = _mm256_and_si256(pixel_mask, _mm256_cmpgt_epi32(a1_bias, minus_one));
            pixel_mask = _mm256_and_si256(pixel_mask, _mm256_cmpgt_epi32(a2_bias, minus_one));

            if (!_mm256_testz_si256(pixel_mask, pixel_mask)) {
                // Get barycentric coordinates.
                __m256 bary0 = _mm256_mul_ps(_mm256_cvtepi32_ps(a0), inv_area);
                __m256 bary1 = _mm256_mul_ps(_mm256_cvtepi32_ps(a1), inv_area);
                __m256 bary2 = _mm256_mul_ps(_mm256_cvtepi32_ps(a2), inv_area);

                // Interpolate Z across the triangle.
                __m256 z = interpolate_8(z0, z1, z2, bary0, bary1, bary2);

                // Mask off pixels that fail the depth test.
                uint32_t tx = px % TILE_WIDTH;
                uint32_t ty = py % TILE_WIDTH;
                int depth_index = (tile_index * TILE_SIZE) + (ty * TILE_WIDTH) + tx;
                __m256 depth_values = _mm256_load_ps(&depth_buffer[depth_index]);
                __m256 depth_mask = _mm256_cmp_ps(z, depth_values, _CMP_LT_OQ);
                pixel_mask = _mm256_and_si256(pixel_mask, depth_mask);

                if (!_mm256_testz_si256(pixel_mask, pixel_mask)) {
                    // Interpolate 1/W across the triangle.
                    __m256 inv_w = interpolate_8(inv_w0, inv_w1, inv_w2, bary0, bary1, bary2);

                    // Interpolate texture coordinates across the triangle.
                    Vec3_8 world_pos = {
                        .x = _mm256_div_ps(interpolate_8(pos0.x, pos1.x, pos2.x, bary0, bary1, bary2), inv_w),
                        .y = _mm256_div_ps(interpolate_8(pos0.y, pos1.y, pos2.y, bary0, bary1, bary2), inv_w),
                        .z = _mm256_div_ps(interpolate_8(pos0.z, pos1.z, pos2.z, bary0, bary1, bary2), inv_w)
                    };
                    Vec2_8 tex_coord = {
                        .x = _mm256_div_ps(interpolate_8(tex0.x, tex1.x, tex2.x, bary0, bary1, bary2), inv_w),
                        .y = _mm256_div_ps(interpolate_8(tex0.y, tex1.y, tex2.y, bary0, bary1, bary2), inv_w)
                    };
                    Vec3_8 normal = {
                        .x = _mm256_div_ps(interpolate_8(normal0.x, normal1.x, normal2.x, bary0, bary1, bary2), inv_w),
                        .y = _mm256_div_ps(interpolate_8(normal0.y, normal1.y, normal2.y, bary0, bary1, bary2), inv_w),
                        .z = _mm256_div_ps(interpolate_8(normal0.z, normal1.z, normal2.z, bary0, bary1, bary2), inv_w)
                    };
                    normal = vec3_8_normalize(normal);

                    // Derivatives of texture coordinates.
                    __m256 ds_dx = _mm256_div_ps(_mm256_sub_ps(ds_inv_w_dx, _mm256_mul_ps(tex_coord.x, dinv_w_dx)), inv_w);
                    __m256 ds_dy = _mm256_div_ps(_mm256_sub_ps(ds_inv_w_dy, _mm256_mul_ps(tex_coord.x, dinv_w_dy)), inv_w);
                    __m256 dt_dx = _mm256_div_ps(_mm256_sub_ps(dt_inv_w_dx, _mm256_mul_ps(tex_coord.y, dinv_w_dx)), inv_w);
                    __m256 dt_dy = _mm256_div_ps(_mm256_sub_ps(dt_inv_w_dy, _mm256_mul_ps(tex_coord.y, dinv_w_dy)), inv_w);

                    Vec4_8 color = pixel_shader(world_pos, tex_coord, normal, material, ds_dx, ds_dy, dt_dx, dt_dy);

                    if (alpha_mask) {
                        // Mask off pixels that are below the alpha cutoff.
                        pixel_mask = _mm256_and_si256(pixel_mask, _mm256_cmp_ps(color.w, alpha_cutoff, _CMP_GE_OQ));
                    }

                    // Write masked color and depth.
                    assert(px % 8 == 0);
                    int color_index = (py * FB_PADDED_WIDTH * 3) + (px * 3);
                    _mm256_store_ps(&frame_buffer[color_index], _mm256_blendv_ps(_mm256_load_ps(&frame_buffer[color_index]), color.x, pixel_mask));
                    _mm256_store_ps(&frame_buffer[color_index+8], _mm256_blendv_ps(_mm256_load_ps(&frame_buffer[color_index+8]), color.y, pixel_mask));
                    _mm256_store_ps(&frame_buffer[color_index+16], _mm256_blendv_ps(_mm256_load_ps(&frame_buffer[color_index+16]), color.z, pixel_mask));
                    _mm256_store_ps(&depth_buffer[depth_index], _mm256_blendv_ps(depth_values, z, pixel_mask));
                }
            }

            a0 = _mm256_add_epi32(a0, a0_dx);
            a1 = _mm256_add_epi32(a1, a1_dx);
            a2 = _mm256_add_epi32(a2, a2_dx);
        }

        a0_row = _mm256_add_epi32(a0_row, a0_dy);
        a1_row = _mm256_add_epi32(a1_row, a1_dy);
        a2_row = _mm256_add_epi32(a2_row, a2_dy);
    }
}

int clip_polygon(int buffer[][16], int *index, int num_vertices, Vec4 plane) {
    int num_out_vertices = 0;
    int *src = buffer[*index];
    *index ^= 1;
    int *dest = buffer[*index];

    for (int i = 0; i < num_vertices; i++) {
        int i0 = src[i];
        int i1 = src[(i+1) % num_vertices];
        ClipAttribs *a = &clip_attribs;
        Vec4 pos0 = {a->clip_pos_x[i0], a->clip_pos_y[i0], a->clip_pos_z[i0], a->clip_pos_w[i0]};
        Vec4 pos1 = {a->clip_pos_x[i1], a->clip_pos_y[i1], a->clip_pos_z[i1], a->clip_pos_w[i1]};
        float d0 = vec4_dot(plane, pos0);
        float d1 = vec4_dot(plane, pos1);

        if (d0 >= 0) {
            // v0 is in inside the clipping region, add it.
            dest[num_out_vertices++] = i0;
            if (d1 < 0) {
                // v1 is outside the clipping region, replace it with the
                // intersection between the edge and the plane.
                dest[num_out_vertices++] = create_clip_vertex_lerp(i0, i1, d0 / (d0 - d1));
            }
        } else if (d1 >= 0) {
            // v0 is outside the clipping region, but v1 is inside. Replace v0
            // with the intersection between the edge and the plane, and then
            // we'll process v1 in the next iteration.
            dest[num_out_vertices++] = create_clip_vertex_lerp(i0, i1, d0 / (d0 - d1));
        }
    }

    return num_out_vertices;
}

void process_mesh(int mesh_id, int material_id, float *transform) {
    Mesh *mesh = &meshes[mesh_id];
    uint32_t num_vertices = mesh->num_vertices;

    memcpy(object_to_world, transform, sizeof(object_to_world));
    matrix_mul(world_to_camera, object_to_world, object_to_camera);
    matrix_mul(camera_to_clip, object_to_camera, object_to_clip);
    mat4_upper_3x3_inverse_transpose(object_to_world, normal_to_world);
    object_to_world8 = to_mat4_8(object_to_world);
    object_to_clip8 = to_mat4_8(object_to_clip);
    normal_to_world8 = to_mat3_8(normal_to_world);

    // Get vertex attributes, transform, and calculate clipping out codes.
    for (uint32_t i = 0; i < num_vertices; i += 8) {
        uint32_t vi = mesh->base_vertex + i;

        Vec3_8 pos = {
            .x = _mm256_load_ps(&vertex_buffer.pos_x[vi]),
            .y = _mm256_load_ps(&vertex_buffer.pos_y[vi]),
            .z = _mm256_load_ps(&vertex_buffer.pos_z[vi])
        };
        Vec2_8 tex_coord = (Vec2_8){
            .x = _mm256_load_ps(&vertex_buffer.tex_coord_s[vi]),
            .y = _mm256_load_ps(&vertex_buffer.tex_coord_t[vi])
        };
        Vec3_8 normal = {
            .x = _mm256_load_ps(&vertex_buffer.normal_x[vi]),
            .y = _mm256_load_ps(&vertex_buffer.normal_y[vi]),
            .z = _mm256_load_ps(&vertex_buffer.normal_z[vi])
        };

        Vec4_8 clip_pos = mat4_8_vector_mul(&object_to_clip8, pos);
        Vec3_8 world_pos = vec4_8_to_3_8(mat4_8_vector_mul(&object_to_world8, pos));
        normal = vec3_8_normalize(mat3_8_vector_mul(&normal_to_world8, normal));

        // Test against 6 clipping planes for all 8 vertices.
        // TODO guard band
        __m256 zero = _mm256_setzero_ps();
        __m256 minus_w = _mm256_xor_ps(clip_pos.w, _mm256_set1_ps(-0.0f));

        union {
            uint8_t bytes[8];
            uint64_t u64;
        } masks = {{
            _mm256_movemask_ps(_mm256_cmp_ps(clip_pos.x, minus_w, _CMP_LT_OQ)),
            _mm256_movemask_ps(_mm256_cmp_ps(clip_pos.x, clip_pos.w, _CMP_GT_OQ)),
            _mm256_movemask_ps(_mm256_cmp_ps(clip_pos.y, minus_w, _CMP_LT_OQ)),
            _mm256_movemask_ps(_mm256_cmp_ps(clip_pos.y, clip_pos.w, _CMP_GT_OQ)),
            _mm256_movemask_ps(_mm256_cmp_ps(clip_pos.z, zero, _CMP_LT_OQ)),
            _mm256_movemask_ps(_mm256_cmp_ps(clip_pos.z, clip_pos.w, _CMP_GT_OQ)),
            0, 0
        }};

        // Extract the out code for each vertex.
        uint8_t out_codes[8] = {
            _pext_u64(masks.u64, 0x0101010101010101),
            _pext_u64(masks.u64, 0x0202020202020202),
            _pext_u64(masks.u64, 0x0404040404040404),
            _pext_u64(masks.u64, 0x0808080808080808),
            _pext_u64(masks.u64, 0x1010101010101010),
            _pext_u64(masks.u64, 0x2020202020202020),
            _pext_u64(masks.u64, 0x4040404040404040),
            _pext_u64(masks.u64, 0x8080808080808080)
        };

        _mm256_store_ps(&transform_attribs.clip_pos_x[i], clip_pos.x);
        _mm256_store_ps(&transform_attribs.clip_pos_y[i], clip_pos.y);
        _mm256_store_ps(&transform_attribs.clip_pos_z[i], clip_pos.z);
        _mm256_store_ps(&transform_attribs.clip_pos_w[i], clip_pos.w);

        for (int j = 0; j < 8; j++) {
            transform_attribs.world_pos[i+j] = (Vec3){world_pos.fx[j], world_pos.fy[j], world_pos.fz[j]};
            transform_attribs.tex_coord[i+j] = (Vec2){tex_coord.fx[j], tex_coord.fy[j]};
            transform_attribs.normal[i+j] = (Vec3){normal.fx[j], normal.fy[j], normal.fz[j]};
            transform_attribs.out_code[i+j] = out_codes[j];
        }
    }

    // Clip triangles.
    for (int i = 0; i < mesh->num_triangles; i++) {
        int i0 = mesh->indices[i*3+0];
        int i1 = mesh->indices[i*3+1];
        int i2 = mesh->indices[i*3+2];
        uint8_t code0 = transform_attribs.out_code[i0];
        uint8_t code1 = transform_attribs.out_code[i1];
        uint8_t code2 = transform_attribs.out_code[i2];
        // Early out if all three vertices are outside of one of the clipping
        // planes.
        if (code0 & code1 & code2) continue;

        int buffer[2][16];
        int index = 0;
        buffer[index][0] = create_clip_vertex(i0);
        buffer[index][1] = create_clip_vertex(i1);
        buffer[index][2] = create_clip_vertex(i2);
        int num_vertices = 3;

        if (code0 | code1 | code2) {
            // Clip the triangle against the six clipping planes.
            num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){-1, 0, 0, 1});
            num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){1, 0, 0, 1});
            num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, -1, 0, 1});
            num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, 1, 0, 1});
            num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, 0, -1, 1});
            num_vertices = clip_polygon(buffer, &index, num_vertices, (Vec4){0, 0, 1, 0});
        }

        // Append the polygon indices to the list.
        int *polygon = buffer[index];
        for (int j = 2; j < num_vertices; j++) {
            arrput(clip_indices, polygon[0]);
            arrput(clip_indices, polygon[j-1]);
            arrput(clip_indices, polygon[j]);
            arrput(clip_materials, material_id);
        }
    }
}

void process_model(int model_id, float *transform) {
    Model *model = &models[model_id];

    for (int i = 0; i < model->num_meshes; i++) {
        int mesh_id = model->meshes[i];
        Mesh *mesh = &meshes[mesh_id];

        // Get the signed distance to the camera plane.
        Vec3 world_center = to_vec3(mat4_vector_mul(object_to_world, mesh->aabb_center));
        float dist = vec3_dot(vec3_sub(world_center, camera_pos), camera_forward);

        // Add draw call.
        int id = arrlen(draw_calls);
        DrawCall *call = arraddnptr(draw_calls, 1);
        call->id = id;
        call->mesh = mesh_id;
        call->material = model->materials[i];
        call->distance_to_camera = dist;

        arrsetlen(draw_transforms, id + 1);
        memcpy(draw_transforms[id].m, transform, sizeof(draw_transforms[id].m));
    }
}

void process_scene(void) {
    num_clip_vertices = 0;
    arrsetlen(draw_calls, 0);
    arrsetlen(clip_indices, 0);
    arrsetlen(clip_materials, 0);

    SceneNode *stack[256];
    int stack_count = 1;
    stack[0] = &scene_nodes[0];

    while (stack_count) {
        SceneNode *node = stack[--stack_count];

        if (node->model >= 0) {
            process_model(node->model, node->transform);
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

int draw_call_sort_key(const void *a_, const void *b_) {
    const DrawCall *a = a_;
    const DrawCall *b = b_;
    float dist_a = a->distance_to_camera;
    float dist_b = b->distance_to_camera;

    return (dist_a > dist_b) + (dist_a < dist_b);
}

void create_texture(Texture *texture, int width, int height, uint8_t *data) {
    assert(width > 0 && height > 0);
    assert(is_power_of_two(width) && is_power_of_two(height));
    texture->width[0] = width;
    texture->height[0] = height;
    texture->offset[0] = 0;
    texture->num_mip_levels = 1;

    int size = width * height * 4 / 3;
    Vec4 *float_data = malloc(size * sizeof(*float_data));
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int i = y * width + x;
            Vec4 *color = &float_data[morton_encode(x, y)];
            // TODO use table
            color->x = srgb_to_linear(data[i*4] / 255.0f);
            color->y = srgb_to_linear(data[i*4+1] / 255.0f);
            color->z = srgb_to_linear(data[i*4+2] / 255.0f);
            color->w = data[i*4+3] / 255.0f;
        }
    }

    // Generate mipmaps.
    Vec4 *prev_level_data = float_data;
    int num_pixels = width * height;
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

                Vec4 avg = prev_level_data[morton_encode(x0, y0)];
                avg = vec4_add(avg, prev_level_data[morton_encode(x1, y0)]);
                avg = vec4_add(avg, prev_level_data[morton_encode(x0, y1)]);
                avg = vec4_add(avg, prev_level_data[morton_encode(x1, y1)]);

                current_level_data[morton_encode(x, y)] = vec4_mul(avg, 0.25f);
            }
        }

        texture->width[texture->num_mip_levels] = width;
        texture->height[texture->num_mip_levels] = height;
        texture->offset[texture->num_mip_levels] = current_level_data - float_data;
        prev_level_data = current_level_data;
        texture->num_mip_levels++;
        num_pixels += width * height;
    }

    texture->data = malloc(num_pixels * sizeof(*texture->data));
    for (int i = 0; i < num_pixels; i++) {
        Vec4 *src = &float_data[i];
        uint8_t *dest = (uint8_t *)&texture->data[i];
        // TODO use table
        dest[0] = linear_to_srgb(src->x) * 255.0f + 0.5f;
        dest[1] = linear_to_srgb(src->y) * 255.0f + 0.5f;
        dest[2] = linear_to_srgb(src->z) * 255.0f + 0.5f;
        dest[3] = src->w * 255.0f + 0.5f;
    }

    free(float_data);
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
            mesh->base_vertex = vertex_buffer.count;
            mesh->num_vertices = 0;
            mesh->num_triangles = primitive->indices->count / 3;
            mesh->indices = malloc(primitive->indices->count * sizeof(*mesh->indices));
            Vec3 aabb_min = {FLT_MAX, FLT_MAX, FLT_MAX};
            Vec3 aabb_max = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

            // Load vertex attributes.
            for (size_t i = 0; i < primitive->attributes_count; i++) {
                cgltf_attribute *attr = &primitive->attributes[i];

                if (attr->type == cgltf_attribute_type_position) {
                    for (size_t j = 0; j < attr->data->count; j++) {
                        Vec3 pos;
                        cgltf_accessor_read_float(attr->data, j, (float *)&pos, 3);
                        vertex_buffer.pos_x[mesh->base_vertex + j] = pos.x;
                        vertex_buffer.pos_y[mesh->base_vertex + j] = pos.y;
                        vertex_buffer.pos_z[mesh->base_vertex + j] = pos.z;
                        mesh->num_vertices++;

                        aabb_min.x = MIN(aabb_min.x, pos.x);
                        aabb_min.y = MIN(aabb_min.y, pos.y);
                        aabb_min.z = MIN(aabb_min.z, pos.z);
                        aabb_max.x = MAX(aabb_max.x, pos.x);
                        aabb_max.y = MAX(aabb_max.y, pos.y);
                        aabb_max.z = MAX(aabb_max.z, pos.z);
                    }
                } else if (attr->type == cgltf_attribute_type_texcoord && attr->index == 0) {
                    for (size_t j = 0; j < attr->data->count; j++) {
                        Vec2 tex_coord;
                        cgltf_accessor_read_float(attr->data, j, (float *)&tex_coord, 2);
                        vertex_buffer.tex_coord_s[mesh->base_vertex + j] = tex_coord.x;
                        vertex_buffer.tex_coord_t[mesh->base_vertex + j] = tex_coord.y;
                    }
                } else if (attr->type == cgltf_attribute_type_normal) {
                    for (size_t j = 0; j < attr->data->count; j++) {
                        Vec3 normal;
                        cgltf_accessor_read_float(attr->data, j, (float *)&normal, 3);
                        vertex_buffer.normal_x[mesh->base_vertex + j] = normal.x;
                        vertex_buffer.normal_y[mesh->base_vertex + j] = normal.y;
                        vertex_buffer.normal_z[mesh->base_vertex + j] = normal.z;
                    }
                }
            }

            mesh->aabb_center = vec3_add(aabb_min, vec3_mul(vec3_sub(aabb_max, aabb_min), 0.5f));

            // Pad vertices to a multiple of 8.
            mesh->num_vertices = (mesh->num_vertices + 7) & ~7;

            vertex_buffer.count += mesh->num_vertices;
            assert(vertex_buffer.count <= MAX_VERTICES);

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
                draw_triangle(tile_index, tile_x, tile_y, i0, i1, i2, clip_materials[tri]);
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

    SDL_Texture *texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, FB_WIDTH, FB_HEIGHT);
    SDL_SetTextureScaleMode(texture, SDL_SCALEMODE_NEAREST);

    // Create a default material/texture.
    Texture *default_texture = arraddnptr(textures, 1);
    Material *default_material = arraddnptr(materials, 1);
    uint32_t white_data[] = {0xffffffff};
    create_texture(default_texture, 1, 1, (uint8_t *)white_data);
    memset(default_material, 0, sizeof(*default_material));

    load_gltf("assets/sponza.glb");

    // Camera parameters.
    float aspect = (float)FB_WIDTH / FB_HEIGHT;
    float fov_y = PI / 4;
    float near = 0.1f;
    float far = 50.0f;
    camera_pitch = 0;
    camera_yaw = PI / 2;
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

    arrsetcap(draw_calls, 1024);
    arrsetcap(clip_indices, 1<<22);
    arrsetcap(clip_materials, 1<<20);
    arrsetcap(tile_indices, 1<<24);

    // Fill sRGB tables.
    for (int i = 0; i < 256; i++) {
        linear_to_srgb_table[i] = linear_to_srgb(i / 255.0f) * 255.0f + 0.5f;
        srgb_to_linear_table[i] = srgb_to_linear(i / 255.0f);
    }

    // Start worker threads.
    worker_semaphore = SDL_CreateSemaphore(0);
    done_semaphore = SDL_CreateSemaphore(0);
    num_threads = SDL_GetNumLogicalCPUCores();
    SDL_Thread **threads = malloc(num_threads * sizeof(*threads));
    for (int i = 0; i < num_threads; i++) {
        threads[i] = SDL_CreateThread(worker_thread_proc, NULL, NULL);
    }

    float dt = 0;
    SDL_Time t1, t2;
    SDL_GetCurrentTime(&t1);

    while (1) {
        // Recalculate camera vectors.
        float cp = cosf(camera_pitch);
        float sp = sinf(camera_pitch);
        float cy = cosf(camera_yaw);
        float sy = sinf(camera_yaw);

        camera_forward = (Vec3){cp*-sy, sp, -cp*cy};
        camera_right = (Vec3){cy, 0, -sy};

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

                camera_pos = vec3_add(camera_pos, vec3_mul(camera_right, delta.x * dpos));
                camera_pos = vec3_add(camera_pos, vec3_mul(camera_forward, delta.y * dpos));
            }
        }

        PROFILE_START_FRAME();
        PROFILE_START(clear);

        // Clear buffers.
        Vec3_8 clear_color = to_vec3_8((Vec3){0.53f, 0.71f, 0.93f});
        __m256 onef = _mm256_set1_ps(1.0f);
        for (int i = 0; i < (FB_PADDED_WIDTH*FB_PADDED_HEIGHT/8); i++) {
            _mm256_stream_ps(&frame_buffer[i*24], clear_color.x);
            _mm256_stream_ps(&frame_buffer[i*24+8], clear_color.y);
            _mm256_stream_ps(&frame_buffer[i*24+16], clear_color.z);
            _mm256_stream_ps(&depth_buffer[i*8], onef);
        }
        _mm_sfence();

        PROFILE_END(clear);
        PROFILE_START(project_and_clip);

        // Set up matrices and render.
        matrix_load_identity(world_to_camera);
        matrix_mul_translate(world_to_camera, vec3_mul(camera_pos, -1));
        matrix_mul_rotate_y(world_to_camera, -camera_yaw);
        matrix_mul_rotate_x(world_to_camera, -camera_pitch);

        matrix_load_perspective(camera_to_clip, aspect, fov_y, near, far);

        process_scene();

        // Sort draw calls.
        int num_draw_calls = arrlen(draw_calls);
        qsort(draw_calls, num_draw_calls, sizeof(*draw_calls), draw_call_sort_key);

        // Process meshes.
        for (int i = 0; i < num_draw_calls; i++) {
            DrawCall *call = &draw_calls[i];
            Mat4 *transform = &draw_transforms[call->id];
            process_mesh(call->mesh, call->material, transform->m);
        }

        // Get vertex screen coordinates.
        int num_vertices = num_clip_vertices;
        num_vertices = (num_vertices + 7) & ~7;
        assert(num_vertices <= MAX_VERTICES);
        __m256 one = _mm256_set1_ps(1.0f);
        __m256 half = _mm256_set1_ps(0.5f);
        __m256 subpixels = _mm256_set1_ps((float)SUBPIXELS);
        __m256 width = _mm256_set1_ps((float)FB_WIDTH);
        __m256 height = _mm256_set1_ps((float)FB_HEIGHT);
        ClipAttribs *a = &clip_attribs;

        for (int i = 0; i < num_vertices; i += 8) {
            // Perspective divide.
            __m256 x = _mm256_load_ps(&a->clip_pos_x[i]);
            __m256 y = _mm256_load_ps(&a->clip_pos_y[i]);
            __m256 z = _mm256_load_ps(&a->clip_pos_z[i]);
            __m256 w = _mm256_load_ps(&a->clip_pos_w[i]);
            x = _mm256_div_ps(x, w);
            y = _mm256_div_ps(y, w);
            z = _mm256_div_ps(z, w);
            __m256 inv_w = _mm256_div_ps(one, w);
            _mm256_store_ps(&a->clip_pos_x[i], x);
            _mm256_store_ps(&a->clip_pos_y[i], y);
            _mm256_store_ps(&a->clip_pos_z[i], z);
            _mm256_store_ps(&a->clip_pos_inv_w[i], inv_w);

            // NDC to screen.
            __m256i sx = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_fmadd_ps(x, half, half), width), subpixels));
            __m256i sy = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_fmadd_ps(y, half, half), height), subpixels));
            _mm256_store_si256((__m256i *)&screen_x[i], sx);
            _mm256_store_si256((__m256i *)&screen_y[i], sy);
        }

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

        atomic_store(&next_tile_index, 0);
        for (int i = 0; i < num_threads; i++) {
            SDL_SignalSemaphore(worker_semaphore);
        }
        for (int i = 0; i < num_threads; i++) {
            SDL_WaitSemaphore(done_semaphore);
        }

        PROFILE_END(rasterize);
        PROFILE_START(postprocess);

        // Postprocess pixels and write to the output frame buffer.
        for (int i = 0; i < FB_PADDED_WIDTH*FB_PADDED_HEIGHT/8; i++) {
            Vec3_8 color = {
                .x = _mm256_load_ps(&frame_buffer[i*24]),
                .y = _mm256_load_ps(&frame_buffer[i*24+8]),
                .z = _mm256_load_ps(&frame_buffer[i*24+16])
            };

            // Reinhard tone mapping.
            __m256 one = _mm256_set1_ps(1.0f);
            color.x = _mm256_mul_ps(color.x, _mm256_rcp_ps(_mm256_add_ps(color.x, one)));
            color.y = _mm256_mul_ps(color.y, _mm256_rcp_ps(_mm256_add_ps(color.y, one)));
            color.z = _mm256_mul_ps(color.z, _mm256_rcp_ps(_mm256_add_ps(color.z, one)));
            
            // sRGB encoding.
            __m256i r = linear_to_srgb_lookup(color.x);
            __m256i g = linear_to_srgb_lookup(color.y);
            __m256i b = linear_to_srgb_lookup(color.z);
            __m256i a = _mm256_set1_epi32(255);

            // Write to memory as interleaved RGBA.
            g = _mm256_slli_epi32(g, 8);
            b = _mm256_slli_epi32(b, 16);
            a = _mm256_slli_epi32(a, 24);
            _mm256_stream_si256(&out_frame_buffer[i*32], _mm256_or_si256(_mm256_or_si256(r, g), _mm256_or_si256(b, a)));
        }
        _mm_sfence();

        PROFILE_END(postprocess);
        PROFILE_END_FRAME();

        // Present the frame buffer to the display.
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
        SDL_RenderClear(renderer);
        SDL_UpdateTexture(texture, NULL, out_frame_buffer, FB_PADDED_WIDTH * 4);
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
