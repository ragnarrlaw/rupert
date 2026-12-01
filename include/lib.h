#include <stdint.h>
#include <stddef.h>

// -std=c11 hides the M_PI which isn't part of the standard
#define RUPERT_PI 3.14159265358979323846

struct rand_state {
	uint64_t state;
};

struct rand_state *rng_from_seed(uint64_t seed);
struct rand_state *rng_from_entropy(void);
void rng_free(struct rand_state *ptr);
uint64_t rng_next_u64(struct rand_state *r);
uint32_t rng_next_u32(struct rand_state *r);
float rng_next_f32(struct rand_state *r);
uint32_t rng_uniform_int(struct rand_state *r, uint32_t n);
void rng_normal_f32(struct rand_state *r, float mean, float stddev, float *out_1, float *out_2);
void rng_linear_block_fill_uniform_f32(struct rand_state *r, float *dst, size_t n, float a, float b);
void rng_linear_block_fill_normal_f32(struct rand_state *r, float *dst, size_t n, float mean, float stddev);
void rng_shuffle_float_array(struct rand_state *r, float *arr, size_t n);