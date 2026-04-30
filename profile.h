#pragma once

#if PROFILE

#define PROFILE_START(name) \
    SDL_Time name##_t1, name##_t2; \
    SDL_GetCurrentTime(&name##_t1);

#define PROFILE_END(name) \
    SDL_GetCurrentTime(&name##_t2); \
    printf("%s: %.1f ms\n", #name, (name##_t2 - name##_t1) * 1e-6);

#define PROFILE_START_FRAME() \
    printf("---------- FRAME ----------\n"); \
    PROFILE_START(frame);

#define PROFILE_END_FRAME() \
    PROFILE_END(frame);

#else

#define PROFILE_START(name)
#define PROFILE_END(name)
#define PROFILE_START_FRAME()
#define PROFILE_END_FRAME()

#endif
