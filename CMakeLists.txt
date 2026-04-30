cmake_minimum_required(VERSION 3.10)
project(examples)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(SDL3 REQUIRED)

if (CMAKE_C_COMPILER_ID STREQUAL "Clang" OR
    CMAKE_C_COMPILER_ID STREQUAL "GNU")

add_compile_options(-g -march=native -Wall -Wextra -pedantic)
endif()

include_directories(include)

add_library(cgltf cgltf.c)
add_library(stb_image stb_image.c)
add_library(stb_ds stb_ds.c)

set(LIBS1 SDL3::SDL3 $<$<BOOL:${UNIX}>:m>)
set(LIBS2 cgltf stb_image stb_ds)

add_executable(triangle 01_triangle.c)
target_link_libraries(triangle PRIVATE ${LIBS1})

add_executable(raster_test 02_raster_test.c)
target_link_libraries(raster_test PRIVATE ${LIBS1})

add_executable(perspective 03_perspective.c)
target_link_libraries(perspective PRIVATE ${LIBS1} ${LIBS2})

add_executable(texture 04_texture.c)
target_link_libraries(texture PRIVATE ${LIBS1} ${LIBS2})

add_executable(lighting 05_lighting.c)
target_link_libraries(lighting PRIVATE ${LIBS1} ${LIBS2})

add_executable(threading 06_threading.c)
target_link_libraries(threading PRIVATE ${LIBS1} ${LIBS2})

add_executable(simd 07_simd.c)
target_link_libraries(simd PRIVATE ${LIBS1} ${LIBS2})

add_executable(optimize 08_optimize.c)
target_link_libraries(optimize PRIVATE ${LIBS1} ${LIBS2})
