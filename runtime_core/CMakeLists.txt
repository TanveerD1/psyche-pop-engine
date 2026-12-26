cmake_minimum_required(VERSION 3.16)
project(psyche_pop_engine LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(PSYCHE_NATIVE_OPT "Enable -march=native when supported" OFF)
option(PSYCHE_BUILD_BENCHMARK "Build standalone C benchmark executable" ON)

add_library(psyche SHARED
    src/psyche_pack.c
    src/psyche_world.c
)

target_include_directories(psyche
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_definitions(psyche PRIVATE PSYCHE_BUILD_SHARED)

if(MSVC)
    target_compile_options(psyche PRIVATE /O2 /W4 /fp:fast)
else()
    target_compile_options(psyche PRIVATE -O3 -Wall -Wextra -Wpedantic)
    if(PSYCHE_NATIVE_OPT)
        target_compile_options(psyche PRIVATE -march=native)
    endif()
    target_link_libraries(psyche PRIVATE m)
endif()

set_target_properties(psyche PROPERTIES
    C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
)

if(PSYCHE_BUILD_BENCHMARK)
    add_executable(benchmark_c_kernel ../tests/benchmark_c_kernel.c)
    target_include_directories(benchmark_c_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(benchmark_c_kernel PRIVATE psyche)
    target_compile_definitions(benchmark_c_kernel PRIVATE PSYCHE_USE_SHARED)
    if(WIN32)
        target_link_libraries(benchmark_c_kernel PRIVATE psapi)
    elseif(UNIX)
        target_link_libraries(benchmark_c_kernel PRIVATE m)
    endif()
endif()
