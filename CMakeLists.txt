cmake_minimum_required(VERSION 3.22)

project(simkit LANGUAGES CXX)

include(FetchContent)

option(SIMKIT_BUILD_TESTS "Build SimKit tests" ON)

# ------------------------------------------------------------------------------
# Header-only / common SimKit target
# ------------------------------------------------------------------------------

add_library(simkit INTERFACE)

target_compile_features(simkit
    INTERFACE
        cxx_std_23
)

target_include_directories(simkit
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if (MSVC)
    target_compile_options(simkit
        INTERFACE
            /W4
    )
else()
    target_compile_options(simkit
        INTERFACE
            -Wall
            -Wextra
            -Wpedantic
    )
endif()

# ------------------------------------------------------------------------------
# External dependencies
# ------------------------------------------------------------------------------

FetchContent_Declare(
    matplotplusplus
    GIT_REPOSITORY https://github.com/alandefreitas/matplotplusplus.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(matplotplusplus)

# ------------------------------------------------------------------------------
# Main app
# ------------------------------------------------------------------------------

add_executable(simkit_app
    src/main.cpp
    src/models/dynamics/mass_damper.cpp
    src/models/dynamics/rigid_body_6dof.cpp
    src/models/environment/earth_gravity_model.cpp
)

target_link_libraries(simkit_app
    PRIVATE
        simkit
        matplot
)

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------

if (SIMKIT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()