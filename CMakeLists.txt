cmake_minimum_required(VERSION 3.22)

project(simkit LANGUAGES CXX)

include(FetchContent)

FetchContent_Declare(
    matplotplusplus
    GIT_REPOSITORY https://github.com/alandefreitas/matplotplusplus.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(matplotplusplus)

add_executable(simkit_app
    src/main.cpp
    src/models/dynamics/mass_damper.cpp
    src/models/dynamics/rigid_body_6dof.cpp
    src/models/environment/earth_gravity_model.cpp
)

target_compile_features(simkit_app
    PRIVATE
        cxx_std_23
)

target_include_directories(simkit_app
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(simkit_app
    PRIVATE
        matplot
)

if (MSVC)
    target_compile_options(simkit_app PRIVATE /W4)
else()
    target_compile_options(simkit_app PRIVATE -Wall -Wextra -Wpedantic)
endif()