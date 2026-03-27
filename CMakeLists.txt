##
## @file CMakeLists.txt
## @brief Top-level CMake build script for Lucid Cascade GDExtension
##
## Builds the radiance cascades GDExtension for Lucid Blocks, including:
## - C++ GDExtension library (librc)
## - Slang → SPIR-V shader compilation (when shaders exist)
## - Export packaging for mod distribution
##
## this build file is the beating heart of the project — it orchestrates
## godot-cpp binding, shader compilation, and final packaging into one
## beautiful functional pipeline uwu ✨
##
## @author LukeFrankio
## @date 2025-07-02
## @version 0.1.0
##

cmake_minimum_required(VERSION 4.1 FATAL_ERROR)

## ─── Project Definition ─────────────────────────────────────────────────────

project(LucidCascade
    VERSION 0.1.0
    DESCRIPTION "Radiance Cascades GI mod for Lucid Blocks"
    LANGUAGES CXX
)

message(STATUS "╔══════════════════════════════════════════════════╗")
message(STATUS "║  Lucid Cascade v${PROJECT_VERSION}                          ║")
message(STATUS "║  Radiance Cascades GI for Lucid Blocks           ║")
message(STATUS "║  Building with ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}                          ║")
message(STATUS "╚══════════════════════════════════════════════════╝")

## ─── C++ Standard ───────────────────────────────────────────────────────────

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

## ─── godot-cpp ──────────────────────────────────────────────────────────────

## godot-cpp is included as a git submodule at extern/godot-cpp
## it provides the C++ bindings and build infrastructure for GDExtensions
if(NOT EXISTS "${CMAKE_SOURCE_DIR}/extern/godot-cpp/CMakeLists.txt")
    message(FATAL_ERROR
        "godot-cpp not found at extern/godot-cpp/\n"
        "Run: git submodule update --init --recursive\n"
        "Or: git submodule add https://github.com/godotengine/godot-cpp extern/godot-cpp"
    )
endif()

## Lucid Blocks uses double precision floats — set BEFORE adding godot-cpp
## so it picks up the correct precision for bindings and suffix generation
set(GODOTCPP_PRECISION "double" CACHE STRING "Set the floating-point precision level (single|double)" FORCE)

## target template_release to match the exported game's build type
## (change to template_debug for development iteration with editor)
set(GODOTCPP_TARGET "template_release" CACHE STRING "Which target to generate" FORCE)

add_subdirectory(extern/godot-cpp)

## ─── Slang Shader Compilation (Phase 2+) ────────────────────────────────────

## Slang compiler is optional during Phase 1 (no shaders yet)
## when shaders are added in Phase 2, this section handles compilation
find_program(SLANGC slangc
    HINTS
        $ENV{SLANG_DIR}/bin
        "C:/Program Files/slang/bin"
        "$ENV{USERPROFILE}/slang/bin"
)

if(SLANGC)
    message(STATUS "Slang compiler found: ${SLANGC}")

    set(SHADER_SRC_DIR "${CMAKE_SOURCE_DIR}/shaders")
    set(SHADER_OUT_DIR "${CMAKE_SOURCE_DIR}/shaders/compiled")

    file(GLOB SLANG_PASS_SOURCES "${SHADER_SRC_DIR}/passes/*.slang")

    if(SLANG_PASS_SOURCES)
        file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

        set(SPV_OUTPUTS "")
        foreach(SHADER_SRC ${SLANG_PASS_SOURCES})
            get_filename_component(SHADER_NAME ${SHADER_SRC} NAME_WE)
            set(SPV_OUTPUT "${SHADER_OUT_DIR}/${SHADER_NAME}.spv")

            file(GLOB SLANG_SHARED "${SHADER_SRC_DIR}/shared/*.slang")

            add_custom_command(
                OUTPUT ${SPV_OUTPUT}
                COMMAND ${SLANGC}
                    ${SHADER_SRC}
                    -target spirv
                    -o ${SPV_OUTPUT}
                    -emit-spirv-directly
                    -O0
                    -stage compute
                    -profile sm_6_5
                    -I ${SHADER_SRC_DIR}/shared
                    -matrix-layout-column-major
                DEPENDS ${SHADER_SRC} ${SLANG_SHARED}
                COMMENT "Compiling Slang → SPIR-V: ${SHADER_NAME}"
                VERBATIM
            )
            list(APPEND SPV_OUTPUTS ${SPV_OUTPUT})
        endforeach()

        add_custom_target(compile_shaders ALL DEPENDS ${SPV_OUTPUTS})
        message(STATUS "Shader compilation targets created for ${CMAKE_CURRENT_LIST_DIR}")
    else()
        message(STATUS "No Slang shader sources found (Phase 1 — shaders come in Phase 2)")
    endif()
else()
    message(STATUS "Slang compiler not found — shader compilation disabled")
    message(STATUS "Install Slang from https://github.com/shader-slang/slang/releases")
endif()

## ─── C++ GDExtension Library ────────────────────────────────────────────────

file(GLOB_RECURSE EXTENSION_SOURCES
    "src/*.cpp"
    "src/*.h"
)

add_library(lucid_cascade SHARED ${EXTENSION_SOURCES})

target_link_libraries(lucid_cascade PRIVATE godot-cpp)

target_include_directories(lucid_cascade PRIVATE
    src/
)

## Static-link GCC/MinGW runtime so deploying the DLL doesn't require
## libgcc_s_seh-1.dll, libstdc++-6.dll, libwinpthread-1.dll next to it.
## NOTE: do NOT use bare `-static` — it conflicts with DLL symbol resolution
## when the DLL's code paths reference symbols that overlap with the host process.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND WIN32)
    target_link_options(lucid_cascade PRIVATE -static-libgcc -static-libstdc++)
    message(STATUS "GCC runtime: statically linked (no external DLL deps)")
endif()

## shader compilation must finish before library builds (when shaders exist)
if(TARGET compile_shaders)
    add_dependencies(lucid_cascade compile_shaders)
endif()

## ─── Output Naming ──────────────────────────────────────────────────────────

## retrieve the platform suffix from godot-cpp (e.g., .windows.template_release.double.x86_64)
## this ensures our DLL name matches what .gdextension references
get_target_property(GODOTCPP_SUFFIX godot-cpp GODOTCPP_SUFFIX)
message(STATUS "godot-cpp suffix: ${GODOTCPP_SUFFIX}")

set_target_properties(lucid_cascade PROPERTIES
    OUTPUT_NAME "liblucidcascade${GODOTCPP_SUFFIX}"
    PREFIX ""
)

## ─── Export / Packaging ─────────────────────────────────────────────────────

set(EXPORT_DIR "${CMAKE_SOURCE_DIR}/export/LucidCascade")

add_custom_command(TARGET lucid_cascade POST_BUILD
    ## copy the built DLL to export directory root (next to .gdextension, matching game layout)
    COMMAND ${CMAKE_COMMAND} -E make_directory "${EXPORT_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:lucid_cascade>
        "${EXPORT_DIR}/$<TARGET_FILE_NAME:lucid_cascade>"

    ## copy compiled shaders (if they exist)
    COMMAND ${CMAKE_COMMAND} -E make_directory "${EXPORT_DIR}/bin/shaders"

    ## copy GDExtension manifest
    COMMAND ${CMAKE_COMMAND} -E copy
        "${CMAKE_SOURCE_DIR}/lucid_cascade.gdextension"
        "${EXPORT_DIR}/lucid_cascade.gdextension"

    ## copy GDScript mod integration files
    COMMAND ${CMAKE_COMMAND} -E make_directory "${EXPORT_DIR}/scripts"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/scripts"
        "${EXPORT_DIR}/scripts"

    COMMENT "Exporting LucidCascade mod to ${EXPORT_DIR}"
)

## copy compiled SPIR-V if the directory has content
if(EXISTS "${CMAKE_SOURCE_DIR}/shaders/compiled")
    add_custom_command(TARGET lucid_cascade POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/shaders/compiled"
            "${EXPORT_DIR}/bin/shaders"
        COMMENT "Copying compiled SPIR-V shaders"
    )
endif()

## ─── Summary ────────────────────────────────────────────────────────────────

message(STATUS "")
message(STATUS "Build Configuration:")
message(STATUS "  C++ Standard:     C++${CMAKE_CXX_STANDARD}")
message(STATUS "  Float Precision:  ${GODOT_FLOAT_PRECISION}")
message(STATUS "  Build Type:       ${CMAKE_BUILD_TYPE}")
message(STATUS "  Slang Compiler:   ${SLANGC}")
message(STATUS "  Export Directory:  ${EXPORT_DIR}")
message(STATUS "")
