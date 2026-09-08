cmake_minimum_required(VERSION 3.21)

add_library(libconfig STATIC
    lib/libconfig.c
    lib/scanner.c
    lib/grammar.c
    lib/scanctx.c
    lib/strbuf.c)
add_library(libconfig::libconfig ALIAS libconfig)

target_include_directories(libconfig
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib)
target_compile_definitions(libconfig PRIVATE PARSER_PREFIX="libconfig_yy")
set_target_properties(libconfig PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
