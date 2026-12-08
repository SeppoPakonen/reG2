cmake_minimum_required(VERSION 3.5)
project(sprite_exporter)

# This target links gtx_0x106C to load .sty chunks.
# gtx_0x106C is part of Source/ and builds as part of gta2_lib.
# We add a custom target that runs the Python extraction tool.

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. Source)

# The sprite_exporter tool is a Python script; we add a custom target
# that depends on gta2_lib (for the C++ extraction backend, if built)
add_custom_target(sprite_exporter
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/sprite_export.py
    DEPENDS gta2_lib
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Extract car sprites from .sty files via gtx_0x106C"
)
