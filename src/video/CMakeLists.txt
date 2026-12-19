add_library(wasmnx_video STATIC
    nvmap.cpp
    host1x.cpp
    nvdec.cpp
    vic.cpp
    video_subsystem.cpp
)

target_include_directories(wasmnx_video PUBLIC
    ${PROJECT_SOURCE_DIR}/src
)
target_compile_features(wasmnx_video PUBLIC cxx_std_20)
set_target_properties(wasmnx_video PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(wasmnx_video PRIVATE -Wall -Wextra -Wpedantic)
