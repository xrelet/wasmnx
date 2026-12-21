add_library(wasmnx_bcn STATIC
    bc7enc.cpp
    rgbcx.cpp
)

target_include_directories(wasmnx_bcn SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_definitions(wasmnx_bcn PRIVATE
    RGBCX_USE_SMALLER_TABLES=1
)

target_compile_features(wasmnx_bcn PUBLIC cxx_std_17)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(wasmnx_bcn PRIVATE
        -O3
        -Wno-unused-parameter
        -Wno-unused-variable
        -Wno-unused-function
        -Wno-sign-compare
        -Wno-missing-field-initializers
        -Wno-pedantic
    )
endif()

if(BUILD_TESTING AND NOT EMSCRIPTEN)
    add_library(wasmnx_bc7decomp STATIC
        bc7decomp.cpp
    )
    target_include_directories(wasmnx_bc7decomp SYSTEM PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_compile_features(wasmnx_bc7decomp PUBLIC cxx_std_17)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(wasmnx_bc7decomp PRIVATE
            -O2
            -Wno-unused-parameter
            -Wno-unused-variable
            -Wno-sign-compare
            -Wno-pedantic
        )
    endif()
endif()
