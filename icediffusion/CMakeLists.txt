project(IceDiffusionCore LANGUAGES CXX)

add_library(IceDiffusionCore STATIC
    "src/filesystem/filereader.cpp" 
    "src/filesystem/safetensors.cpp"
    "src/tokenizer/prompt_parser.cpp"
    "src/utils/string.cpp"
    "src/tokenizer/clip_tokenizer.cpp"
    "include/icediffusion/icediffusion.h"
    "src/icediffusion.cpp"
    #"include/icediffusion/engine/context.h"
    #"src/engine/context.cpp"
    #"include/icediffusion/engine/layer.h"
    #"src/engine/layer.cpp"
    #"src/engine/module.cpp" 
    #"src/engine/module.h" 
    "include/icediffusion/utils/orderedmap.hpp"
    "src/nn/module.hpp"
    "src/textmodel/clipmodel.hpp"
    "src/nn/functions.hpp"
 "include/icediffusion/utils/system.h" "src/utils/system.cpp" "src/utils/tensors.hpp" )

target_include_directories(IceDiffusionCore PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/include
)


# ------------------ spdlog -----------------------
target_include_directories(IceDiffusionCore PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/spdlog/include
)
target_compile_definitions(IceDiffusionCore PRIVATE
    -DFMT_UNICODE=0
)

# ------------------  json  -----------------------
target_include_directories(IceDiffusionCore PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/json/include
)

# ------------------  ggml  -----------------------
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ggml")
    message(FATAL_ERROR "ggml submodule is missing. Please run 'git submodule update --init --recursive'")
endif()
set(GGML_CUDA ON CACHE BOOL "Enable CUDA support in ggml")
set(GGML_STATIC ON CACHE BOOL "Compile ggml to static library")
set(GGML_CUDA_CUTLASS ON CACHE BOOL "id-ggml: use CUTLASS")
set(GGML_CUDA_OPTIFOR50 ON CACHE BOOL "id-ggml: optimize for 50 rtx card")
add_subdirectory("thirdparty/ggml")
target_link_libraries(IceDiffusionCore PRIVATE
    ggml
    ggml-cpu
    ggml-cuda
)
target_include_directories(IceDiffusionCore PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ggml/src
)

# ------------------  cuda  -----------------------
find_package(CUDAToolkit REQUIRED)
target_link_libraries(IceDiffusionCore PRIVATE
    CUDA::cudart
)


target_compile_definitions(IceDiffusionCore PRIVATE ICEDIFFUSION_EXPORTS)

#target_compile_options(IceDiffusionCore 
#    PRIVATE
#        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
#)

if (MSVC)
    target_compile_options(IceDiffusionCore PRIVATE /bigobj)
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ggml/examples/simple)