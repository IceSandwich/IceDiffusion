project(IceDiffusionCore LANGUAGES CXX)

add_library(IceDiffusionCore STATIC)

target_sources(IceDiffusionCore PRIVATE
    "src/filesystem/filereader.cpp" 
    "src/filesystem/safetensors.cpp"
    "src/tokenizer/prompt_parser.cpp"
    "src/utils/string.cpp"
    "src/tokenizer/clip_tokenizer.cpp")

target_include_directories(IceDiffusionCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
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
add_subdirectory("thirdparty/ggml")
set(GGML_CUDA ON CACHE BOOL "Enable CUDA support in ggml")
target_link_libraries(IceDiffusionCore PRIVATE 
    ggml
)


set_target_properties(IceDiffusionCore PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_compile_definitions(IceDiffusionCore PRIVATE ICEDIFFUSION_EXPORTS)

#target_compile_options(IceDiffusionCore 
#    PRIVATE
#        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
#)

if (MSVC)
    target_compile_options(IceDiffusionCore PRIVATE /bigobj)
endif()
