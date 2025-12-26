project(IceDiffusionCore LANGUAGES CXX)

add_library(IceDiffusionCore STATIC)

target_sources(IceDiffusionCore PRIVATE
    "src/filesystem/filereader.cpp" 
    "src/filesystem/safetensors.cpp"
    "src/tokenizer/parser.cpp"
    "src/utils/string.cpp"
 "src/tokenizer/clip_tokenizer.cpp")

target_include_directories(IceDiffusionCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/thirdparty/spdlog/include
    ${CMAKE_SOURCE_DIR}/thirdparty/json/include
)

target_compile_definitions(IceDiffusionCore PRIVATE
    -DFMT_UNICODE=0
)

#target_link_libraries(IceDiffusionCore 
#    PRIVATE
#        spdlog::spdlog
#)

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
