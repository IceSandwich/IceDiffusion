project(IceDiffusionCLI LANGUAGES CXX CUDA)

add_executable(IceDiffusionCLI
    main.cpp
    idmain.cu
)

# ------------------  cuda  ------------------------
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(IceDiffusionCLI PRIVATE
    CUDA::cudart
    #CUDA::cublas
    #CUDA::curand
    #CUDA::cufft
)
set_target_properties(IceDiffusionCLI PROPERTIES
    CUDA_ARCHITECTURES 120a # rtx50xx
    CUDA_STANDARD 17
    CUDA_SEPARABLE_COMPILATION ON
)

#target_include_directories(IceDiffusionCLI PUBLIC
#    ${CMAKE_CURRENT_SOURCE_DIR}/include
#)

target_link_libraries(IceDiffusionCLI PRIVATE IceDiffusionCore)

