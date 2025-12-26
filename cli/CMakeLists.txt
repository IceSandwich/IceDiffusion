project(IceDiffusionCLI LANGUAGES CXX)

add_executable(IceDiffusionCLI
    main.cpp
)

target_link_libraries(IceDiffusionCLI PRIVATE IceDiffusionCore)