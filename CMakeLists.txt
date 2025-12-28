cmake_minimum_required(VERSION 3.21)
project(IceDiffusion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory("icediffusion")
add_subdirectory("cli")
