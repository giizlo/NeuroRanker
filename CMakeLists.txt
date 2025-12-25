cmake_minimum_required(VERSION 3.16)
project(neural_search_ltr)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# find_package(Eigen3 REQUIRED)
set(EIGEN3_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/libs/eigen5")
include_directories(${EIGEN3_INCLUDE_DIR})
# include_directories(${CMAKE_SOURCE_DIR}/libs/eigen5)

add_executable(neural_search_ltr
    src/main.cpp
    src/tokenizer.cpp
    src/tfidf.cpp
    src/neural_ranker.cpp
)

target_include_directories(neural_search_ltr PRIVATE src)
# target_link_libraries(neural_search_ltr Eigen3::Eigen)

configure_file(
    ${CMAKE_SOURCE_DIR}/data_path.h.in
    ${CMAKE_BINARY_DIR}/data_path.h
)