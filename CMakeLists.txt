cmake_minimum_required(VERSION 3.10)
project(advanced)
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
add_executable(advanced
    src/main.cpp
    src/armor.cpp
)
target_link_libraries(advanced ${OpenCV_LIBS})
target_include_directories(advanced PRIVATE ${OpenCV_INCLUDE_DIRS})
