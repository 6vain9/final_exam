cmake_minimum_required(VERSION 3.10)
project(RunePrediction)

# 设置C++标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找OpenCV
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# 查找yaml-cpp
find_package(yaml-cpp REQUIRED)

# 包含头文件目录
include_directories(${CMAKE_SOURCE_DIR}/include)

# 源文件
set(SOURCES
    src/main.cpp
    src/rune_detector.cpp
    src/rune_predictor.cpp
    src/config_loader.cpp
)

# 生成可执行文件
add_executable(rune_prediction ${SOURCES})

# 链接库
target_link_libraries(rune_prediction 
    ${OpenCV_LIBS}
    yaml-cpp
)

# 设置输出目录
set_target_properties(rune_prediction PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/build
)

# 编译选项
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(rune_prediction PRIVATE -Wall -Wextra)
endif()

# 打印信息
message(STATUS "========================================")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "========================================")
