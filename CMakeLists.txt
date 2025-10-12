cmake_minimum_required(VERSION 3.10)
project(RuneDetection)

# 设置C++标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找OpenCV
find_package(OpenCV REQUIRED)

# 包含目录
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${PROJECT_SOURCE_DIR}/include
)

# 添加源文件
set(SOURCES
    src/main.cpp
    src/rune_detector.cpp
)

# 生成可执行文件
add_executable(rune_detection ${SOURCES})

# 链接OpenCV库
target_link_libraries(rune_detection ${OpenCV_LIBS})

# 设置输出目录
set_target_properties(rune_detection
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")