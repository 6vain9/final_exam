# 设置CMake最低版本要求
cmake_minimum_required(VERSION 3.10)

# 定义项目名称
project(RoboMasterFinalExam)

# 设置C++标准为C++14或更高
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找OpenCV库
# REQUIRED表示如果找不到OpenCV，CMake会报错并停止
find_package(OpenCV REQUIRED)

# 打印OpenCV版本信息，方便调试
message(STATUS "OpenCV version: ${OpenCV_VERSION}")

# 添加头文件目录
# 1. 添加OpenCV的头文件目录
# 2. 添加我们自己的include文件夹
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    include
)

# 添加可执行文件
# 语法: add_executable(最终生成的可执行文件名 源文件1 源文件2 ...)
# 假设你的主程序文件在 src/main.cpp，如果名字不同请修改
add_executable(final_exam_app src/main.cpp)

# 链接库文件
# 将OpenCV库链接到我们的可执行文件上
target_link_libraries(final_exam_app ${OpenCV_LIBS})
