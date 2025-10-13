#include "../include/rune_detector.h"
#include <iostream>
#include <string>
#include <iomanip>

int main() {
    RuneDetector detector;
    
    // 相机内参（来自任务文档）
    cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) << 
        1756.864643, 0.000000, 737.459985,
        0.000000, 1756.430832, 598.425840,
        0.000000, 0.000000, 1.000000);
    
    cv::Mat distCoeffs = (cv::Mat_<double>(1, 5) << 
        -0.235340, 0.209593, 0.002765, 0.000026, 0.000000);
    
    detector.initCameraParams(cameraMatrix, distCoeffs);
    
    std::string video_path = "../video/rune.avi";
    cv::VideoCapture cap(video_path);
    
    if (!cap.isOpened()) {
        std::cerr << "错误：无法打开视频文件 " << video_path << std::endl;
        std::cerr << "请确保视频文件位于 video/rune.avi" << std::endl;
        return -1;
    }
    
    std::cout << "\n==================== 视频信息 ====================\n";
    std::cout << "视频路径: " << video_path << std::endl;
    std::cout << "分辨率: " << cap.get(cv::CAP_PROP_FRAME_WIDTH) 
              << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << std::endl;
    std::cout << "总帧数: " << cap.get(cv::CAP_PROP_FRAME_COUNT) << std::endl;
    std::cout << "帧率: " << cap.get(cv::CAP_PROP_FPS) << " fps" << std::endl;
    std::cout << "==================================================\n\n";
    
    std::cout << "==================== 物理参数 ====================\n";
    std::cout << "R标志直径: 106mm (半径: 53mm)" << std::endl;
    std::cout << "扇叶圆环直径: 304mm (半径: 152mm)" << std::endl;
    std::cout << "扇叶中心到R中心距离: 700mm" << std::endl;
    std::cout << "==================================================\n\n";
    
    std::cout << "操作说明:\n";
    std::cout << "  - 按 'q' 或 ESC 退出\n";
    std::cout << "  - 按 空格键 暂停/继续\n";
    std::cout << "  - 按 's' 保存当前帧\n";
    std::cout << "  - 按 'r' 重新检测R标志\n\n";
    
    cv::Mat frame, result;
    int frame_count = 0;
    bool paused = false;
    
    while (true) {
        if (!paused) {
            cap >> frame;
            
            if (frame.empty()) {
                std::cout << "\n视频播放完毕" << std::endl;
                break;
            }
            
            frame_count++;
            std::cout << "\n========== 处理第 " << frame_count << " 帧 ==========" << std::endl;
            
            if (detector.processFrame(frame, result)) {
                // 添加帧信息
                std::string frame_info = "Frame: " + std::to_string(frame_count);
                cv::putText(result, frame_info, cv::Point(10, 30), 
                           cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 255), 2);
                
                // 显示R中心位置
                cv::Point2f r_center = detector.getRCenter();
                if (r_center.x > 0 && r_center.y > 0) {
                    std::string r_info = "R: (" + 
                                        std::to_string((int)r_center.x) + ", " + 
                                        std::to_string((int)r_center.y) + ")";
                    cv::putText(result, r_info, cv::Point(10, 60), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
                }
                
                // 显示扇叶中心位置
                cv::Point2f blade_center = detector.getActiveBladeCenter();
                if (blade_center.x > 0 && blade_center.y > 0) {
                    std::string blade_info = "Blade 2D: (" + 
                                            std::to_string((int)blade_center.x) + ", " + 
                                            std::to_string((int)blade_center.y) + ")";
                    cv::putText(result, blade_info, cv::Point(10, 90), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 1);
                    
                    // 显示3D位置（相机坐标系）
                    cv::Point3f pos_3d_cam = detector.getActiveBlade3DPos();
                    std::stringstream ss_cam;
                    ss_cam << std::fixed << std::setprecision(1);
                    ss_cam << "3D(cam): (" << pos_3d_cam.x << ", " 
                           << pos_3d_cam.y << ", " << pos_3d_cam.z << ") mm";
                    cv::putText(result, ss_cam.str(), cv::Point(10, 120), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
                    
                    // 显示3D位置（世界坐标系）
                    cv::Point3f pos_3d_world = detector.getActiveBlade3DPosWorld();
                    std::stringstream ss_world;
                    ss_world << std::fixed << std::setprecision(1);
                    ss_world << "3D(world): (" << pos_3d_world.x << ", " 
                             << pos_3d_world.y << ", " << pos_3d_world.z << ") mm";
                    cv::putText(result, ss_world.str(), cv::Point(10, 150), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 255), 1);
                    
                    // 显示距离
                    double distance = std::sqrt(pos_3d_world.x * pos_3d_world.x + 
                                               pos_3d_world.y * pos_3d_world.y + 
                                               pos_3d_world.z * pos_3d_world.z);
                    std::stringstream ss_dist;
                    ss_dist << std::fixed << std::setprecision(1);
                    ss_dist << "Distance to R: " << distance << " mm (target: 700mm)";
                    cv::Scalar dist_color = (std::abs(distance - 700.0) < 50.0) ? 
                                           cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
                    cv::putText(result, ss_dist.str(), cv::Point(10, 180), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.5, dist_color, 1);
                }
                
                cv::imshow("Rune Detection", result);
            }
        }
        
        int key = cv::waitKey(paused ? 0 : 30);
        if (key == 'q' || key == 27) {  // 'q' 或 ESC
            break;
        } else if (key == ' ') {  // 空格键
            paused = !paused;
            std::cout << (paused ? "▮▮ 视频已暂停" : "▶ 视频继续播放") << std::endl;
        } else if (key == 's') {  // 保存截图
            std::string filename = "frame_" + std::to_string(frame_count) + ".jpg";
            cv::imwrite(filename, result);
            std::cout << "✓ 已保存当前帧: " << filename << std::endl;
        } else if (key == 'r') {  // 重新检测R标志
            std::cout << "⟳ 重新初始化检测器..." << std::endl;
            detector = RuneDetector();
            detector.initCameraParams(cameraMatrix, distCoeffs);
        }
    }
    
    cap.release();
    cv::destroyAllWindows();
    
    std::cout << "\n==================== 处理完成 ====================\n";
    std::cout << "总共处理帧数: " << frame_count << std::endl;
    std::cout << "==================================================\n";
    
    return 0;
}