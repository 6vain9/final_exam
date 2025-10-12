#include "../include/rune_detector.h"
#include <iostream>
#include <string>

int main() {
    // 初始化检测器
    RuneDetector detector;
    
    // 设置相机内参
    cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) << 
        1756.864643, 0.000000, 737.459985,
        0.000000, 1756.430832, 598.425840,
        0.000000, 0.000000, 1.000000);
    
    cv::Mat distCoeffs = (cv::Mat_<double>(1, 5) << 
        -0.235340, 0.209593, 0.002765, 0.000026, 0.000000);
    
    detector.initCameraParams(cameraMatrix, distCoeffs);
    
    // 打开视频文件（使用相对路径）
    std::string video_path = "../video/rune.avi";
    cv::VideoCapture cap(video_path);
    
    if (!cap.isOpened()) {
        std::cerr << "错误：无法打开视频文件 " << video_path << std::endl;
        std::cerr << "请确保视频文件位于 video/rune.avi" << std::endl;
        return -1;
    }
    
    std::cout << "成功打开视频文件！" << std::endl;
    std::cout << "视频分辨率: " << cap.get(cv::CAP_PROP_FRAME_WIDTH) 
              << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << std::endl;
    std::cout << "总帧数: " << cap.get(cv::CAP_PROP_FRAME_COUNT) << std::endl;
    std::cout << "帧率: " << cap.get(cv::CAP_PROP_FPS) << std::endl;
    std::cout << "\n按 'q' 退出，按空格键暂停/继续\n" << std::endl;
    
    cv::Mat frame, result;
    int frame_count = 0;
    bool paused = false;
    
    while (true) {
        if (!paused) {
            // 读取一帧
            cap >> frame;
            
            if (frame.empty()) {
                std::cout << "视频播放完毕或读取失败" << std::endl;
                break;
            }
            
            frame_count++;
            std::cout << "\n========== 处理第 " << frame_count << " 帧 ==========" << std::endl;
            
            // 处理帧
            if (detector.processFrame(frame, result)) {
                // 添加帧信息
                std::string frame_info = "Frame: " + std::to_string(frame_count);
                cv::putText(result, frame_info, cv::Point(10, 30), 
                           cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 255), 2);
                
                // 显示R中心坐标
                cv::Point2f r_center = detector.getRCenter();
                std::string r_info = "R Center: (" + 
                                    std::to_string((int)r_center.x) + ", " + 
                                    std::to_string((int)r_center.y) + ")";
                cv::putText(result, r_info, cv::Point(10, 60), 
                           cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
                
                // 显示激活扇叶中心坐标
                cv::Point2f blade_center = detector.getActiveBladeCenter();
                if (blade_center.x > 0 && blade_center.y > 0) {
                    std::string blade_info = "Active Blade: (" + 
                                            std::to_string((int)blade_center.x) + ", " + 
                                            std::to_string((int)blade_center.y) + ")";
                    cv::putText(result, blade_info, cv::Point(10, 90), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 1);
                    
                    // 显示3D坐标
                    cv::Point3f pos_3d = detector.getActiveBlade3DPos();
                    std::string pos_3d_info = "3D Pos: (" + 
                                             std::to_string((int)pos_3d.x) + ", " + 
                                             std::to_string((int)pos_3d.y) + ", " + 
                                             std::to_string((int)pos_3d.z) + ")";
                    cv::putText(result, pos_3d_info, cv::Point(10, 120), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 1);
                }
                
                // 显示结果
                cv::imshow("Rune Detection", result);
            }
        }
        
        // 键盘控制
        int key = cv::waitKey(paused ? 0 : 30);
        if (key == 'q' || key == 27) { // 'q' 或 ESC 退出
            break;
        } else if (key == ' ') { // 空格键暂停/继续
            paused = !paused;
            std::cout << (paused ? "视频已暂停" : "视频继续播放") << std::endl;
        } else if (key == 's') { // 's' 保存当前帧
            std::string filename = "frame_" + std::to_string(frame_count) + ".jpg";
            cv::imwrite(filename, result);
            std::cout << "已保存当前帧: " << filename << std::endl;
        }
    }
    
    cap.release();
    cv::destroyAllWindows();
    
    std::cout << "\n程序结束" << std::endl;
    return 0;
}